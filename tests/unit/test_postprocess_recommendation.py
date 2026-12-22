"""The advisory POSTPROCESS_RECOMMENDED warning on a doubtful result.

A finished solve whose own counts give no evidence that the answer is good,
while ``solver.postprocess`` is ``none``, gets one POSTPROCESS_RECOMMENDED
warning pointing at ``repair_local_search``:

* ``infeasible`` although the last attempt returned candidates (none of
  them satisfied the hard constraints and nothing tried to repair one);
* ``success`` with at least 20 samples of which at least 19 in 20 are
  different assignments (no two reads agree, so no sign of convergence);
* ``success`` although changing one variable of rank 1 by one already gives a
  better feasible assignment (reads that agree on a poor answer).

It only ever applies when the backend is not exhaustive, post-processing
is off, the problem has at least one hard constraint (cardinality and
template-generated ones included) and the wall-clock limit cut nothing.
It is advice and nothing else: status, solutions, ranking and the request
are untouched.

Pinned in two layers: the pure ``_postprocess_recommendation`` (every
threshold and every wording), then ``OptimizationService.solve`` with
backends whose samples a test controls (``FixedSamplesBackend``,
``ScriptedInterruptBackend``, ``FakeDeclaredBackend``) and the shipped
exhaustive ``exact``.
"""

import itertools
import json

import pytest

from annealbridge.models import (
    RECOMMENDED_ACTIONS,
    OptimizationProblem,
    SolveAttempt,
)
from annealbridge.orchestration import ExecutionPolicy, OptimizationService
from annealbridge.orchestration.messages import _postprocess_recommendation
from annealbridge.solvers import SolverRegistry
from tests.conftest import EXAMPLES_DIR
from tests.fakes.declared_backend import (
    FAKE_DECLARED_NAME,
    FAKE_LIMIT_KEY,
    FakeDeclaredBackend,
)
from tests.fakes.interruptible_backend import (
    SCRIPTED_INTERRUPT_NAME,
    FakeClock,
    ScriptedInterruptBackend,
)
from tests.fakes.local_cqm_backend import FAKE_LOCAL_CQM_NAME, FakeLocalCQMBackend
from tests.unit.test_postprocess import fixed_service, route, solve_fixed

CODE = "POSTPROCESS_RECOMMENDED"
ON = "repair_local_search"

INFEASIBLE_MESSAGE = (
    "None of the {unique} distinct candidate(s) of the last attempt satisfies "
    "the hard constraints, and post-processing is off (solver.postprocess is "
    "none), so no infeasible sample was repaired"
)
UNCONVERGED_MESSAGE = (
    "The {received} samples the backend returned are {unique} different "
    "assignments: hardly any two reads agree, so the search shows no sign of "
    "convergence and rank 1 may be far from the best feasible solution; "
    "post-processing is off (solver.postprocess is none), so no sample was "
    "repaired or improved"
)


def attempt(received: int, unique: int, feasible: int = 0) -> SolveAttempt:
    return SolveAttempt(
        attempt=1,
        penalty=1.0,
        samples_received=received,
        unique_samples=unique,
        feasible_samples=feasible,
    )


def codes(errors) -> list[str]:
    return [error.code for error in errors]


# --------------------------------------------------------------------------
# Problems
# --------------------------------------------------------------------------

SIX = [f"x{i}" for i in range(6)]


def six_variable_problem(constraint: str | None) -> OptimizationProblem:
    """Six binaries, minimize x0 + 2x1 + ... + 6x5.

    ``constraint`` adds ``x0 + x1 >= 1`` as a ``"hard"`` or ``"soft"``
    (weight 3) constraint, or nothing when None. 64 assignments, so a backend
    can return more than 20 distinct ones; with the hard constraint 48 of
    them are feasible and the all-zero row is not.
    """
    constraints = []
    if constraint is not None:
        row = {
            "id": "x0_or_x1",
            "type": constraint,
            "terms": [
                {"variable": "x0", "coefficient": 1},
                {"variable": "x1", "coefficient": 1},
            ],
            "operator": ">=",
            "rhs": 1,
        }
        if constraint == "soft":
            row["weight"] = 3
        constraints.append(row)
    return OptimizationProblem.model_validate(
        {
            "name": "six binaries",
            "variables": [{"name": name} for name in SIX],
            "objective": {
                "direction": "minimize",
                "linear_terms": [
                    {"variable": name, "coefficient": i + 1}
                    for i, name in enumerate(SIX)
                ],
            },
            "constraints": constraints,
            "solver": {"backend": "exact"},
        }
    )


def six_rows(count: int, *, feasible_only: bool = True) -> list[dict[str, int]]:
    """``count`` distinct assignments of the six binaries, in a fixed order.

    With ``feasible_only`` every row has x0 + x1 >= 1.
    """
    rows = []
    for bits in itertools.product((0, 1), repeat=6):
        if feasible_only and bits[0] + bits[1] == 0:
            continue
        rows.append(dict(zip(SIX, bits, strict=True)))
    assert len(rows) >= count
    return rows[:count]


ALL_ZERO = dict.fromkeys(SIX, 0)  # infeasible under the hard constraint


def knapsack_problem() -> OptimizationProblem:
    """``examples/knapsack.json``: optimum {item_a, item_c}, value 17."""
    payload = json.loads((EXAMPLES_DIR / "knapsack.json").read_text(encoding="utf-8"))
    return OptimizationProblem.model_validate(payload)


def knapsack(*items: str) -> dict[str, int]:
    row = dict.fromkeys(["item_a", "item_b", "item_c", "item_d"], 0)
    for item in items:
        row[f"item_{item}"] = 1
    return row


OVERWEIGHT = [knapsack("a", "b", "c", "d"), knapsack("a", "b", "c")]  # 18, 15 > 10


def cardinality_problem(kind: str) -> OptimizationProblem:
    """Schema 1.2: three binaries and one cardinality ``== 1`` of ``kind``."""
    row = {
        "id": "exactly_one",
        "type": kind,
        "variables": ["a", "b", "c"],
        "operator": "==",
        "rhs": 1,
    }
    if kind == "soft":
        row["weight"] = 2
    return OptimizationProblem.model_validate(
        {
            "version": "1.2",
            "name": "cardinality",
            "variables": [{"name": "a"}, {"name": "b"}, {"name": "c"}],
            "objective": {
                "direction": "minimize",
                "linear_terms": [
                    {"variable": "a", "coefficient": 1},
                    {"variable": "b", "coefficient": 2},
                    {"variable": "c", "coefficient": 3},
                ],
            },
            "constraints": [],
            "cardinality_constraints": [row],
            "solver": {"backend": "exact"},
        }
    )


def template_problem() -> OptimizationProblem:
    """Schema 1.3: x[i] + y[i] == 1 for i in {a, b}, generated by a template.

    No explicit constraint at all: the only hard constraints are the two
    the template expands to.
    """
    return OptimizationProblem.model_validate(
        {
            "version": "1.3",
            "name": "template",
            "index_sets": [{"name": "s", "elements": ["a", "b"]}],
            "variable_families": [
                {"name": "x", "indices": ["s"]},
                {"name": "y", "indices": ["s"]},
            ],
            "variables": [],
            "objective": {
                "direction": "minimize",
                "linear_terms": [],
                "linear_term_templates": [
                    {"coefficient": 1, "variable": "x[i]", "for_each": ["i in s"]},
                    {"coefficient": 2, "variable": "y[i]", "for_each": ["i in s"]},
                ],
            },
            "constraints": [],
            "constraint_templates": [
                {
                    "id": "one_of",
                    "type": "hard",
                    "for_each": ["i in s"],
                    "terms": [
                        {"coefficient": 1, "variable": "x[i]"},
                        {"coefficient": 1, "variable": "y[i]"},
                    ],
                    "operator": "==",
                    "rhs": 1,
                }
            ],
            "solver": {"backend": "exact"},
        }
    )


TEMPLATE_ALL_ZERO = {"x[a]": 0, "x[b]": 0, "y[a]": 0, "y[b]": 0}


# --------------------------------------------------------------------------
# (a) The pure function
# --------------------------------------------------------------------------


class TestUnconvergedThreshold:
    """``success``: at least 20 samples, at least 19 in 20 distinct."""

    @pytest.mark.parametrize(
        ("received", "unique"),
        [(20, 20), (20, 19), (100, 95), (100, 100), (40, 38)],
    )
    def test_fires(self, received, unique):
        (warning,) = _postprocess_recommendation(
            "success", attempt(received, unique, feasible=1), applicable=True
        )
        assert warning.code == CODE
        assert warning.message == UNCONVERGED_MESSAGE.format(
            received=received, unique=unique
        )

    @pytest.mark.parametrize(
        ("received", "unique"),
        [(19, 19), (1, 1), (20, 18), (100, 94), (100, 49), (40, 37)],
    )
    def test_does_not_fire(self, received, unique):
        assert (
            _postprocess_recommendation(
                "success", attempt(received, unique, feasible=1), applicable=True
            )
            == []
        )


class TestInfeasibleWithCandidates:
    @pytest.mark.parametrize("unique", [1, 3])
    def test_fires_and_names_the_count(self, unique):
        (warning,) = _postprocess_recommendation(
            "infeasible", attempt(unique * 2, unique), applicable=True
        )
        assert warning.code == CODE
        assert warning.message == INFEASIBLE_MESSAGE.format(unique=unique)
        assert f"None of the {unique} distinct candidate(s)" in warning.message

    def test_no_candidate_does_not_fire(self):
        assert (
            _postprocess_recommendation("infeasible", attempt(0, 0), applicable=True)
            == []
        )

    def test_a_large_infeasible_attempt_uses_the_infeasible_wording(self):
        """The success threshold plays no part for an infeasible result."""
        (warning,) = _postprocess_recommendation(
            "infeasible", attempt(100, 100), applicable=True
        )
        assert warning.message == INFEASIBLE_MESSAGE.format(unique=100)


class TestNeverApplies:
    @pytest.mark.parametrize(
        ("status", "received", "unique"),
        [("success", 100, 100), ("infeasible", 10, 3)],
    )
    def test_not_applicable(self, status, received, unique):
        assert (
            _postprocess_recommendation(
                status, attempt(received, unique), applicable=False
            )
            == []
        )

    @pytest.mark.parametrize("status", ["success", "infeasible"])
    def test_no_attempt(self, status):
        assert _postprocess_recommendation(status, None, applicable=True) == []

    @pytest.mark.parametrize(
        "status", ["solver_error", "invalid_problem", "resource_limit_exceeded"]
    )
    @pytest.mark.parametrize(("received", "unique"), [(100, 100), (10, 3)])
    def test_other_statuses(self, status, received, unique):
        assert (
            _postprocess_recommendation(
                status, attempt(received, unique), applicable=True
            )
            == []
        )


class TestTheWarningItself:
    @pytest.mark.parametrize(
        ("status", "received", "unique"),
        [("success", 20, 20), ("infeasible", 4, 2)],
    )
    def test_catalog_fields(self, status, received, unique):
        result = _postprocess_recommendation(
            status, attempt(received, unique), applicable=True
        )
        assert len(result) == 1
        (warning,) = result
        assert warning.code == CODE
        assert warning.recommended_action == RECOMMENDED_ACTIONS[CODE]
        assert warning.retryable is False
        assert warning.path is None

    def test_recommended_action_is_categorical(self):
        action = RECOMMENDED_ACTIONS[CODE]
        assert action.strip()
        assert not any(character.isdigit() for character in action)
        assert ON in action


# --------------------------------------------------------------------------
# (b) Through OptimizationService.solve
# --------------------------------------------------------------------------


class TestInfeasibleOnAHeuristicBackend:
    def test_off_warns_once(self):
        _, result = solve_fixed(six_variable_problem("hard"), [ALL_ZERO], max_retries=0)

        assert result.status == "infeasible"
        assert result.infeasibility_proven is False
        assert codes(result.warnings) == [CODE]
        (warning,) = result.warnings
        assert warning.message == INFEASIBLE_MESSAGE.format(unique=1)

    def test_retries_report_the_last_attempt(self):
        _, result = solve_fixed(knapsack_problem(), OVERWEIGHT, max_retries=2)

        assert result.status == "infeasible"
        assert len(result.attempts) == 3
        assert result.attempts[-1].unique_samples == 2
        assert codes(result.warnings) == [CODE]
        assert result.warnings[0].message == INFEASIBLE_MESSAGE.format(unique=2)

    def test_postprocess_on_never_warns(self):
        _, result = solve_fixed(
            six_variable_problem("hard"), [ALL_ZERO], max_retries=0, postprocess=ON
        )

        # Repair makes the all-zero row feasible, so the run succeeds; the
        # point here is only that the advice is absent once it is on.
        assert CODE not in codes(result.warnings)

    def test_postprocess_on_with_a_failed_repair_never_warns(self):
        """Still infeasible after post-processing: the advice is already followed."""
        contradiction = OptimizationProblem.model_validate(
            {
                "name": "contradiction",
                "variables": [{"name": "x1"}, {"name": "x2"}],
                "objective": {
                    "direction": "minimize",
                    "linear_terms": [{"variable": "x1", "coefficient": 1}],
                },
                "constraints": [
                    {
                        "id": "at_least_two",
                        "type": "hard",
                        "terms": [
                            {"variable": "x1", "coefficient": 1},
                            {"variable": "x2", "coefficient": 1},
                        ],
                        "operator": ">=",
                        "rhs": 2,
                    },
                    {
                        "id": "at_most_one",
                        "type": "hard",
                        "terms": [
                            {"variable": "x1", "coefficient": 1},
                            {"variable": "x2", "coefficient": 1},
                        ],
                        "operator": "<=",
                        "rhs": 1,
                    },
                ],
                "solver": {"backend": "exact"},
            }
        )
        rows = [{"x1": 0, "x2": 0}, {"x1": 1, "x2": 1}]
        _, off = solve_fixed(contradiction, rows, max_retries=0)
        _, on = solve_fixed(contradiction, rows, max_retries=0, postprocess=ON)

        assert off.status == on.status == "infeasible"
        assert codes(off.warnings) == [CODE]
        assert CODE not in codes(on.warnings)


def exhaustive_service() -> OptimizationService:
    defaults = SolverRegistry.default()
    backends = {name: defaults.get(name) for name in defaults.names()}
    backends[FAKE_LOCAL_CQM_NAME] = FakeLocalCQMBackend()
    return OptimizationService(registry=SolverRegistry(backends))


class TestExhaustiveBackends:
    """An exhaustive backend never post-processes, so it is never advised to."""

    @pytest.mark.parametrize("backend", ["exact", FAKE_LOCAL_CQM_NAME])
    def test_success_with_every_sample_distinct(self, backend):
        problem = six_variable_problem("hard")
        # x0 + x1 == 1: an equality needs no slack bit, so the enumeration
        # returns each of the 64 assignments exactly once.
        no_slack = problem.model_copy(
            update={
                "constraints": [
                    problem.constraints[0].model_copy(update={"operator": "=="})
                ]
            }
        )
        result = exhaustive_service().solve(route(no_slack, backend))

        assert result.status == "success"
        # Every sample distinct: the unconverged sign, were it heuristic.
        last = result.attempts[-1]
        assert last.samples_received >= 20
        assert last.unique_samples * 20 >= last.samples_received * 19
        assert CODE not in codes(result.warnings)

    @pytest.mark.parametrize("backend", ["exact", FAKE_LOCAL_CQM_NAME])
    def test_infeasible_with_candidates(self, backend):
        problem = six_variable_problem("hard")
        contradictory = problem.model_copy(
            update={
                "constraints": [
                    *problem.constraints,
                    problem.constraints[0].model_copy(
                        # model_copy does not validate: rhs must already be
                        # the float the field holds, an int here would be an
                        # invalid model (and fails on Python 3.11, where int
                        # has no is_integer()).
                        update={"id": "neither", "operator": "<=", "rhs": 0.0}
                    ),
                ]
            }
        )
        result = exhaustive_service().solve(route(contradictory, backend))

        assert result.status == "infeasible"
        assert result.attempts[-1].unique_samples >= 1
        assert result.infeasibility_proven is True
        assert CODE not in codes(result.warnings)


class TestWhichProblemsQualify:
    """Only a problem with a hard constraint can be advised."""

    @pytest.mark.parametrize("constraint", ["soft", None])
    def test_no_hard_constraint_never_warns(self, constraint):
        # Every row distinct and more than 20 of them: would fire if hard.
        _, result = solve_fixed(six_variable_problem(constraint), six_rows(40))

        assert result.status == "success"
        assert result.attempts[-1].unique_samples == 40
        assert CODE not in codes(result.warnings)

    def test_the_same_rows_warn_with_a_hard_constraint(self):
        _, result = solve_fixed(six_variable_problem("hard"), six_rows(40))

        assert result.status == "success"
        assert CODE in codes(result.warnings)

    def test_a_hard_cardinality_constraint_counts(self):
        _, result = solve_fixed(
            cardinality_problem("hard"), [{"a": 0, "b": 0, "c": 0}], max_retries=0
        )

        assert result.status == "infeasible"
        assert codes(result.warnings) == [CODE]

    def test_a_soft_cardinality_constraint_does_not(self):
        rows = [
            dict(zip("abc", bits, strict=True))
            for bits in itertools.product((0, 1), repeat=3)
        ]
        _, result = solve_fixed(cardinality_problem("soft"), rows * 3)

        assert result.status == "success"
        assert CODE not in codes(result.warnings)

    def test_a_template_generated_hard_constraint_counts(self):
        _, result = solve_fixed(template_problem(), [TEMPLATE_ALL_ZERO], max_retries=0)

        assert result.status == "infeasible"
        assert codes(result.warnings) == [CODE]


class TestUnconvergedSuccess:
    def test_twenty_distinct_samples_warn(self):
        _, result = solve_fixed(six_variable_problem("hard"), six_rows(20))

        assert result.status == "success"
        last = result.attempts[-1]
        assert (last.samples_received, last.unique_samples) == (20, 20)
        assert codes(result.warnings) == [CODE]
        assert result.warnings[0].message == UNCONVERGED_MESSAGE.format(
            received=20, unique=20
        )

    def test_nineteen_distinct_samples_do_not(self):
        _, result = solve_fixed(six_variable_problem("hard"), six_rows(19))

        assert result.status == "success"
        assert result.attempts[-1].samples_received == 19
        assert CODE not in codes(result.warnings)

    def test_many_repeated_samples_do_not(self):
        rows = six_rows(4) * 10  # 40 samples, 4 assignments
        _, result = solve_fixed(six_variable_problem("hard"), rows)

        assert result.status == "success"
        last = result.attempts[-1]
        assert (last.samples_received, last.unique_samples) == (40, 4)
        assert CODE not in codes(result.warnings)


class TestTheWarningChangesNothing:
    def test_status_solutions_and_request_are_untouched(self):
        backend, service = fixed_service(six_rows(20))
        problem = route(six_variable_problem("hard"), backend.name)

        result = service.solve(problem)

        assert CODE in codes(result.warnings)
        assert result.status == "success"
        assert result.solutions
        assert [s.rank for s in result.solutions] == list(
            range(1, len(result.solutions) + 1)
        )
        assert all(s.hard_constraints_satisfied for s in result.solutions)
        # Post-processing was not switched on, neither in the run nor in
        # the request the caller still holds.
        assert result.attempts[-1].postprocess is None
        assert problem.solver.postprocess == "none"
        assert backend.solve_calls == 1

    def test_the_ranking_equals_the_unadvised_ranking(self):
        """The advised result is still ranked by objective, best first, and
        rank 1 is the best returned sample, not anything produced."""
        rows = six_rows(20)
        _, advised = solve_fixed(six_variable_problem("hard"), rows)

        assert CODE in codes(advised.warnings)
        # Rank 1 is the cheapest feasible row: x1 alone costs 2, x0 alone 1.
        assert advised.solutions[0].objective_value == 1
        assert [s.objective_value for s in advised.solutions] == sorted(
            s.objective_value for s in advised.solutions
        )


class TestWallClockCut:
    """A cut search already says so; its counts describe a partial run."""

    def scripted(self, rows, script):
        backend = ScriptedInterruptBackend(rows, script=script)
        service = OptimizationService(
            registry=SolverRegistry({backend.name: backend}),
            policy=ExecutionPolicy(),
            clock=FakeClock(),
        )
        return service

    def test_cut_infeasible_carries_only_the_limit_warning(self):
        service = self.scripted(OVERWEIGHT, lambda call, interrupt: "partial")
        result = service.solve(
            route(
                knapsack_problem(),
                SCRIPTED_INTERRUPT_NAME,
                wall_clock_limit_seconds=10,
                max_retries=0,
            )
        )

        assert result.status == "infeasible"
        assert result.attempts[-1].unique_samples == 2
        assert result.wall_clock_limit_reached is True
        assert codes(result.warnings) == ["WALL_CLOCK_LIMIT_REACHED"]

    def test_cut_success_carries_only_the_limit_warning(self):
        rows = [
            dict(zip(SIX, bits, strict=True))
            for bits in itertools.product((0, 1), repeat=6)
            if bits[0] + bits[1] >= 1
        ][:30]
        service = self.scripted(rows, lambda call, interrupt: "partial")
        result = service.solve(
            route(
                six_variable_problem("hard"),
                SCRIPTED_INTERRUPT_NAME,
                wall_clock_limit_seconds=10,
            )
        )

        assert result.status == "success"
        assert result.attempts[-1].unique_samples == 30
        assert result.wall_clock_limit_reached is True
        assert codes(result.warnings) == ["WALL_CLOCK_LIMIT_REACHED"]

    def test_the_same_run_without_a_cut_is_advised(self):
        service = self.scripted(OVERWEIGHT, lambda call, interrupt: "full")
        result = service.solve(
            route(
                knapsack_problem(),
                SCRIPTED_INTERRUPT_NAME,
                wall_clock_limit_seconds=10,
                max_retries=0,
            )
        )

        assert result.status == "infeasible"
        assert result.wall_clock_limit_reached is False
        assert codes(result.warnings) == [CODE]


class TestOrder:
    def test_validator_then_run_time_then_the_advice(self):
        """SEED_IGNORED (validator) first, then REMOTE_RETRIES_DISABLED, then
        POSTPROCESS_RECOMMENDED: the advice is appended last."""
        defaults = SolverRegistry.default()
        backends = {name: defaults.get(name) for name in defaults.names()}
        fake = FakeDeclaredBackend(assignment=knapsack("a", "b", "c", "d"))
        backends[FAKE_DECLARED_NAME] = fake
        service = OptimizationService(
            registry=SolverRegistry(backends),
            policy=ExecutionPolicy(
                allow_remote=True,
                allow_remote_retries=False,
                limits={FAKE_LIMIT_KEY: 1000},
            ),
        )

        result = service.solve(
            route(knapsack_problem(), FAKE_DECLARED_NAME, seed=7, max_retries=2)
        )

        assert result.status == "infeasible"
        assert fake.solve_calls == 1
        assert codes(result.warnings) == [
            "SEED_IGNORED",
            "REMOTE_RETRIES_DISABLED",
            CODE,
        ]


class TestRankOneIsNotALocalOptimum:
    """Reads that agree look converged; rank 1 itself can still say otherwise."""

    def test_everything_or_nothing_samples_warn(self):
        # What simulated_bifurcation returned for a 60-item knapsack: "take
        # everything" (over the capacity) and "take nothing", so the empty
        # selection was rank 1 of a run whose counts show no doubt at all.
        rows = [knapsack(), knapsack("a", "b", "c", "d")] * 50
        _, result = solve_fixed(knapsack_problem(), rows)

        assert result.status == "success"
        assert result.solutions[0].objective_value == 0
        assert result.attempts[-1].unique_samples == 2
        assert codes(result.warnings) == [CODE]
        assert "not even a local optimum" in result.warnings[0].message

    def test_the_optimum_does_not_warn(self):
        _, result = solve_fixed(knapsack_problem(), [knapsack("a", "c")] * 50)

        assert result.status == "success"
        assert result.solutions[0].objective_value == 17
        assert result.warnings == []

    def test_a_better_but_infeasible_neighbour_does_not_warn(self):
        # {b, d} weighs 8 of 10: every further item is worth more, none fits.
        _, result = solve_fixed(knapsack_problem(), [knapsack("b", "d")] * 50)

        assert result.status == "success"
        assert result.warnings == []

    def test_the_counts_are_read_first(self):
        def never() -> bool:
            raise AssertionError("asked although the counts already decide")

        for status, received, unique in (("success", 20, 20), ("infeasible", 4, 2)):
            assert _postprocess_recommendation(
                status, attempt(received, unique), applicable=True, one_step_improves=never
            )
        assert not _postprocess_recommendation(
            "success", attempt(100, 2), applicable=False, one_step_improves=never
        )

    def test_a_failing_check_costs_no_result(self, monkeypatch):
        def broken(problem, assignment):
            raise RuntimeError("boom")

        monkeypatch.setattr(
            "annealbridge.orchestration.optimizer.one_step_improves", broken
        )
        _, result = solve_fixed(knapsack_problem(), [knapsack()] * 50)

        assert result.status == "success"
        assert result.warnings == []
