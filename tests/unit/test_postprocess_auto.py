"""``solver.postprocess`` ``"auto"``, the default.

It runs ``repair_local_search`` exactly where that helps: on a backend that
is not exhaustive, for a problem with a hard constraint. What does not fit
the server's ceilings is solved without it and says so
(POSTPROCESS_SKIPPED), where ``"repair_local_search"`` asked for by name is
refused (POSTPROCESS_LIMIT); a ``postprocess_candidates`` the caller raised
over its ceiling is refused either way, never clamped.
"""

import pytest

from annealbridge.models import (
    RECOMMENDED_ACTIONS,
    OptimizationProblem,
    SolverPreferences,
)
from annealbridge.orchestration import ExecutionPolicy, OptimizationService
from tests.unit.test_postprocess import codes, solve_fixed
from tests.unit.test_postprocess_recommendation import (
    ALL_ZERO,
    knapsack,
    knapsack_problem,
    six_rows,
    six_variable_problem,
)

SKIPPED = "POSTPROCESS_SKIPPED"
LIMIT = "POSTPROCESS_LIMIT"
TOO_LARGE = {"max_postprocess_evaluations": 1}


def on_annealing(problem: OptimizationProblem, **solver) -> OptimizationProblem:
    payload = problem.model_dump(mode="json")
    payload["solver"] = {"backend": "simulated_annealing", "seed": 1, **solver}
    return OptimizationProblem.model_validate(payload)


def test_it_is_the_default():
    assert SolverPreferences().postprocess == "auto"


class TestWhereItRuns:
    def test_a_hard_constraint_on_a_heuristic_backend(self):
        rows = [knapsack(), knapsack("a", "b", "c", "d")]
        _, auto = solve_fixed(knapsack_problem(), rows, postprocess="auto")
        _, named = solve_fixed(
            knapsack_problem(), rows, postprocess="repair_local_search"
        )

        assert auto.solutions == named.solutions
        assert auto.attempts[0].postprocess == named.attempts[0].postprocess
        assert auto.attempts[0].postprocess is not None
        assert auto.warnings == named.warnings == []

    @pytest.mark.parametrize("constraint", ["soft", None])
    def test_not_without_a_hard_constraint(self, constraint):
        _, result = solve_fixed(
            six_variable_problem(constraint), six_rows(4), postprocess="auto"
        )

        assert result.status == "success"
        assert result.attempts[0].postprocess is None
        assert {s.source for s in result.solutions} == {"solver"}
        assert result.warnings == []

    def test_not_on_an_exhaustive_backend_and_without_a_warning(self):
        problem = knapsack_problem()
        assert problem.solver.backend == "exact"
        result = OptimizationService().solve(problem)

        assert result.optimality_proven is True
        assert result.attempts[0].postprocess is None
        assert result.warnings == []


class TestOverACeiling:
    def test_too_large_is_solved_without_it(self):
        backend, result = solve_fixed(
            knapsack_problem(), [knapsack("a")], policy=TOO_LARGE, postprocess="auto"
        )

        assert result.status == "success"
        assert backend.solve_calls == 1
        assert result.attempts[0].postprocess is None
        assert codes(result.warnings) == [SKIPPED]
        assert "1 evaluations" in result.warnings[0].message

    def test_an_infeasible_result_says_it_too(self):
        """Once: no advice to switch on what would then be refused."""
        _, result = solve_fixed(
            six_variable_problem("hard"),
            [ALL_ZERO],
            policy=TOO_LARGE,
            postprocess="auto",
            max_retries=0,
        )

        assert result.status == "infeasible"
        assert codes(result.warnings) == [SKIPPED]

    def test_a_ceiling_below_the_default_count_refuses_nothing(self):
        _, result = solve_fixed(
            knapsack_problem(),
            [knapsack("a")],
            policy={"max_postprocess_candidates": 5},
            postprocess="auto",
        )

        assert result.status == "success"
        assert codes(result.warnings) == [SKIPPED]
        assert "maximum of 5" in result.warnings[0].message

    def test_a_count_the_caller_raised_over_it_is_refused(self):
        backend, result = solve_fixed(
            knapsack_problem(),
            [knapsack("a")],
            postprocess="auto",
            postprocess_candidates=101,
        )

        assert result.status == "resource_limit_exceeded"
        assert codes(result.errors) == [LIMIT]
        assert backend.solve_calls == 0

    @pytest.mark.parametrize(
        ("solver", "blocked"),
        [
            ({}, False),
            ({"postprocess": "repair_local_search"}, True),
            ({"postprocess_candidates": 101}, True),
        ],
    )
    def test_recommend_blocks_exactly_what_solve_refuses(self, solver, blocked):
        service = OptimizationService(policy=ExecutionPolicy(**TOO_LARGE))
        problem = on_annealing(knapsack_problem(), **solver)

        (entry,) = [
            entry
            for entry in service.recommend(problem).recommendations
            if entry.backend == "simulated_annealing"
        ]
        solved = service.solve(problem)

        assert (LIMIT in codes(entry.blocking)) is blocked
        assert (solved.status == "resource_limit_exceeded") is blocked


class TestTheAdviceWorks:
    """Doing what a warning recommends must not end in a refusal."""

    def test_lowering_the_count_gets_past_a_low_candidates_ceiling(self):
        assert "postprocess_candidates" in RECOMMENDED_ACTIONS[SKIPPED]
        _, result = solve_fixed(
            knapsack_problem(),
            [knapsack("a")],
            policy={"max_postprocess_candidates": 5},
            postprocess="auto",
            postprocess_candidates=5,
        )

        assert result.status == "success"
        assert result.attempts[0].postprocess is not None
        assert result.warnings == []

    def test_the_recommendation_points_at_auto(self):
        """``repair_local_search`` by name could be refused on a large problem."""
        rows = [knapsack()] * 50
        _, off = solve_fixed(knapsack_problem(), rows, policy=TOO_LARGE)
        _, auto = solve_fixed(
            knapsack_problem(), rows, policy=TOO_LARGE, postprocess="auto"
        )

        (warning,) = off.warnings
        assert warning.code == "POSTPROCESS_RECOMMENDED"
        assert "Set solver.postprocess to auto" in warning.recommended_action
        assert auto.status == "success"
