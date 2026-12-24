"""``orchestration/routing.py`` — backend recommendation (3a spec §23, §26.1).

The ranking is advisory, deterministic and free: it never solves, never
calls ``resolve_time_limit()``, never touches the network and never
rewrites ``problem.solver.backend``. Remote backends are made "available"
here by replacing ``is_available`` on the registry instances (no D-Wave
package or config is involved), and the fake declared backend of
``tests/fakes`` stands in for an always-available remote.
"""

import ast
import json
from pathlib import Path

import pytest

from annealbridge.compiler import BQMCompiler, CQMCompiler
from annealbridge.models import (
    AvailabilityStatus,
    Constraint,
    LinearTerm,
    OptimizationProblem,
    SolverPreferences,
)
from annealbridge.orchestration import ExecutionPolicy, OptimizationService
from annealbridge.orchestration.routing import REASON_DESCRIPTIONS, recommend
from annealbridge.solvers import SolverRegistry
from tests.conftest import EXAMPLES_DIR
from tests.fakes.declared_backend import FAKE_DECLARED_NAME, FakeDeclaredBackend
from tests.fakes.dense_problem import dense_problem

ALL_REASON_CODES = {
    "R_UNUSABLE",
    "R_EXACT_FITS",
    "R_EXACT_NEAR_LIMIT",
    "R_EXACT_OVER_LIMIT",
    "R_LOCAL_HEURISTIC",
    "R_NATIVE_CONSTRAINTS",
    "R_REMOTE",
    "R_SINGLE_SAMPLE",
    "R_DENSE_FOR_QPU",
    # 3b spec §17
    "R_INTEGER_NATIVE",
    "R_INTEGER_ENCODED",
    "R_INTEGER_BLOWUP",
    # 2026-09-17: structure fit.
    "R_DENSE_STRENGTH",
    "R_PENALTY_WEAKNESS",
    # 2026-12-24
    "R_EXACT_COUNT_STRENGTH",
}


def compilers() -> dict:
    return {c.model_type: c for c in (BQMCompiler(), CQMCompiler())}


def knapsack(**solver) -> OptimizationProblem:
    payload = json.loads((EXAMPLES_DIR / "knapsack.json").read_text(encoding="utf-8"))
    payload["solver"] = {**payload.get("solver", {}), **solver}
    return OptimizationProblem.model_validate(payload)


def integer_knapsack(**solver) -> OptimizationProblem:
    """The version 1.1 example: four integer variables in 0..3 (3b §18)."""
    payload = json.loads(
        (EXAMPLES_DIR / "integer_knapsack.json").read_text(encoding="utf-8")
    )
    payload["solver"] = {**payload.get("solver", {}), **solver}
    return OptimizationProblem.model_validate(payload)


def make_integer_blowup_problem() -> OptimizationProblem:
    """Seven integers in 0..1023 (10 bits each) with every pairwise product.

    Binary-encoding gives 21 * 10 * 10 = 2100 quadratic interactions, over the
    INTEGER_QUADRATIC_BLOWUP threshold of 2000, on the BQM path only; the
    compiled size (70 bits) stays under the QPU density threshold and there
    is no constraint, so nothing else warns.
    """
    names = [f"x{i}" for i in range(7)]
    return OptimizationProblem.model_validate(
        {
            "version": "1.1",
            "name": "integer_blowup",
            "variables": [
                {"name": n, "type": "integer", "lower_bound": 0, "upper_bound": 1023}
                for n in names
            ],
            "objective": {
                "direction": "minimize",
                "linear_terms": [{"variable": n, "coefficient": 1} for n in names],
                "quadratic_terms": [
                    {"variable1": a, "variable2": b, "coefficient": 1}
                    for i, a in enumerate(names)
                    for b in names[i + 1 :]
                ],
            },
            "constraints": [],
            "solver": {"backend": "exact"},
        }
    )


def make_problem(
    num_variables: int,
    *,
    constraint_width: int | None = None,
    rhs: int = 1,
    **solver,
) -> OptimizationProblem:
    """minimize x1 s.t. (optionally) x1 + ... + x_width <= rhs."""
    names = [f"x{index}" for index in range(1, num_variables + 1)]
    constraints = []
    if constraint_width:
        constraints.append(
            {
                "id": "cap",
                "type": "hard",
                "terms": [
                    {"variable": name, "coefficient": 1}
                    for name in names[:constraint_width]
                ],
                "operator": "<=",
                "rhs": rhs,
            }
        )
    return OptimizationProblem.model_validate(
        {
            "name": "routing",
            "variables": [{"name": name} for name in names],
            "objective": {
                "direction": "minimize",
                "linear_terms": [{"variable": names[0], "coefficient": 1}],
            },
            "constraints": constraints,
            "solver": solver,
        }
    )


def roster(num_shifts: int, *, people: int = 5, operator: str = "==") -> OptimizationProblem:
    """``people`` x ``num_shifts`` binaries, every shift staffed by two."""
    names = [[f"p{p}_s{s}" for p in range(people)] for s in range(num_shifts)]
    return OptimizationProblem.model_validate(
        {
            "name": "roster",
            "variables": [{"name": name} for shift in names for name in shift],
            "objective": {
                "direction": "minimize",
                "linear_terms": [
                    {"variable": name, "coefficient": 1 + index % 3}
                    for shift in names
                    for index, name in enumerate(shift)
                ],
            },
            "constraints": [
                {
                    "id": f"staffed_{index}",
                    "type": "hard",
                    "terms": [{"variable": name, "coefficient": 1} for name in shift],
                    "operator": operator,
                    "rhs": 2,
                }
                for index, shift in enumerate(names)
            ],
        }
    )


def at_most_one_of(groups, num_variables: int) -> OptimizationProblem:
    """Maximize the number chosen, at most one per group: a packing problem,
    and an independent-set problem when every group is a pair."""
    return OptimizationProblem.model_validate(
        {
            "name": "packing",
            "variables": [{"name": f"v{index}"} for index in range(num_variables)],
            "objective": {
                "direction": "maximize",
                "linear_terms": [
                    {"variable": f"v{index}", "coefficient": 1} for index in range(num_variables)
                ],
            },
            "constraints": [
                {
                    "id": f"group_{number}",
                    "type": "hard",
                    "terms": [{"variable": f"v{index}", "coefficient": 1} for index in group],
                    "operator": "<=",
                    "rhs": 1,
                }
                for number, group in enumerate(groups)
            ],
        }
    )


def by_name(result, name: str):
    return next(entry for entry in result.recommendations if entry.backend == name)


def remote_names(registry: SolverRegistry) -> list[str]:
    return [n for n in registry.names() if registry.get(n).capabilities.remote]


def make_remotes_available(monkeypatch, registry: SolverRegistry) -> None:
    """Every remote backend reports available; no network, no config file."""
    for name in remote_names(registry):
        monkeypatch.setattr(
            registry.get(name),
            "is_available",
            lambda: AvailabilityStatus(category="available"),
        )


def forbid_solving(monkeypatch, registry: SolverRegistry) -> None:
    """Any call to ``solve`` or ``resolve_time_limit`` fails the test."""

    def _forbidden(*_args, **_kwargs):
        raise AssertionError("routing must never solve or resolve a time limit")

    for name in registry.names():
        backend = registry.get(name)
        monkeypatch.setattr(backend, "solve", _forbidden)
        monkeypatch.setattr(backend, "resolve_time_limit", _forbidden)


@pytest.fixture
def registry() -> SolverRegistry:
    return SolverRegistry.default()


class TestDefaultPolicy:
    def test_knapsack_order_and_usability(self, registry):
        result = recommend(knapsack(), registry, ExecutionPolicy(), compilers())

        assert result.valid is True
        assert result.errors == []
        assert [e.backend for e in result.recommendations] == [
            "exact",
            "simulated_annealing",
            "tabu",
            "simulated_bifurcation",
            "leap_hybrid_cqm",
            "dwave_qpu",
            "leap_hybrid_bqm",
            "fujitsu_da",
        ]
        assert [e.rank for e in result.recommendations] == [1, 2, 3, 4, 5, 6, 7, 8]
        assert by_name(result, "exact").usable is True
        assert by_name(result, "simulated_annealing").usable is True
        assert by_name(result, "tabu").usable is True
        assert by_name(result, "simulated_bifurcation").usable is True
        for name in remote_names(registry):
            entry = by_name(result, name)
            assert entry.usable is False
            assert "REMOTE_DISABLED" in [b.code for b in entry.blocking]
            assert entry.reasons[0] == "R_UNUSABLE"

    def test_reasons_follow_the_spec_example(self, registry):
        result = recommend(knapsack(), registry, ExecutionPolicy(), compilers())
        assert by_name(result, "exact").reasons == ["R_EXACT_FITS"]
        assert by_name(result, "simulated_annealing").reasons == ["R_LOCAL_HEURISTIC"]
        assert by_name(result, "tabu").reasons == ["R_LOCAL_HEURISTIC"]
        # Knapsack has a hard constraint on the bqm path: the declared
        # penalty weakness matches (2026-09-17 structure fit).
        assert by_name(result, "simulated_bifurcation").reasons == [
            "R_LOCAL_HEURISTIC",
            "R_PENALTY_WEAKNESS",
        ]
        assert by_name(result, "leap_hybrid_cqm").reasons == [
            "R_UNUSABLE",
            "R_NATIVE_CONSTRAINTS",
        ]
        assert by_name(result, "dwave_qpu").reasons == ["R_UNUSABLE", "R_REMOTE"]
        assert by_name(result, "leap_hybrid_bqm").reasons == [
            "R_UNUSABLE",
            "R_REMOTE",
            "R_SINGLE_SAMPLE",
        ]

    def test_model_type_and_estimate_follow_the_compiler_path(self, registry):
        result = recommend(knapsack(), registry, ExecutionPolicy(), compilers())
        exact = by_name(result, "exact")
        cqm = by_name(result, "leap_hybrid_cqm")
        assert exact.model_type == "bqm"
        assert cqm.model_type == "cqm"
        # BQM path counts slack bits (capacity 10 -> 4 bits); CQM has none.
        assert exact.estimated_compiled_variables == 8
        assert cqm.estimated_compiled_variables == 4

    def test_advisory_sentence_is_fixed(self, registry):
        result = recommend(knapsack(), registry, ExecutionPolicy(), compilers())
        assert result.advisory.startswith("Advisory only: solve_optimization always uses")

    def test_never_rewrites_the_users_backend_choice(self, registry):
        problem = knapsack(backend="leap_hybrid_cqm")
        recommend(problem, registry, ExecutionPolicy(), compilers())
        assert problem.solver.backend == "leap_hybrid_cqm"


class TestRemoteAllowed:
    @pytest.fixture
    def policy(self) -> ExecutionPolicy:
        return ExecutionPolicy(allow_remote=True)

    def test_cqm_before_bqm_hybrid_when_hard_constraints_exist(
        self, monkeypatch, registry, policy
    ):
        make_remotes_available(monkeypatch, registry)
        result = recommend(knapsack(), registry, policy, compilers())

        order = [e.backend for e in result.recommendations]
        assert all(e.usable for e in result.recommendations)
        assert order.index("leap_hybrid_cqm") < order.index("leap_hybrid_bqm")
        assert order[:2] == ["exact", "simulated_annealing"]
        assert by_name(result, "leap_hybrid_cqm").reasons == ["R_NATIVE_CONSTRAINTS"]

    def test_bqm_hybrid_before_cqm_without_constraints(
        self, monkeypatch, registry, policy
    ):
        make_remotes_available(monkeypatch, registry)
        result = recommend(make_problem(3), registry, policy, compilers())

        order = [e.backend for e in result.recommendations]
        assert order.index("leap_hybrid_bqm") < order.index("leap_hybrid_cqm")
        assert by_name(result, "leap_hybrid_cqm").reasons == ["R_REMOTE"]
        # The three local heuristics share tier 2 and sort by registry order.
        assert order[:4] == [
            "exact",
            "simulated_annealing",
            "tabu",
            "simulated_bifurcation",
        ]
        # Same tier (4): registry order decides.
        assert order[4:] == [
            "dwave_qpu",
            "leap_hybrid_bqm",
            "leap_hybrid_cqm",
            "fujitsu_da",
        ]

    def test_fake_declared_remote_is_listed_and_usable(self, monkeypatch, policy):
        defaults = SolverRegistry.default()
        backends = {name: defaults.get(name) for name in defaults.names()}
        backends[FAKE_DECLARED_NAME] = FakeDeclaredBackend()
        registry = SolverRegistry(backends)
        make_remotes_available(monkeypatch, registry)
        policy = ExecutionPolicy(allow_remote=True, limits={"iterations": 1000})

        result = recommend(knapsack(), registry, policy, compilers())

        fake = by_name(result, FAKE_DECLARED_NAME)
        assert fake.usable is True
        assert fake.blocking == []
        assert fake.reasons == ["R_REMOTE"]


class TestDenseForQpu:
    def test_qpu_ranks_last_among_usable_backends(self, monkeypatch, registry):
        # 35 variables in one constraint (> 30) triggers DENSE_FOR_QPU while
        # the exhaustive backend still fits under a raised ceiling.
        make_remotes_available(monkeypatch, registry)
        policy = ExecutionPolicy(allow_remote=True, exact_max_variables=200)
        problem = make_problem(35, constraint_width=35, rhs=20)

        result = recommend(problem, registry, policy, compilers())

        assert all(e.usable for e in result.recommendations)
        assert result.recommendations[-1].backend == "dwave_qpu"
        qpu = by_name(result, "dwave_qpu")
        assert qpu.reasons == ["R_DENSE_FOR_QPU", "R_REMOTE"]
        assert "DENSE_FOR_QPU" in [w.code for w in qpu.warnings]

    def test_qpu_ranks_last_under_the_default_policy_too(self, registry):
        problem = make_problem(35, constraint_width=35, rhs=20)
        result = recommend(problem, registry, ExecutionPolicy(), compilers())
        assert result.recommendations[-1].backend == "dwave_qpu"
        assert by_name(result, "dwave_qpu").reasons == [
            "R_UNUSABLE",
            "R_DENSE_FOR_QPU",
            "R_REMOTE",
        ]

    def test_many_estimated_variables_also_count_as_dense(self, monkeypatch, registry):
        make_remotes_available(monkeypatch, registry)
        policy = ExecutionPolicy(allow_remote=True, exact_max_variables=500)
        result = recommend(make_problem(160), registry, policy, compilers())
        assert result.recommendations[-1].backend == "dwave_qpu"
        assert "R_DENSE_FOR_QPU" in by_name(result, "dwave_qpu").reasons


class TestPreferenceLimits:
    def test_num_reads_over_limit_blocks_qpu_but_not_sa(self, monkeypatch, registry):
        make_remotes_available(monkeypatch, registry)
        policy = ExecutionPolicy(allow_remote=True)
        result = recommend(knapsack(num_reads=5000), registry, policy, compilers())

        qpu = by_name(result, "dwave_qpu")
        assert qpu.usable is False
        assert [b.code for b in qpu.blocking] == ["QPU_READS_LIMIT"]
        assert qpu.reasons[0] == "R_UNUSABLE"
        sa = by_name(result, "simulated_annealing")
        assert sa.usable is True
        assert sa.blocking == []
        # Unusable sorts after every usable backend.
        assert result.recommendations[-1].backend == "dwave_qpu"

    def test_disabled_by_policy_is_blocking(self, registry):
        policy = ExecutionPolicy(enabled_backends={"simulated_annealing"})
        result = recommend(knapsack(), registry, policy, compilers())
        assert result.recommendations[0].backend == "simulated_annealing"
        exact = by_name(result, "exact")
        assert exact.usable is False
        assert [b.code for b in exact.blocking] == ["BACKEND_DISABLED_BY_POLICY"]


class TestBackendDependentValidationErrors:
    """A validation error only one backend's declaration raises (a seed
    outside its ``seed_min``..``seed_max``) blocks that backend and no other;
    the problem itself stays valid for the ranking."""

    def test_out_of_range_seed_blocks_simulated_annealing_only(self, registry):
        result = recommend(knapsack(seed=-1), registry, ExecutionPolicy(), compilers())

        assert result.valid is True
        assert result.errors == []
        sa = by_name(result, "simulated_annealing")
        assert sa.usable is False
        assert ("INVALID_SOLVER_PREFERENCE", "solver.seed") in [
            (b.code, b.path) for b in sa.blocking
        ]
        assert sa.reasons[0] == "R_UNUSABLE"
        exact = by_name(result, "exact")
        assert exact.usable is True
        assert "SEED_IGNORED" in [w.code for w in exact.warnings]

    def test_service_recommend_blocks_it_the_same_way(self, registry):
        result = OptimizationService(registry=registry).recommend(knapsack(seed=-1))

        assert result.valid is True
        sa = by_name(result, "simulated_annealing")
        assert sa.usable is False
        assert ("INVALID_SOLVER_PREFERENCE", "solver.seed") in [
            (b.code, b.path) for b in sa.blocking
        ]
        assert by_name(result, "exact").usable is True


class TestExhaustiveLimit:
    def test_over_limit_is_blocking(self, registry):
        # 30 plain variables > the default ceiling of 24 compiled variables.
        result = recommend(make_problem(30), registry, ExecutionPolicy(), compilers())

        exact = by_name(result, "exact")
        assert exact.usable is False
        assert [b.code for b in exact.blocking] == ["EXACT_VARIABLE_LIMIT"]
        assert exact.reasons == ["R_UNUSABLE", "R_EXACT_OVER_LIMIT"]
        assert "EXACT_OVER_LIMIT" in [w.code for w in exact.warnings]
        assert result.recommendations[0].backend == "simulated_annealing"

    def test_near_limit_stays_usable_with_its_own_reason(self, registry):
        # 20 > 80% of 24, but within the ceiling.
        result = recommend(make_problem(20), registry, ExecutionPolicy(), compilers())
        exact = by_name(result, "exact")
        assert exact.usable is True
        assert exact.reasons == ["R_EXACT_NEAR_LIMIT"]
        assert result.recommendations[0].backend == "exact"


class TestNoCompiler:
    def test_missing_compiler_blocks_with_model_type_none(self, monkeypatch, registry):
        make_remotes_available(monkeypatch, registry)
        only_bqm = {BQMCompiler().model_type: BQMCompiler()}
        result = recommend(
            knapsack(), registry, ExecutionPolicy(allow_remote=True), only_bqm
        )

        cqm = by_name(result, "leap_hybrid_cqm")
        assert cqm.model_type is None
        assert cqm.usable is False
        assert [b.code for b in cqm.blocking] == ["NO_COMPILER_FOR_MODEL_TYPE"]
        assert by_name(result, "exact").model_type == "bqm"


class TestInvalidProblem:
    def test_invalid_problem_has_no_recommendations(self, registry):
        problem = knapsack()
        problem.constraints[0].terms[0].variable = "ghost"

        result = recommend(problem, registry, ExecutionPolicy(), compilers())

        assert result.valid is False
        assert "UNKNOWN_VARIABLE" in [e.code for e in result.errors]
        assert result.recommendations == []
        assert result.advisory


class TestDeterminism:
    def test_same_input_gives_equal_results(self, monkeypatch, registry):
        make_remotes_available(monkeypatch, registry)
        policy = ExecutionPolicy(allow_remote=True)
        first = recommend(knapsack(), registry, policy, compilers())
        second = recommend(knapsack(), registry, policy, compilers())
        assert first == second
        assert first.model_dump() == second.model_dump()


class TestIntegerReasons:
    """3b spec §17: integer variables add a reason per compiler path and the
    INTEGER_QUADRATIC_BLOWUP warning sorts a backend with DENSE_FOR_QPU. No
    tier rule: a free local heuristic still ranks ahead of a remote CQM."""

    BQM_BACKENDS = [
        "exact",
        "simulated_annealing",
        "tabu",
        "simulated_bifurcation",
        "dwave_qpu",
        "leap_hybrid_bqm",
        "fujitsu_da",
    ]

    def test_bqm_backends_report_encoded(self, registry):
        result = recommend(integer_knapsack(), registry, ExecutionPolicy(), compilers())

        assert result.valid is True
        assert by_name(result, "exact").reasons == ["R_EXACT_FITS", "R_INTEGER_ENCODED"]
        assert by_name(result, "simulated_annealing").reasons == [
            "R_LOCAL_HEURISTIC",
            "R_INTEGER_ENCODED",
        ]
        # 4 integers x 2 bits + 5 slack bits for the hard capacity constraint
        # + 2 slack bits for the soft inequality.
        assert by_name(result, "exact").estimated_compiled_variables == 15
        for name in self.BQM_BACKENDS:
            entry = by_name(result, name)
            assert entry.model_type == "bqm"
            if name == "simulated_bifurcation":
                # The integer knapsack has a hard capacity constraint, so the
                # structure-fit reason (2026-09-17) follows the integer one.
                assert entry.reasons == [
                    "R_LOCAL_HEURISTIC",
                    "R_INTEGER_ENCODED",
                    "R_PENALTY_WEAKNESS",
                ]
            else:
                assert entry.reasons[-1] == "R_INTEGER_ENCODED"
            assert "R_INTEGER_NATIVE" not in entry.reasons

    def test_cqm_backend_reports_native(self, registry):
        result = recommend(integer_knapsack(), registry, ExecutionPolicy(), compilers())

        cqm = by_name(result, "leap_hybrid_cqm")
        assert cqm.model_type == "cqm"
        assert cqm.reasons == ["R_UNUSABLE", "R_NATIVE_CONSTRAINTS", "R_INTEGER_NATIVE"]
        assert "R_INTEGER_ENCODED" not in cqm.reasons
        assert "INTEGER_QUADRATIC_BLOWUP" not in [w.code for w in cqm.warnings]
        # The native path counts the four integers themselves (no encoding
        # bits) plus one integer slack for the soft inequality that involves
        # integers (3b §15.3 objective form): 4 + 1.
        assert cqm.estimated_compiled_variables == 5

    def test_no_tier_rule_keeps_the_binary_order(self, registry):
        # Same order as the binary knapsack under the default policy: the
        # integer reasons are informational only.
        result = recommend(integer_knapsack(), registry, ExecutionPolicy(), compilers())
        assert [e.backend for e in result.recommendations] == [
            "exact",
            "simulated_annealing",
            "tabu",
            "simulated_bifurcation",
            "leap_hybrid_cqm",
            "dwave_qpu",
            "leap_hybrid_bqm",
            "fujitsu_da",
        ]

    def test_blowup_reason_and_warning(self, monkeypatch, registry):
        make_remotes_available(monkeypatch, registry)
        policy = ExecutionPolicy(allow_remote=True, exact_max_variables=200)

        result = recommend(make_integer_blowup_problem(), registry, policy, compilers())

        assert all(e.usable for e in result.recommendations)
        for name in self.BQM_BACKENDS:
            entry = by_name(result, name)
            assert entry.reasons[0] == "R_INTEGER_BLOWUP"
            assert entry.reasons[-1] == "R_INTEGER_ENCODED"
            assert "INTEGER_QUADRATIC_BLOWUP" in [w.code for w in entry.warnings]
            assert "R_DENSE_FOR_QPU" not in entry.reasons
        cqm = by_name(result, "leap_hybrid_cqm")
        assert cqm.reasons == ["R_REMOTE", "R_INTEGER_NATIVE"]
        assert cqm.warnings == []

    def test_blowup_ranks_bqm_backends_after_cqm(self, monkeypatch, registry):
        make_remotes_available(monkeypatch, registry)
        policy = ExecutionPolicy(allow_remote=True, exact_max_variables=200)

        result = recommend(make_integer_blowup_problem(), registry, policy, compilers())

        # Blowup shares the DENSE_FOR_QPU layer of the sort key, so within the
        # usable layer every BQM path moves behind the CQM path; among the
        # BQM paths the tiers and registry order still apply.
        assert [e.backend for e in result.recommendations] == [
            "leap_hybrid_cqm",
            "exact",
            "simulated_annealing",
            "tabu",
            "simulated_bifurcation",
            "dwave_qpu",
            "leap_hybrid_bqm",
            "fujitsu_da",
        ]
        assert [e.rank for e in result.recommendations] == [1, 2, 3, 4, 5, 6, 7, 8]

    def test_blowup_still_sorts_after_usability(self, registry):
        # Under the default policy the remote CQM backend is unusable, so the
        # usable-but-blown-up local backends stay ahead of it.
        policy = ExecutionPolicy(exact_max_variables=200)
        result = recommend(make_integer_blowup_problem(), registry, policy, compilers())
        assert [e.backend for e in result.recommendations[:2]] == [
            "exact",
            "simulated_annealing",
        ]
        assert by_name(result, "leap_hybrid_cqm").usable is False

    def test_pure_binary_problem_emits_no_integer_reason(self, monkeypatch, registry):
        make_remotes_available(monkeypatch, registry)
        for policy in (ExecutionPolicy(), ExecutionPolicy(allow_remote=True)):
            result = recommend(knapsack(), registry, policy, compilers())
            for entry in result.recommendations:
                assert not any(r.startswith("R_INTEGER_") for r in entry.reasons)


class TestStructureFit:
    """2026-09-17: the sort key element after the tier, from the backends'
    ``strong_on_large_dense`` / ``weak_on_penalty_dominated`` declarations
    matched against the problem's shape."""

    def test_large_dense_unconstrained_promotes_the_declared_strengths(self, registry):
        result = recommend(dense_problem(500), registry, ExecutionPolicy(), compilers())

        assert [e.backend for e in result.recommendations[:3]] == [
            "tabu",
            "simulated_bifurcation",
            "simulated_annealing",
        ]
        assert by_name(result, "tabu").reasons == [
            "R_LOCAL_HEURISTIC",
            "R_DENSE_STRENGTH",
        ]
        assert by_name(result, "simulated_bifurcation").reasons == [
            "R_LOCAL_HEURISTIC",
            "R_DENSE_STRENGTH",
        ]
        assert by_name(result, "simulated_annealing").reasons == ["R_LOCAL_HEURISTIC"]
        # 500 binaries exceed the exhaustive limit: unusable, so it sorts
        # after every usable entry regardless of structure fit.
        assert by_name(result, "exact").usable is False

    def test_hard_constraint_demotes_the_declared_weakness(self, registry):
        result = recommend(knapsack(), registry, ExecutionPolicy(), compilers())

        assert [e.backend for e in result.recommendations[:4]] == [
            "exact",
            "simulated_annealing",
            "tabu",
            "simulated_bifurcation",
        ]
        assert "R_PENALTY_WEAKNESS" in by_name(result, "simulated_bifurcation").reasons
        for name in ("exact", "simulated_annealing", "tabu"):
            assert "R_PENALTY_WEAKNESS" not in by_name(result, name).reasons
        for entry in result.recommendations:
            assert "R_DENSE_STRENGTH" not in entry.reasons

    def test_large_dense_with_a_hard_constraint_is_penalty_dominated_not_dense(
        self, registry
    ):
        # Conservative by design: the measured strength was on unconstrained
        # models, so one hard constraint switches the shape entirely.
        problem = dense_problem(500, hard_constraint=True)
        result = recommend(problem, registry, ExecutionPolicy(), compilers())

        assert [e.backend for e in result.recommendations[:3]] == [
            "simulated_annealing",
            "tabu",
            "simulated_bifurcation",
        ]
        for entry in result.recommendations:
            assert "R_DENSE_STRENGTH" not in entry.reasons
        assert "R_PENALTY_WEAKNESS" in by_name(result, "simulated_bifurcation").reasons

    def test_small_unconstrained_problem_keeps_registry_order(self, registry):
        result = recommend(dense_problem(20), registry, ExecutionPolicy(), compilers())

        assert [e.backend for e in result.recommendations[:4]] == [
            "exact",
            "simulated_annealing",
            "tabu",
            "simulated_bifurcation",
        ]
        for entry in result.recommendations:
            assert "R_DENSE_STRENGTH" not in entry.reasons
            assert "R_PENALTY_WEAKNESS" not in entry.reasons

    @pytest.mark.parametrize(
        ("num_variables", "expected"), [(499, False), (500, True)]
    )
    def test_size_threshold_is_inclusive_at_500(self, registry, num_variables, expected):
        problem = dense_problem(num_variables)
        result = recommend(problem, registry, ExecutionPolicy(), compilers())
        assert ("R_DENSE_STRENGTH" in by_name(result, "tabu").reasons) is expected

    def test_sparse_large_problem_is_not_dense(self, registry):
        # 600 variables, only a linear objective: density 0.
        result = recommend(make_problem(600), registry, ExecutionPolicy(), compilers())
        assert [e.backend for e in result.recommendations[:3]] == [
            "simulated_annealing",
            "tabu",
            "simulated_bifurcation",
        ]
        for entry in result.recommendations:
            assert "R_DENSE_STRENGTH" not in entry.reasons

    def test_no_size_estimate_matches_nothing(self, registry):
        # A backend-specific validation error (a seed outside the range
        # tabu declares) leaves the estimate None: no structure reason, and
        # the entry is unusable for the seed, not for its shape.
        problem = dense_problem(500).model_copy(
            update={"solver": SolverPreferences.model_construct(backend="tabu", seed=-1)}
        )
        result = recommend(problem, registry, ExecutionPolicy(), compilers())
        entry = by_name(result, "tabu")
        assert entry.usable is False
        assert entry.estimated_compiled_variables is None
        assert "R_DENSE_STRENGTH" not in entry.reasons
        assert "R_PENALTY_WEAKNESS" not in entry.reasons

    def test_a_redundant_hard_constraint_is_not_a_penalty(self, registry):
        # ``d0 <= 1`` on a binary compiles to nothing (2026-09-17 review), so
        # the problem keeps the large dense shape.
        problem = dense_problem(500).model_copy(
            update={
                "constraints": [
                    Constraint(
                        id="redundant",
                        type="hard",
                        terms=[LinearTerm(variable="d0", coefficient=1)],
                        operator="<=",
                        rhs=1,
                    )
                ]
            }
        )
        result = recommend(problem, registry, ExecutionPolicy(), compilers())
        assert [e.backend for e in result.recommendations[:3]] == [
            "tabu",
            "simulated_bifurcation",
            "simulated_annealing",
        ]
        assert "R_PENALTY_WEAKNESS" not in by_name(result, "simulated_bifurcation").reasons

    def test_cqm_path_is_never_penalty_dominated(self, monkeypatch, registry):
        # The declared weakness is about penalties, which the cqm path has
        # none of: a cqm backend declaring it is never demoted.
        make_remotes_available(monkeypatch, registry)
        cqm = registry.get("leap_hybrid_cqm")
        declared = cqm.capabilities.model_copy(update={"weak_on_penalty_dominated": True})
        monkeypatch.setattr(type(cqm), "capabilities", property(lambda self: declared))
        result = recommend(knapsack(), registry, ExecutionPolicy(allow_remote=True), compilers())
        assert "R_PENALTY_WEAKNESS" not in by_name(result, "leap_hybrid_cqm").reasons

    def test_structure_fit_never_outranks_the_tier(self, monkeypatch, registry):
        # A remote backend declaring the dense strength still ranks after
        # every usable local heuristic on a large dense problem.
        make_remotes_available(monkeypatch, registry)
        bqm = registry.get("leap_hybrid_bqm")
        declared = bqm.capabilities.model_copy(update={"strong_on_large_dense": True})
        monkeypatch.setattr(type(bqm), "capabilities", property(lambda self: declared))
        problem = dense_problem(500)
        result = recommend(problem, registry, ExecutionPolicy(allow_remote=True), compilers())
        entry = by_name(result, "leap_hybrid_bqm")
        assert "R_DENSE_STRENGTH" in entry.reasons
        assert entry.rank > by_name(result, "simulated_annealing").rank


class TestExactCountStrength:
    """2026-12-24: ``strong_on_exact_counts`` matched against problems whose
    every variable is under a hard "exactly N" rule."""

    REGISTRY_ORDER = ["simulated_annealing", "tabu", "simulated_bifurcation"]

    def local_heuristics(self, result) -> list[str]:
        return [e.backend for e in result.recommendations if e.backend in self.REGISTRY_ORDER]

    def test_the_declared_strength_leads_the_local_heuristics(self, registry):
        result = recommend(roster(20), registry, ExecutionPolicy(), compilers())

        assert [e.backend for e in result.recommendations[:3]] == [
            "tabu",
            "simulated_annealing",
            "simulated_bifurcation",
        ]
        assert by_name(result, "tabu").reasons == [
            "R_LOCAL_HEURISTIC",
            "R_EXACT_COUNT_STRENGTH",
        ]
        assert by_name(result, "simulated_annealing").reasons == ["R_LOCAL_HEURISTIC"]
        assert by_name(result, "simulated_bifurcation").reasons == [
            "R_LOCAL_HEURISTIC",
            "R_PENALTY_WEAKNESS",
        ]

    def test_a_fitting_exhaustive_backend_still_ranks_first(self, registry):
        result = recommend(roster(3), registry, ExecutionPolicy(), compilers())
        assert [e.backend for e in result.recommendations[:4]] == [
            "exact",
            "tabu",
            "simulated_annealing",
            "simulated_bifurcation",
        ]
        assert by_name(result, "exact").reasons == ["R_EXACT_FITS"]

    @pytest.mark.parametrize(
        "problem",
        [
            pytest.param(
                at_most_one_of([range(i, i + 5) for i in range(0, 40, 4)], 41), id="packing"
            ),
            pytest.param(
                at_most_one_of([(i, (i + 1) % 40) for i in range(40)], 40), id="independent-set"
            ),
            pytest.param(roster(20, operator=">="), id="at-least-two-per-shift"),
        ],
    )
    def test_other_counting_problems_keep_their_order(self, registry, problem):
        # The annealer was measured to be the better one on packing,
        # independent set and covering; "at least" is written like covering.
        result = recommend(problem, registry, ExecutionPolicy(), compilers())
        assert self.local_heuristics(result) == self.REGISTRY_ORDER
        for entry in result.recommendations:
            assert "R_EXACT_COUNT_STRENGTH" not in entry.reasons

    @pytest.mark.parametrize(("num_shifts", "expected"), [(400, True), (401, False)])
    def test_the_size_limit_is_inclusive_at_2000(self, registry, num_shifts, expected):
        result = recommend(roster(num_shifts), registry, ExecutionPolicy(), compilers())
        tabu = by_name(result, "tabu")
        assert tabu.estimated_compiled_variables == 5 * num_shifts
        assert ("R_EXACT_COUNT_STRENGTH" in tabu.reasons) is expected
        assert (self.local_heuristics(result) == self.REGISTRY_ORDER) is not expected

    def test_a_cqm_backend_is_never_matched(self, monkeypatch, registry):
        make_remotes_available(monkeypatch, registry)
        cqm = registry.get("leap_hybrid_cqm")
        declared = cqm.capabilities.model_copy(update={"strong_on_exact_counts": True})
        monkeypatch.setattr(type(cqm), "capabilities", property(lambda self: declared))
        result = recommend(roster(20), registry, ExecutionPolicy(allow_remote=True), compilers())
        assert by_name(result, "leap_hybrid_cqm").reasons == ["R_NATIVE_CONSTRAINTS"]

    def test_the_strength_decides_over_a_declared_penalty_weakness(self, monkeypatch, registry):
        # The shape is a special case of the penalty-dominated one, so a
        # backend can declare both and match both.
        both = registry.get("simulated_bifurcation")
        declared = both.capabilities.model_copy(update={"strong_on_exact_counts": True})
        monkeypatch.setattr(type(both), "capabilities", property(lambda self: declared))
        result = recommend(roster(20), registry, ExecutionPolicy(), compilers())
        assert self.local_heuristics(result) == [
            "tabu",
            "simulated_bifurcation",
            "simulated_annealing",
        ]
        assert by_name(result, "simulated_bifurcation").reasons == [
            "R_LOCAL_HEURISTIC",
            "R_EXACT_COUNT_STRENGTH",
        ]

    def test_the_shape_is_worked_out_once_per_recommend(self, monkeypatch, registry):
        from annealbridge.orchestration import routing

        for name in ("simulated_annealing", "simulated_bifurcation"):
            backend = registry.get(name)
            declared = backend.capabilities.model_copy(update={"strong_on_exact_counts": True})
            monkeypatch.setattr(
                type(backend), "capabilities", property(lambda self, caps=declared: caps)
            )
        calls = []
        original = routing.is_exact_count_cover

        def counted(*args):
            calls.append(args)
            return original(*args)

        monkeypatch.setattr(routing, "is_exact_count_cover", counted)
        result = recommend(roster(20), registry, ExecutionPolicy(), compilers())
        # All three declare it, so registry order decides among them.
        assert self.local_heuristics(result) == self.REGISTRY_ORDER
        assert len(calls) == 1


class TestReasonCatalog:
    def test_every_reason_code_has_a_description(self):
        assert set(REASON_DESCRIPTIONS) == ALL_REASON_CODES
        assert all(text.strip() for text in REASON_DESCRIPTIONS.values())

    def test_every_emitted_reason_is_described(self, monkeypatch, registry):
        make_remotes_available(monkeypatch, registry)
        scenarios = [
            (knapsack(), ExecutionPolicy()),
            (knapsack(), ExecutionPolicy(allow_remote=True)),
            (make_problem(3), ExecutionPolicy(allow_remote=True)),
            (make_problem(30), ExecutionPolicy()),
            (make_problem(20), ExecutionPolicy()),
            (
                make_problem(35, constraint_width=35, rhs=20),
                ExecutionPolicy(allow_remote=True, exact_max_variables=200),
            ),
            # 3b §17: the three integer reasons.
            (integer_knapsack(), ExecutionPolicy()),
            (
                make_integer_blowup_problem(),
                ExecutionPolicy(allow_remote=True, exact_max_variables=200),
            ),
            # 2026-09-17: R_DENSE_STRENGTH (R_PENALTY_WEAKNESS comes from
            # the knapsack scenarios above).
            (dense_problem(500), ExecutionPolicy()),
            # 2026-12-24: R_EXACT_COUNT_STRENGTH.
            (roster(3), ExecutionPolicy()),
        ]
        seen: set[str] = set()
        for problem, policy in scenarios:
            for entry in recommend(problem, registry, policy, compilers()).recommendations:
                seen.update(entry.reasons)
        assert seen <= set(REASON_DESCRIPTIONS)
        # The scenarios above exercise the whole vocabulary.
        assert seen == ALL_REASON_CODES


class TestNothingIsSolved:
    def test_no_backend_solve_or_time_limit_is_called(self, monkeypatch, registry):
        make_remotes_available(monkeypatch, registry)
        forbid_solving(monkeypatch, registry)
        policy = ExecutionPolicy(allow_remote=True)

        result = recommend(knapsack(), registry, policy, compilers())
        assert result.valid is True
        assert len(result.recommendations) == len(registry.names())

    def test_disallowed_remotes_are_not_even_asked_for_availability(
        self, monkeypatch, registry
    ):
        def _forbidden():
            raise AssertionError("is_available must not run when policy blocks remote")

        for name in remote_names(registry):
            monkeypatch.setattr(registry.get(name), "is_available", _forbidden)
        result = recommend(knapsack(), registry, ExecutionPolicy(), compilers())
        assert result.valid is True


class TestServiceDelegation:
    def test_service_recommend_equals_the_pure_function(self, monkeypatch, registry):
        make_remotes_available(monkeypatch, registry)
        forbid_solving(monkeypatch, registry)
        policy = ExecutionPolicy(allow_remote=True)
        service = OptimizationService(registry=registry, policy=policy)

        assert service.recommend(knapsack()) == recommend(
            knapsack(), registry, policy, compilers()
        )

    def test_service_uses_the_same_model_type_rule_as_validate(self, registry):
        service = OptimizationService(registry=registry)
        result = service.recommend(knapsack())
        for entry in result.recommendations:
            validated = service.validate(knapsack(backend=entry.backend))
            assert entry.model_type == validated.model_type
            assert entry.estimated_compiled_variables == (
                validated.estimated_compiled_variables
            )
            assert entry.warnings == validated.warnings


def _reason_constants_in_source() -> tuple[set[str], set[str], set[str]]:
    """``(emitted, keyed, all_r)`` R_ string constants found in routing.py.

    ``emitted`` are the codes appended to a ``reasons`` list, ``keyed`` the
    keys of the ``REASON_DESCRIPTIONS`` dict literal, ``all_r`` every R_
    constant anywhere in the module (3a §23.4 / step 10).
    """
    from annealbridge.orchestration import routing

    tree = ast.parse(Path(routing.__file__).read_text(encoding="utf-8"))
    emitted: set[str] = set()
    keyed: set[str] = set()
    all_r: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if node.value.startswith("R_"):
                all_r.add(node.value)
        elif isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Attribute) and func.attr == "append":
                for arg in node.args:
                    if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                        if arg.value.startswith("R_"):
                            emitted.add(arg.value)
        elif isinstance(node, ast.Dict):
            for key in node.keys:
                if isinstance(key, ast.Constant) and isinstance(key.value, str):
                    if key.value.startswith("R_"):
                        keyed.add(key.value)
    return emitted, keyed, all_r


class TestReasonCatalogMatchesTheSource:
    """The reason codes *emitted* by routing.py, collected from its source,
    are exactly the described vocabulary (3a §23.4, step 10)."""

    def test_every_source_reason_code_is_described(self):
        emitted, keyed, _all_r = _reason_constants_in_source()
        assert emitted, "no reason emitters were found; the collector is broken"
        assert emitted == set(REASON_DESCRIPTIONS)
        assert keyed == set(REASON_DESCRIPTIONS)
        assert emitted == ALL_REASON_CODES

    def test_no_other_r_constant_hides_in_the_module(self):
        _emitted, _keyed, all_r = _reason_constants_in_source()
        assert all_r == set(REASON_DESCRIPTIONS)
