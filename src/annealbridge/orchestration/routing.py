"""Solver routing: rank the registry's backends for a problem (3a spec §23).

**Advisory only, never a substitute.** ``solve`` uses the backend the user
named and nothing here writes to ``problem.solver.backend`` (overview
principle 5). The ranking is deterministic and free: it reads each
backend's *declaration* and the policy, runs the validator's advisory
layer, and never solves, compiles, builds a sampler, touches the network,
calls ``resolve_time_limit()`` or takes a concurrency slot.

This module knows no concrete backend or compiler (spec §4, §13.3): it
dispatches on ``SolverCapabilities`` flags and on the ``ModelCompiler`` /
``SolverBackend`` protocols only.

One ``recommend`` does the backend-independent validation once (2026-11-18
review R-06): every backend is still validated, but they share a
``ValidationCache`` for everything that does not depend on the backend, and
the facts about the problem's shape are worked out once. Each backend's
entry is what validating it on its own would give.
"""

from collections.abc import Callable

from annealbridge.compiler.base import ModelCompiler
from annealbridge.models import (
    ModelType,
    OptimizationProblem,
    SolveError,
    SolverCapabilities,
)
from annealbridge.orchestration.limits import (
    compiled_variable_limit_error,
    exact_variable_limit_error,
    gate_errors,
    no_compiler_error,
    postprocess_limit_errors,
    preference_limit_errors,
    select_model_type,
)
from annealbridge.orchestration.policy import ExecutionPolicy
from annealbridge.solvers.registry import SolverRegistry
from annealbridge.validation import (
    BackendRecommendation,
    BackendRecommendationResult,
    ExpandedProblem,
    ValidationCache,
    expand_problem,
    validate_expanded,
)
from annealbridge.validation.estimates import (
    is_exact_count_cover,
    is_large_dense,
    is_penalty_dominated,
)

# Reason codes are a fixed vocabulary (spec §23.4); they are not error codes
# and live outside the error catalog. A test checks every code emitted by
# ``recommend`` has an entry here.
REASON_DESCRIPTIONS: dict[str, str] = {
    "R_UNUSABLE": "A solve on this backend would fail right now; see `blocking`.",
    "R_EXACT_FITS": (
        "The estimated compiled variables fit the exhaustive backend limit, so "
        "it can prove optimality and infeasibility."
    ),
    "R_EXACT_NEAR_LIMIT": (
        "Within the exhaustive backend limit but close to it; expect noticeable "
        "run time and memory."
    ),
    "R_EXACT_OVER_LIMIT": (
        "The estimated compiled variables exceed the exhaustive backend limit; "
        "a solve would be refused."
    ),
    "R_LOCAL_HEURISTIC": (
        "Local heuristic: free and retryable, but optimality is not guaranteed."
    ),
    "R_NATIVE_CONSTRAINTS": (
        "Hard constraints are expressed natively in the model, with no penalty "
        "or slack variables."
    ),
    "R_REMOTE": "Remote backend; consumes quota.",
    "R_SINGLE_SAMPLE": (
        "Usually returns a single sample, so the effective top_k is at most 1."
    ),
    "R_DENSE_FOR_QPU": (
        "The problem is likely too dense or too large for minor-embedding."
    ),
    # 3b spec §17: integer variables.
    "R_INTEGER_NATIVE": (
        "Integer variables are passed to the model natively, with no binary "
        "encoding."
    ),
    "R_INTEGER_ENCODED": (
        "Integer variables are binary-encoded; the compiled size grows with "
        "the range."
    ),
    "R_INTEGER_BLOWUP": (
        "Binary-encoding the integer variables yields many quadratic "
        "interactions on this backend (INTEGER_QUADRATIC_BLOWUP); a backend "
        "that takes integers natively ranks ahead of it."
    ),
    # 2026-09-17: structure fit, matched against the backend's declaration.
    "R_DENSE_STRENGTH": (
        "Declares that on large dense unconstrained models it reaches the same "
        "energy as its peers in a fraction of the time, and this problem is "
        "one; ranked ahead of the other backends in its tier."
    ),
    "R_EXACT_COUNT_STRENGTH": (
        "Declares measured better answers on problems of moderate size whose "
        "hard constraints only count variables and put every variable under "
        "an \"exactly N\" rule, and this problem is one; ranked ahead of the "
        "other backends in its tier. Expect a longer solve, and a slice of "
        "reads that has started cannot be stopped part-way."
    ),
    "R_PENALTY_WEAKNESS": (
        "Declares a measured lower hit rate on models whose hard constraints "
        "compile to penalties, and this problem has an effective hard "
        "constraint on the bqm path; ranked behind the other backends in its "
        "tier."
    ),
}


# Facts about the problem that no backend changes, remembered for one
# ``recommend`` call: a key naming the fact and its arguments -> the answer.
_ShapeMemo = dict[tuple, bool]


def _once(memo: _ShapeMemo, key: tuple, compute: Callable[[], bool]) -> bool:
    """``compute()``, worked out on first use and remembered under ``key``."""
    if key not in memo:
        memo[key] = compute()
    return memo[key]


def _has_hard_constraint(problem: OptimizationProblem) -> bool:
    return any(constraint.type == "hard" for constraint in problem.all_constraints())


def _has_integer_variable(problem: OptimizationProblem) -> bool:
    return any(variable.type == "integer" for variable in problem.variables)


def _tier(
    caps: SolverCapabilities,
    model_type: ModelType | None,
    warning_codes: set[str],
    problem: OptimizationProblem,
    reasons: list[str],
    memo: _ShapeMemo,
) -> int:
    """Spec §23.3 step 3.3: the capability tier, appending its reason code(s)."""
    if caps.exhaustive:
        if "EXACT_OVER_LIMIT" in warning_codes:
            reasons.append("R_EXACT_OVER_LIMIT")
            return 1
        if "EXACT_NEAR_LIMIT" in warning_codes:
            reasons.append("R_EXACT_NEAR_LIMIT")
            return 1
        reasons.append("R_EXACT_FITS")
        return 0
    if not caps.remote:
        reasons.append("R_LOCAL_HEURISTIC")
        return 2
    if model_type == "cqm" and _once(
        memo, ("hard_constraint",), lambda: _has_hard_constraint(problem)
    ):
        reasons.append("R_NATIVE_CONSTRAINTS")
        return 3
    reasons.append("R_REMOTE")
    if not caps.returns_multiple_samples and problem.solver.top_k > 1:
        reasons.append("R_SINGLE_SAMPLE")
    return 4


def _structure_fit(
    caps: SolverCapabilities,
    model_type: ModelType | None,
    problem: OptimizationProblem,
    estimated_variables: int | None,
    reasons: list[str],
    memo: _ShapeMemo,
) -> int:
    """Structure fit (2026-09-17): the sort key element after the tier.

    Matches the backend's declaration against the problem's shape and
    appends the reason: ``0`` when it declares strength on large dense
    unconstrained models or on exact-count models and the problem is one,
    ``2`` when it declares weakness on penalty-dominated models and the
    problem is one, ``1`` otherwise. All are bqm-path shapes
    (``validation.estimates``), so a declaration on a cqm path never
    matches. The two strengths are exclusive (large dense requires no
    effective hard constraint, exact-count at least one), so a backend
    declaring both matches at most one of them. An exact-count problem is
    always penalty-dominated too: for a backend declaring that strength and
    the weakness, the strength decides, being measured on the narrower
    shape, and only its reason is given. Without a size
    estimate nothing matches. Like the tier reasons, the reason is appended
    whether or not the backend is usable: it describes the fit, and
    ``R_UNUSABLE`` plus ``blocking`` already say the backend cannot run.
    """
    if estimated_variables is None:
        return 1
    if caps.strong_on_large_dense and _once(
        memo,
        ("large_dense", estimated_variables, model_type),
        lambda: is_large_dense(problem, estimated_variables, model_type),
    ):
        reasons.append("R_DENSE_STRENGTH")
        return 0
    if caps.strong_on_exact_counts and _once(
        memo,
        ("exact_count_cover", estimated_variables, model_type),
        lambda: is_exact_count_cover(problem, estimated_variables, model_type),
    ):
        reasons.append("R_EXACT_COUNT_STRENGTH")
        return 0
    if caps.weak_on_penalty_dominated and _once(
        memo,
        ("penalty_dominated", model_type),
        lambda: is_penalty_dominated(problem, model_type),
    ):
        reasons.append("R_PENALTY_WEAKNESS")
        return 2
    return 1


def _assess(
    expansion: ExpandedProblem,
    backend_name: str,
    registry: SolverRegistry,
    policy: ExecutionPolicy,
    compilers: dict[ModelType, ModelCompiler],
    cache: ValidationCache,
    memo: _ShapeMemo,
) -> tuple[tuple[int, int, int, int], BackendRecommendation]:
    """Spec §23.3 step 2 for one backend.

    Returns its sort key (registry order excluded) and its still-unranked
    recommendation entry. Everything is judged on the expanded problem;
    its validation maps paths back to the templates (schema 1.3 spec §14.8).
    ``cache`` and ``memo`` are this ``recommend`` call's own: what the
    validation and the shape checks do not need the backend for.
    """
    problem = expansion.problem
    assert problem is not None  # recommend() refused an expansion error
    backend = registry.get(backend_name)
    caps = backend.capabilities

    # Same gates and the same limit check as solve (§16.2 steps 3–5, 8),
    # applied to *this* candidate: the user's preferences may exceed one
    # backend's declared limit and not another's. gate_errors calls
    # is_available() lazily and that check reads local config only.
    blocking: list[SolveError] = []
    gate = gate_errors(backend_name, backend, policy)
    if gate is not None:
        blocking.extend(gate[2])
    blocking.extend(preference_limit_errors(caps, problem.solver, policy))
    blocking.extend(postprocess_limit_errors(problem, caps, policy))

    # Same rule as solve/validate (§16.1), so the estimate describes the
    # path the problem would actually take on this backend.
    model_type = select_model_type(caps, compilers)
    if model_type is None:
        blocking.append(no_compiler_error(backend_name, caps, path="solver.backend"))

    variable_limit = int(policy.required_limit("variables"))
    validation = validate_expanded(
        expansion,
        capabilities=caps,
        max_compiled_variables=variable_limit,
        model_type=model_type,
        cache=cache,
    )
    # recommend() has already refused every backend-independent error, so
    # an error left here is this backend's own (a seed outside the range it
    # declares). solve would refuse the problem with it, so it blocks.
    blocking.extend(validation.errors)
    warning_codes = {warning.code for warning in validation.warnings}
    if caps.exhaustive and "EXACT_OVER_LIMIT" in warning_codes:
        # What is only advice for validate() is a refusal for solve
        # (§16.2 step 9), so it blocks here.
        blocking.append(
            exact_variable_limit_error(
                validation.estimated_compiled_variables,
                variable_limit,
                path="solver.backend",
            )
        )
    if validation.estimated_compiled_variables is not None:
        # A backend's own compiled-size ceiling: the same refusal solve
        # gives (§16.2 step 9), from the same estimate.
        declared_error = compiled_variable_limit_error(
            caps, validation.estimated_compiled_variables, path="solver.backend"
        )
        if declared_error is not None:
            blocking.append(declared_error)
    usable = not blocking

    reasons: list[str] = []
    if not usable:
        reasons.append("R_UNUSABLE")
    dense = "DENSE_FOR_QPU" in warning_codes
    if dense:
        reasons.append("R_DENSE_FOR_QPU")
    # 3b spec §17: a BQM path whose integer encoding blows up the quadratic
    # interactions sorts with DENSE_FOR_QPU, behind the backends that do not.
    blowup = "INTEGER_QUADRATIC_BLOWUP" in warning_codes
    if blowup:
        reasons.append("R_INTEGER_BLOWUP")
    tier = _tier(caps, model_type, warning_codes, problem, reasons, memo)
    # Informational only (no tier change, §17): how this path takes integers.
    if _once(memo, ("integer_variable",), lambda: _has_integer_variable(problem)):
        if model_type == "cqm":
            reasons.append("R_INTEGER_NATIVE")
        elif model_type == "bqm":
            reasons.append("R_INTEGER_ENCODED")
    structure_fit = _structure_fit(
        caps, model_type, problem, validation.estimated_compiled_variables, reasons, memo
    )

    key = (0 if usable else 1, 1 if dense or blowup else 0, tier, structure_fit)
    entry = BackendRecommendation(
        rank=0,  # assigned after sorting
        backend=backend_name,
        usable=usable,
        model_type=model_type,
        reasons=reasons,
        blocking=blocking,
        warnings=validation.warnings,
        estimated_compiled_variables=validation.estimated_compiled_variables,
    )
    return key, entry


def recommend(
    problem: OptimizationProblem,
    registry: SolverRegistry,
    policy: ExecutionPolicy,
    compilers: dict[ModelType, ModelCompiler],
) -> BackendRecommendationResult:
    """Rank every registered backend for ``problem`` (spec §23.3).

    Deterministic: the same problem, registry, policy and compilers give
    the same result. Sort key, ascending: usable first, then neither
    DENSE_FOR_QPU nor INTEGER_QUADRATIC_BLOWUP, then capability tier
    (exhaustive that fits → local heuristic → remote with native constraints
    → other remote), then structure fit (a declared strength the problem's
    shape matches, on large dense or on exact-count models → neutral → a
    declared weakness it matches, see
    :func:`_structure_fit`), then registry order. ``rank`` counts from 1.
    Integer variables add a reason (native or binary-encoded) but no tier
    (3b §17).

    A problem with schema 1.3 templates is expanded here first, under the
    policy's ``max_template_bindings`` (spec §14.8): an expansion error is
    the answer, and otherwise every backend is assessed on the expanded
    problem, the expansion's warnings leading each backend's warnings.
    """
    expansion = expand_problem(
        problem,
        max_template_bindings=int(policy.required_limit("template_bindings")),
    )
    # One cache for the error pass and every backend, gone when this returns.
    cache = ValidationCache()
    errors = validate_expanded(expansion, errors_only=True, cache=cache).errors
    if errors:
        return BackendRecommendationResult(valid=False, errors=errors)

    memo: _ShapeMemo = {}
    assessed = [
        (_assess(expansion, name, registry, policy, compilers, cache, memo), index)
        for index, name in enumerate(registry.names())
    ]
    assessed.sort(key=lambda item: (*item[0][0], item[1]))
    recommendations = [
        entry.model_copy(update={"rank": rank})
        for rank, ((_key, entry), _index) in enumerate(assessed, start=1)
    ]
    return BackendRecommendationResult(valid=True, recommendations=recommendations)
