"""The four MCP tools (Phase 2 spec §22–§24, 3a §24).

Each tool is a thin adapter: fetch the wired-up state, call into the core, and
return the core's Pydantic model so the SDK derives the structured output from
the return type annotation. ``solve_optimization`` returns the core's result
through ``result_view``, which by default leaves out the entries that carry no
information. No optimization logic here.

Every core call that does real work (validate, recommend, solve) runs in a
worker thread through ``anyio.to_thread.run_sync`` (2026-09-09 review F-15):
they are synchronous and CPU-bound, and a large problem — ``recommend`` runs
the full validation once per registered backend — would otherwise freeze the
event loop and with it every other client of the server. So does what comes
before them (2026-11-18 review R-05): parsing the submitted document into
the model is a full ``model_validate``, around a second for a document of
several megabytes, and assembling the capabilities view asks every backend
whether it is available. Only ``get_state()`` stays on the event loop: its
lazy build is not guarded against two threads, and once built it is a read
of one module global.

A solve is also cancellable (batch 6 J): when the client cancels the
request, the solve is told to stop through a ``CancelToken`` and the
handler waits for its thread to return before the cancellation propagates,
so nothing keeps computing for a request nobody is waiting on.
"""

import functools
import logging
import time
from collections.abc import Callable
from typing import Annotated, Any

import anyio
import anyio.lowlevel
from mcp.server.mcpserver import Context
from pydantic import Field, WithJsonSchema, WrapValidator

from annealbridge.interfaces.mcp.models import (
    OptimizationCapabilities,
    ResultDetail,
    ToolSolveResult,
    build_capabilities,
)
from annealbridge.interfaces.mcp.result_view import view_result
from annealbridge.interfaces.mcp.server import (
    ANSWER_RULES,
    INFEASIBLE_ANSWER_RULE,
    get_state,
    mcp,
)
from annealbridge.interfaces.problem_input import (
    invalid_recommendation_result,
    invalid_solve_result,
    invalid_validation_result,
    parse_problem,
)
from annealbridge.models import OptimizationProblem, SolveError
from annealbridge.orchestration import (
    CancelToken,
    ProgressCallback,
    SolveCancelled,
    SolveProgress,
)
from annealbridge.validation import (
    BackendRecommendationResult,
    ProblemValidationResult,
)

logger = logging.getLogger(__name__)

# The ``problem`` argument as the tools declare it. The wrap validator hands
# the tool the submitted value without validating it: the SDK validates
# arguments before the tool runs and turns a failure into a plain-text tool
# error, whereas parsing inside the tool (``parse_problem``) lets a document
# that does not fit the schema come back as ``invalid_problem`` /
# ``valid: false`` with catalog codes, the same shape as a semantic error.
# The value is therefore *raw* (a dict, or whatever the host sent) until
# ``_parse`` has run — and what a tool accepts is decided there, by the
# model, never by the schema a host was shown.
_unvalidated = WrapValidator(lambda value, _handler: value)

# ``solve_optimization`` is the one tool that publishes the problem schema:
# structurally ``OptimizationProblem``'s own — same ``$defs``, same
# ``additionalProperties: false`` at every level — with the descriptions cut
# to a sentence at the ``tools/list`` boundary (``tool_surface``).
ProblemArgument = Annotated[OptimizationProblem, _unvalidated]

# ``validate_optimization_problem`` and ``recommend_backend`` take the very
# same document but publish it as a bare object that points at the schema
# instead of repeating it: three copies of the problem schema were most of
# what ``tools/list`` weighed. Looser for the host, not for the server — the
# document goes through the same ``parse_problem`` either way, so every
# unknown field, missing field and wrong type is still reported with its
# code, path and recommended_action.
ProblemDocumentArgument = Annotated[
    OptimizationProblem,
    _unvalidated,
    WithJsonSchema(
        {
            "type": "object",
            "description": (
                "The problem document, exactly as solve_optimization takes "
                "it: that tool's problem parameter publishes the schema, and "
                "the annealbridge://schema resource (or "
                "get_optimization_capabilities with include_schema: true) "
                "has every field's full description."
            ),
        }
    ),
]

# The one tool argument that is about the answer, not the problem. A value
# other than the two is refused by the SDK's argument validation, which names
# both; it is never read as the default.
DetailArgument = Annotated[
    ResultDetail,
    Field(
        description=(
            'How much of each solution to return. "compact", the default, '
            "leaves out the satisfied hard constraints, since every hard "
            "constraint holds in a returned solution, and the variables whose "
            "value is 0; an infeasible result is shortened the same way. "
            '"full" lists every constraint and every variable, '
            "which on a large problem can be too long for a host to show."
        )
    ),
]


def _parse(tool: str, problem: Any) -> OptimizationProblem | list[SolveError]:
    """``parse_problem``, logging a rejection by code and path only.

    Never the submitted values: a document can carry anything a user typed.
    """
    parsed = parse_problem(problem)
    if not isinstance(parsed, OptimizationProblem):
        logger.info(
            "Tool %r rejected the problem document: %s",
            tool,
            ", ".join(f"{error.code} at {error.path or '<document>'}" for error in parsed),
        )
    return parsed


def _progress_reporter(
    ctx: Context, cancel: CancelToken | None = None
) -> ProgressCallback:
    """Turn the core's progress events into MCP progress notifications.

    The core calls the callback on the worker thread ``solve`` runs on, so
    each event hops back to the event loop with ``anyio.from_thread.run``.
    ``ctx.report_progress`` is a no-op when the client sent no progress
    token, so a host that does not show progress costs one no-op round trip
    to the event loop per stage and nothing more.

    A notification that cannot be delivered (the client went away, the
    stream closed) is logged once at INFO and every later event is skipped:
    the solve itself must finish and return its result regardless, and one
    line says why the host saw nothing more. Only progress notifications are
    used — the MCP logging capability is deprecated in the 2026-07-28
    protocol and delivered only on a per-request opt-in.

    Once ``cancel`` is cancelled nothing more is sent: the request is gone,
    and a notification scheduled after the cancellation would otherwise
    still reach the client for it.
    """
    dropped = False

    def report(event: SolveProgress) -> None:
        nonlocal dropped
        if dropped or (cancel is not None and cancel.cancelled):
            return
        try:
            anyio.from_thread.run(
                _send_progress,
                ctx,
                cancel,
                float(event.step),
                float(event.total_steps),
                event.message,
            )
        except Exception as exc:
            dropped = True
            logger.info(
                "progress notification dropped (%s: %s); the remaining ones "
                "for this solve are skipped",
                type(exc).__name__,
                exc,
            )

    return report


async def _send_progress(
    ctx: Context,
    cancel: CancelToken | None,
    progress: float,
    total: float,
    message: str,
) -> None:
    """Send one progress notification unless the request is cancelled.

    Checked again here, on the event loop, where the watcher sets the
    token: the check on the worker thread alone would leave a window in
    which a notification already on its way still went out.
    """
    if cancel is not None and cancel.cancelled:
        return
    await ctx.report_progress(progress, total, message)


@mcp.tool()
async def get_optimization_capabilities(
    include_schema: Annotated[
        bool,
        Field(
            description=(
                "Whether to include the full OptimizationProblem JSON Schema "
                "as problem_json_schema. The default false keeps the response "
                "small; pass true only when the schema itself is needed, e.g. "
                "for integer variables or an unfamiliar field."
            )
        ),
    ] = False,
) -> OptimizationCapabilities:
    """Describe what this optimization server accepts and which solver backends
    are usable right now.

    Call this when you need the supported problem vocabulary (variable types,
    constraint operators, objective terms, accepted schema versions) or, per
    backend, whether it is installed/configured (available), whether server
    policy permits it (enabled), and its resource limits. It is not required
    before every problem: for a small binary problem on a local backend the
    example at the end of the annealbridge://guide resource already shows the
    document shape. This performs no solving and no network requests.

    problem_json_schema is null unless include_schema is true: the full
    problem JSON schema, with every field's complete description, is several
    times the size of everything else here. Ask for it (or read the
    annealbridge://schema resource) when the document needs more than the
    example shows, or before inventing a field.

    schema_versions lists every problem schema version this server accepts,
    newest last; each accepts everything the one before it does. "1.0" covers
    binary variables and linear constraints, "1.1" adds integer variables,
    "1.2" cardinality_constraints and "1.3" templates (index_sets,
    parameters, variable_families and the *_templates fields).
    supported_constraint_operators applies to cardinality constraints too.
    """
    state = get_state()
    return await anyio.to_thread.run_sync(
        functools.partial(
            build_capabilities,
            state.registry,
            state.policy,
            include_schema=include_schema,
        )
    )


@mcp.tool()
async def validate_optimization_problem(
    problem: ProblemDocumentArgument,
) -> ProblemValidationResult:
    """Check a structured optimization problem without solving it.

    Returns every error at once (each with a code, a path and a
    recommended_action), advisory warnings, and an estimate of the compiled
    variable count including slack bits. Call this before solve_optimization
    when planning to use a remote backend, so problems can be fixed before
    spending quota, or when the problem is large (many variables, wide
    integer ranges). On a local backend solve_optimization can be called
    directly: an invalid document returns status invalid_problem with the
    same errors and recommended_action. Nothing is compiled or solved and no
    network requests are made. solve_optimization reports the same warnings
    for the same backend, so skipping this call never hides them; calling it
    first only saves the solve.

    A document that does not fit the schema — a field the schema does not
    declare (never ignored), a missing required field, a value of the wrong
    type — comes back as valid: false with every such error at once, coded
    UNKNOWN_FIELD, MISSING_FIELD or INVALID_FIELD_VALUE and naming its path.
    Semantic errors are reported once the document fits the schema. A
    "version": "1.3" document with templates is expanded first and the
    expanded problem is what gets checked and estimated; an error in a
    template, or in an entry it generated, names the template's own path
    (for example constraint_templates[0].terms[1].variable).

    The estimate follows the model type the chosen backend compiles to. On a
    bqm backend it counts the slack bits of every inequality constraint plus
    the binary-encoding bits of every integer variable, so a wider
    lower_bound..upper_bound range costs more compiled variables; a hard
    cardinality constraint with operator "<=" and rhs 1 (at most one) is a
    pairwise penalty there and has no slack bits, and in a document of
    version "1.2" or later a hard linear at-most-one gets the advisory
    warning CARDINALITY_FORM_AVAILABLE. On a cqm backend integer variables
    are native and no encoding bits are counted.
    """
    parsed = await anyio.to_thread.run_sync(
        _parse, "validate_optimization_problem", problem
    )
    if not isinstance(parsed, OptimizationProblem):
        return invalid_validation_result(parsed)
    return await anyio.to_thread.run_sync(get_state().service.validate, parsed)


@mcp.tool()
async def recommend_backend(
    problem: ProblemDocumentArgument,
) -> BackendRecommendationResult:
    """Rank the solver backends of this server for a given problem, without solving it.

    Advisory only: solve_optimization always uses problem.solver.backend exactly as
    given and never substitutes a backend. Each entry reports whether the backend is
    usable right now (installed, credentialed, permitted by policy, within limits),
    the model type it would compile to, deterministic reason codes, blocking errors,
    and the same warnings validate_optimization_problem would give for that backend.
    Based only on the problem structure, backend capabilities and server policy —
    no cost estimation, no network requests, no quota consumed. The entries are
    ordered best first, so the first usable entry is the default choice when the
    user named no backend.

    Reason codes: R_INTEGER_NATIVE when the backend compiles to cqm and takes
    integer variables as they are, R_INTEGER_ENCODED when it compiles to bqm and
    must binary-encode them, and R_INTEGER_BLOWUP when that encoding also raises
    an INTEGER_QUADRATIC_BLOWUP warning (ranked after the ones without it). Among
    backends of the same kind, R_DENSE_STRENGTH marks one that declares it reaches
    the same energy as its peers in a fraction of the time on large dense
    unconstrained models, when this problem is one (ranked ahead of its
    neighbours), R_EXACT_COUNT_STRENGTH one that declares better answers, at the
    price of time, when every variable is under a hard "exactly N" rule and the
    hard rules only count (ranked ahead too), and R_PENALTY_WEAKNESS one that
    declares a lower hit rate on models whose hard constraints compile to
    penalties, when this problem has an effective hard constraint (ranked behind
    them). All are bqm-path shapes, so a backend that compiles to cqm is never
    matched, and none changes which backends are usable.

    A document that does not fit the schema comes back as valid: false with every
    such error at once (UNKNOWN_FIELD, MISSING_FIELD or INVALID_FIELD_VALUE) and
    no ranking. A "version": "1.3" document with templates is expanded first and
    ranked as the expanded problem; an error in a template names the template's
    own path.
    """
    parsed = await anyio.to_thread.run_sync(_parse, "recommend_backend", problem)
    if not isinstance(parsed, OptimizationProblem):
        return invalid_recommendation_result(parsed)
    return await anyio.to_thread.run_sync(get_state().service.recommend, parsed)


# What a host shows for solve_optimization. A constant rather than the
# function's docstring because it ends in the infeasible and answer rules,
# the same text the instructions and the prompts carry: a host that defers or
# cuts one of the three still delivers another. The second paragraph stays
# near the front because Claude Code's tool search matches a query against
# the first part of a description only. The length is held by
# tests/mcp/test_host_limits.py; what does not fit is in annealbridge://guide.
SOLVE_DESCRIPTION = (
    """\
Solve a structured binary or bounded-integer combinatorial optimization
problem.

Use this when the user asks which items to take within a budget, weight or
capacity, how to assign people or jobs to seats, shifts or machines, in
which order to visit a handful of places, or how to split things into
groups or pick a subset that meets several requirements at once — anything
expressible as yes/no or bounded-count decisions with a linear or quadratic
score and linear rules, even when the user never says "optimization".

Call this only after translating the user's request into a problem
document: explicit binary or bounded-integer variables, an objective
(linear/quadratic, minimize or maximize), and hard or soft linear or
cardinality constraints. Before a first document read the
annealbridge://guide resource: the modeling rules, templates for a large
regular problem and a complete example. annealbridge://schema has every
field's full description.

What no error message will tell you: soft constraint weights are in
objective units. Leave solver.penalty_multiplier at its default. Leave
solver.postprocess at its default, "auto": on a backend that is not
exhaustive it repairs and improves the samples of a problem with a hard
constraint. Write order and timing as at-most-one constraints over start
slots, never as a comparison of weighted sums of start times.

On a local backend call this directly: an invalid document comes back as
status invalid_problem with every error at once and a recommended_action.
Call validate_optimization_problem first only before a remote backend or
for a large problem. When the user named no backend, call recommend_backend
and write its first usable entry into problem.solver.backend; ask the user
first when that is a remote one.

Returns ranked feasible solutions, each with its nonzero variables and soft
constraint results (detail "full" lists everything), or a structured error
with a recommended_action. Read the result's warnings before trusting a
weaker answer than expected.

"""
    + INFEASIBLE_ANSWER_RULE
    + "\n"
    + ANSWER_RULES
).strip()


@mcp.tool(description=SOLVE_DESCRIPTION)
async def solve_optimization(
    problem: ProblemArgument, ctx: Context, detail: DetailArgument = "compact"
) -> ToolSolveResult:
    """Validate, compile, solve, re-validate and rank one problem.

    The host is shown ``SOLVE_DESCRIPTION``, not this docstring.
    """
    started = time.perf_counter()
    # Parsed on a worker thread of its own, before the state is touched, so
    # a document that fails the schema is answered without building it. The
    # thread is awaited to its end even when the request is cancelled
    # meanwhile; the cancellation then takes effect at the first checkpoint
    # of ``_run_cancellable``, before any solve has started.
    parsed = await anyio.to_thread.run_sync(_parse, "solve_optimization", problem)
    if not isinstance(parsed, OptimizationProblem):
        return view_result(invalid_solve_result(parsed, started), detail)
    state = get_state()
    cancel = CancelToken()
    # One progress notification as each stage of each attempt starts
    # ("attempt 2 of 3: solving on simulated_annealing"), for hosts that
    # asked for progress; see ``_progress_reporter``.
    on_progress = _progress_reporter(ctx, cancel)

    def solve() -> ToolSolveResult:
        # The view is taken here too, off the event loop: it walks every
        # evaluation of every solution.
        result = state.service.solve(parsed, on_progress=on_progress, cancel=cancel)
        return view_result(result, detail)

    return await _run_cancellable(solve, cancel)


async def _run_cancellable(
    solve: Callable[[], ToolSolveResult], cancel: CancelToken
) -> ToolSolveResult:
    """Run ``solve`` on a worker thread; a cancelled request stops it.

    The SDK cancels the handler's scope when the client cancels the request
    (``notifications/cancelled``, or the in-process client abandoning the
    call). The worker thread cannot be cancelled from outside, so:

    - the thread is awaited with ``abandon_on_cancel=False``: the await is
      shielded and returns only once the thread has, so the handler never
      finishes while the solve is still running;
    - a watcher task beside it sleeps until that same cancellation reaches
      it and then cancels the token, which the solve polls at its
      checkpoints; the solve stops soon after and raises SolveCancelled;
    - the outcome is caught *inside* the task group, so it is never wrapped
      in an ``ExceptionGroup``, and once the group has closed a
      SolveCancelled becomes the pending anyio cancellation again through
      one checkpoint (raising the cancellation class by hand would not be
      recognised as a cancellation). The re-raise after it is the fallback
      for a token cancelled without one.

    On the normal path the watcher is stopped when the solve returns; that
    cancels the token too, harmlessly, since nothing polls it any more.
    """

    async def watch() -> None:
        try:
            await anyio.sleep_forever()
        finally:
            cancel.cancel()

    outcome: ToolSolveResult | BaseException
    async with anyio.create_task_group() as group:
        group.start_soon(watch)
        try:
            outcome = await anyio.to_thread.run_sync(solve, abandon_on_cancel=False)
        except BaseException as exc:
            outcome = exc
        group.cancel_scope.cancel()
    if isinstance(outcome, SolveCancelled):
        await anyio.lowlevel.checkpoint()
    if isinstance(outcome, BaseException):
        raise outcome
    return outcome
