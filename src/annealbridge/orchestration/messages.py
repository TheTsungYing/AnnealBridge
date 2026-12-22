"""Solve result message wording (split out of ``optimizer.py``)."""

from collections.abc import Callable
from typing import Literal

from annealbridge.models import (
    Solution,
    SolveAttempt,
    SolveError,
    catalog_error,
)

_BudgetCut = Literal["exhaustive", "no_hard_penalty", "remote_retries_disabled"]


def _infeasible_message(
    proven: bool,
    cut_reason: _BudgetCut | None,
    attempts_made: int,
    *,
    wall_clock_limited: bool = False,
) -> tuple[str, list[SolveError]]:
    """The infeasible result's message and warnings (3a §16.2 steps 16–17).

    Pure so each wording can be pinned by a test without a backend, a
    compiler and a policy behind it. ``wall_clock_limited`` (batch 6 J):
    the wall-clock limit cut the search short, which then is the reason
    given; the WALL_CLOCK_LIMIT_REACHED warning is added by the service.
    ``proven`` and a cut search do not meet: the service never calls an
    interrupted enumeration a proof (2026-11-18 review R-18), so an
    exhaustive backend the limit stopped part-way gets this wording too.
    """
    warnings: list[SolveError] = []
    if wall_clock_limited and not proven:
        message = (
            f"No feasible solution found before solver.wall_clock_limit_seconds "
            f"ran out ({attempts_made} attempt(s)); the search was cut short, "
            f"so the problem may still be feasible with more time"
        )
    elif proven:
        message = (
            "No feasible solution exists: the exhaustive backend "
            "enumerated every assignment"
        )
    elif cut_reason == "exhaustive":
        message = (
            "No feasible solution found: the exhaustive backend "
            "returned no samples, so infeasibility is not proven"
        )
    elif cut_reason == "no_hard_penalty":
        # §16.2 step 16 / §16.3: one attempt, nothing to retune.
        message = (
            "No feasible solution found: the constraint-model backend "
            "returned no sample satisfying the hard constraints under "
            "independent validation; infeasibility is not proven"
        )
    elif cut_reason == "remote_retries_disabled":
        message = (
            "No feasible solution found in 1 attempt; server policy "
            "disables automatic remote retries"
        )
        warnings.append(
            catalog_error(
                "REMOTE_RETRIES_DISABLED",
                "1 attempt was made; server policy disables "
                "automatic remote retries to protect quota",
            )
        )
    else:
        message = (
            f"No feasible solution found in {attempts_made} attempt(s); "
            "the problem may still be feasible under a different "
            "solver configuration"
        )
    return message, warnings


def _exact_number(value: float) -> str:
    """Render integral floats without a trailing ``.0`` (``17``, not ``17.0``).

    Non-integral values keep their full ``repr``: the message is meant to
    be quoted, so it must not say ``1.23457e+06`` for an objective the
    result records as ``1234567.5``. Deliberately not the CLI's
    ``_format_number``, which rounds with ``:g`` for a table.
    """
    if float(value).is_integer():
        return str(int(value))
    return repr(float(value))


def _success_message(
    backend: str,
    direction: str,
    optimality_proven: bool,
    attempt: SolveAttempt,
    solutions: list[Solution],
) -> str:
    """The success result's one-line summary, for an agent to relay as is.

    Built only from facts the result already carries — the backend, the
    proof flag, the rank-1 objective and soft violation, and the attempt's
    candidate counts — so it is deterministic: no timings, no random
    values, and (like every recommended_action) no configuration value or
    limit. Pure so each wording can be pinned by a test without a backend.

    ``solutions`` must be non-empty with rank 1 first, as ``process_candidates``
    returns it. The soft violation is quoted exactly as ``soft_violation_score``
    records it, tolerance-free like the field itself. Only the unproven
    wording can name a later attempt: an exhaustive backend, the only kind
    that proves optimality, is given a single attempt (``_max_attempts``).
    """
    best = solutions[0]
    objective = f"rank 1 has objective {_exact_number(best.objective_value)}"
    if best.soft_violation_score > 0:
        objective += (
            f" with soft violation {_exact_number(best.soft_violation_score)}"
        )
    objective += f" ({direction})"
    if optimality_proven:
        return (
            f"{backend} proved optimality: {objective}; "
            f"{attempt.feasible_samples} of {attempt.unique_samples} distinct "
            f"candidates were feasible, {len(solutions)} returned."
        )
    on_attempt = f" on attempt {attempt.attempt}" if attempt.attempt > 1 else ""
    # Batch 4 (G): the counts above are the solver's own; say what
    # post-processing added and where rank 1 came from, so the numbers
    # still add up for a reader (postprocess spec §5).
    postprocessed = ""
    if attempt.postprocess is not None and attempt.postprocess.feasible_added:
        postprocessed += (
            f"; post-processing added {attempt.postprocess.feasible_added} "
            f"feasible assignment(s)"
        )
    if best.source != "solver":
        postprocessed += f"; rank 1 was produced by post-processing ({best.source})"
    return (
        f"{backend} found {attempt.unique_samples} distinct candidates "
        f"({attempt.feasible_samples} feasible), {len(solutions)} "
        f"returned{on_attempt}: {objective}{postprocessed}; optimality is "
        f"not proven."
    )


def _postprocess_limit_warnings(
    reached: list[tuple[int, list[str]]],
) -> list[SolveError]:
    """At most one POSTPROCESS_LIMIT_REACHED for the whole solve (spec §6).

    ``reached`` lists ``(attempt, limit names)`` for every attempt whose
    post-processing stopped at a ceiling; empty means no warning.
    """
    if not reached:
        return []
    ceilings = {
        "evaluations": "the max_postprocess_evaluations budget",
        "steps": "the per-assignment step cap",
    }
    detail = "; ".join(
        f"attempt {attempt}: " + ", ".join(ceilings[name] for name in names)
        for attempt, names in reached
    )
    return [
        catalog_error(
            "POSTPROCESS_LIMIT_REACHED",
            f"Post-processing stopped at a ceiling before finishing ({detail}); "
            "every returned solution is still re-validated against the "
            "original problem",
        )
    ]


# When a successful attempt counts as "not converged": at least this many
# samples, of which at least 19 in 20 are different assignments. Measured on
# main 10030cf, default parameters, 20 seeds per case: three mid-size
# problems with hard constraints (a 60-item knapsack, a 140-variable roster,
# an 8-city tour) gave 98-100 distinct assignments per 100 reads whenever
# rank 1 was far from the optimum, the same problems on a backend that did
# find the optimum at most 92, and the seven bundled examples at most 49.
# Below the minimum a run says nothing either way (one read is always
# "all distinct").
_UNCONVERGED_MIN_SAMPLES = 20
_UNCONVERGED_DISTINCT_NUMERATOR = 19
_UNCONVERGED_DISTINCT_DENOMINATOR = 20


def _postprocess_recommendation(
    status: str,
    attempt: SolveAttempt | None,
    *,
    applicable: bool,
    one_step_improves: Callable[[], bool] | None = None,
) -> list[SolveError]:
    """At most one POSTPROCESS_RECOMMENDED for a result of doubtful quality.

    Advice only: the status, the solutions and their ranking are whatever
    they were, and post-processing is never switched on for the caller.

    ``applicable`` is the part the service decides from the request: the
    backend is not exhaustive, ``solver.postprocess`` is ``none``, the
    problem has at least one hard constraint, and the wall-clock limit did
    not cut the solve (a cut search already carries WALL_CLOCK_LIMIT_REACHED
    and its sample counts describe a partial run). ``attempt`` is the
    attempt the result comes from: the successful one, or the last.

    Three signs, the first two read from that attempt's own counts:

    * ``infeasible`` although candidates came back: none of them was
      feasible and nothing tried to repair one;
    * ``success`` with (nearly) every sample a different assignment: no two
      reads agree on an answer, so nothing suggests the search converged
      and rank 1 is simply the best of an unconverged sample. The share of
      feasible samples is deliberately not used -- a penalty model can
      return almost only feasible assignments and still be far from the
      optimum;
    * ``success`` although changing a single variable of rank 1 already gives
      a better feasible assignment (``one_step_improves``, asked only when
      the counts show nothing). Reads that all agree look converged, yet
      they can agree on a poor answer: a backend that returned nothing but
      "take everything" and "take nothing" for a knapsack ranks the empty
      selection first.

    Pure, so each wording and each threshold can be pinned by a test.
    """
    if not applicable or attempt is None:
        return []
    received = attempt.samples_received
    unique = attempt.unique_samples
    if status == "infeasible" and unique >= 1:
        message = (
            f"None of the {unique} distinct candidate(s) of the last attempt "
            "satisfies the hard constraints, and post-processing is off "
            "(solver.postprocess is none), so no infeasible sample was repaired"
        )
    elif (
        status == "success"
        and received >= _UNCONVERGED_MIN_SAMPLES
        and unique * _UNCONVERGED_DISTINCT_DENOMINATOR
        >= received * _UNCONVERGED_DISTINCT_NUMERATOR
    ):
        message = (
            f"The {received} samples the backend returned are {unique} "
            "different assignments: hardly any two reads agree, so the search "
            "shows no sign of convergence and rank 1 may be far from the best "
            "feasible solution; post-processing is off (solver.postprocess is "
            "none), so no sample was repaired or improved"
        )
    elif (
        status == "success" and one_step_improves is not None and one_step_improves()
    ):
        message = (
            "Changing a single variable of rank 1 by one already gives a better "
            "solution that satisfies every hard constraint, so rank 1 is not "
            "even a local optimum; post-processing is off (solver.postprocess "
            "is none), so no sample was repaired or improved"
        )
    else:
        return []
    return [catalog_error("POSTPROCESS_RECOMMENDED", message)]


def _wall_clock_limit_warnings(
    cut_attempts: list[int], retry_skipped: bool
) -> list[SolveError]:
    """One WALL_CLOCK_LIMIT_REACHED for a solve the limit cut short (batch 6 J).

    ``cut_attempts`` are the attempts that stopped with work left and
    ``retry_skipped`` says a retry was not started; with neither there is
    no warning. The text says what was cut and that the result depends on
    timing, so it can differ between runs even with a seed.
    """
    parts = []
    if cut_attempts:
        parts.append(
            "attempt " + ", ".join(str(attempt) for attempt in cut_attempts)
            + " stopped with work left"
        )
    if retry_skipped:
        parts.append("no further retry was started")
    if not parts:
        return []
    return [
        catalog_error(
            "WALL_CLOCK_LIMIT_REACHED",
            f"solver.wall_clock_limit_seconds ran out ({'; '.join(parts)}); "
            "the result comes from a partial search that depends on timing, "
            "so it may differ between runs even with a seed, and every "
            "returned solution is still re-validated against the original "
            "problem",
        )
    ]
