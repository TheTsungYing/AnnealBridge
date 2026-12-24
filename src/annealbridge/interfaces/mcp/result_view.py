"""Which part of a solve result ``solve_optimization`` hands to a host.

A result lists every constraint and every variable of every returned
solution. For a two-week roster of a dozen people that is several hundred
thousand characters, nearly all of it saying that a hard constraint holds or
that a variable is 0, and a host that cuts or defers a long result keeps the
rest from the agent as well. The compact view leaves exactly those entries
out:

* a hard constraint that is satisfied. Every hard constraint holds in a
  returned solution (``hard_constraints_satisfied`` says so), so the entry
  repeats what is already known; one the closest candidate breaks stays;
* a variable whose value is 0. One that is not listed is 0;
* a violation rate of 0 in the diagnostics of an infeasible result. A hard
  constraint that is not listed was broken by none of the candidates.

Nothing else is touched, and nothing is decided here: every candidate was
validated and ranked in full by the core, and this only chooses what is
reported. The full view is the core's result unchanged.

Pure functions: the core's result is read, never modified.
"""

from typing import Any

from pydantic import BaseModel

from annealbridge.interfaces.mcp.models import (
    ResultDetail,
    ToolClosestCandidate,
    ToolInfeasibilityDiagnostics,
    ToolSolution,
    ToolSolveResult,
)
from annealbridge.models import SolveResult
from annealbridge.models.solution import (
    ClosestCandidate,
    InfeasibilityDiagnostics,
    Solution,
)

__all__ = ["view_result"]


def view_result(result: SolveResult, detail: ResultDetail) -> ToolSolveResult:
    """``result`` as the tool returns it: the ``detail`` view, marked as such."""
    fields = _fields(result)
    fields["solutions"] = [
        ToolSolution.model_construct(**_assignment_fields(solution, detail))
        for solution in result.solutions
    ]
    if result.infeasibility is not None:
        fields["infeasibility"] = _view_diagnostics(result.infeasibility, detail)
    return ToolSolveResult.model_construct(**fields, detail=detail)


def _view_diagnostics(
    diagnostics: InfeasibilityDiagnostics, detail: ResultDetail
) -> ToolInfeasibilityDiagnostics:
    fields = _fields(diagnostics)
    fields["closest_candidate"] = ToolClosestCandidate.model_construct(
        **_assignment_fields(diagnostics.closest_candidate, detail)
    )
    if detail == "compact":
        fields["hard_violation_rates"] = [
            rate
            for rate in diagnostics.hard_violation_rates
            if rate.violated_candidates > 0
        ]
    return ToolInfeasibilityDiagnostics.model_construct(**fields)


def _assignment_fields(
    assignment: Solution | ClosestCandidate, detail: ResultDetail
) -> dict[str, Any]:
    """The fields of one assignment, its two long lists cut when compact."""
    fields = _fields(assignment)
    if detail == "compact":
        fields["variables"] = {
            name: value for name, value in assignment.variables.items() if value != 0
        }
        fields["constraint_evaluations"] = [
            evaluation
            for evaluation in assignment.constraint_evaluations
            if evaluation.constraint_type == "soft" or not evaluation.satisfied
        ]
    return fields


def _fields(model: BaseModel) -> dict[str, Any]:
    """A new dict of ``model``'s field values, one level deep.

    The core built and validated them, so the views are put together from
    these with ``model_construct`` instead of validating everything again.
    """
    return dict(model)
