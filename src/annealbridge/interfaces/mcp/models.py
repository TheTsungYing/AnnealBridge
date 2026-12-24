"""The models the MCP tools return that the core does not have (spec §22).

The capability models and their assembly live in
``annealbridge.interfaces.capabilities`` so the CLI ``capabilities`` command
shares the same source without the ``[mcp]`` extra; this module re-exports
them for the MCP tools.

The result of ``solve_optimization`` is the core's ``SolveResult`` plus one
field, ``detail``, saying which view of the solutions it holds (see
``result_view``). The subclasses below it add nothing: each overrides the
descriptions that are only true of the full view, because the published
output schema tells an agent what a field means. They keep the core models'
titles, so the published schema still names the same shapes.
"""

from typing import Literal

from pydantic import ConfigDict, Field

from annealbridge.interfaces.capabilities import (  # noqa: F401  (re-exports)
    BackendCapability,
    OptimizationCapabilities,
    build_capabilities,
)
from annealbridge.models import SolveResult
from annealbridge.models.solution import (
    ClosestCandidate,
    ConstraintEvaluation,
    HardViolationRate,
    InfeasibilityDiagnostics,
    Solution,
)

__all__ = [
    "BackendCapability",
    "OptimizationCapabilities",
    "ResultDetail",
    "ToolClosestCandidate",
    "ToolInfeasibilityDiagnostics",
    "ToolSolution",
    "ToolSolveResult",
    "build_capabilities",
]

# How much of each assignment a solve result lists; see ``result_view``.
ResultDetail = Literal["compact", "full"]


class ToolSolution(Solution):
    """A ranked feasible business solution."""

    model_config = ConfigDict(title="Solution")

    variables: dict[str, int] = Field(
        description=(
            "The business variables; in the compact view only those whose "
            "value is not 0. Slack and integer-encoding bits are stripped, "
            "and integer variables are decoded to plain int values inside "
            "their declared bounds."
        )
    )
    constraint_evaluations: list[ConstraintEvaluation] = Field(
        description=(
            "One entry per constraint in problem order; in the compact view "
            "the soft ones only, since every hard constraint holds in a "
            "returned solution. Linear constraints come first, then "
            "cardinality_constraints."
        )
    )


class ToolClosestCandidate(ClosestCandidate):
    """The deduplicated candidate that came nearest to feasibility."""

    model_config = ConfigDict(title="ClosestCandidate")

    variables: dict[str, int] = Field(
        description=(
            "The business variables; in the compact view only those whose "
            "value is not 0. A diagnostic aid, not an answer — the "
            "assignment breaks at least one hard constraint."
        )
    )
    constraint_evaluations: list[ConstraintEvaluation] = Field(
        description=(
            "One entry per constraint in problem order; in the compact view "
            "the soft ones and the hard ones this candidate breaks. The hard "
            "entries with satisfied false are the binding requirements."
        )
    )


class ToolInfeasibilityDiagnostics(InfeasibilityDiagnostics):
    """Why the last attempt found nothing feasible (hard constraints only)."""

    model_config = ConfigDict(title="InfeasibilityDiagnostics")

    closest_candidate: ToolClosestCandidate = Field(
        description=InfeasibilityDiagnostics.model_fields[
            "closest_candidate"
        ].description
    )
    hard_violation_rates: list[HardViolationRate] = Field(
        description=(
            "One entry per hard constraint in problem order; in the compact "
            "view only those at least one candidate broke. Linear constraints "
            "come first, then cardinality_constraints. Soft constraints never "
            "appear: they cannot make a candidate infeasible."
        )
    )


class ToolSolveResult(SolveResult):
    """The final outcome of solving an optimization problem."""

    model_config = ConfigDict(title="SolveResult")

    solutions: list[ToolSolution] = Field(
        description=SolveResult.model_fields["solutions"].description
    )
    infeasibility: ToolInfeasibilityDiagnostics | None = Field(
        default=None,
        description=SolveResult.model_fields["infeasibility"].description,
    )
    # The first sentence is all that tools/list publishes, so it says
    # everything needed to read a compact result correctly.
    detail: ResultDetail = Field(
        description=(
            'The view this result holds: "compact" leaves out the hard '
            "constraints that are satisfied (from the violation rates, those "
            "no candidate broke) and the variables whose value is 0, so a "
            'variable not listed is 0, and "full" leaves out nothing. '
            "It applies to every solution and to the closest candidate of an "
            "infeasible result, and is the detail argument of the call."
        )
    )
