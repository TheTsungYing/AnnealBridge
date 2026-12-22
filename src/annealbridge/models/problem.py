"""Optimization problem schema — the public JSON API (versions 1.0 to 1.3).

``"1.0"`` problems only have binary variables; ``"1.1"`` (3b spec §7) is a
superset that also allows bounded integer variables; ``"1.2"`` (schema 1.2
spec 2026-09-25) is a superset of ``"1.1"`` that adds
``cardinality_constraints``; ``"1.3"`` (the same spec, §14) is a superset of
``"1.2"`` that adds index sets, parameters, variable families and templates
(``models/templates.py``). A problem using a feature its version does not
have is rejected by the problem validator, never silently upgraded.
"""

from typing import Literal

from pydantic import Field, SerializerFunctionWrapHandler, model_serializer

from annealbridge.exceptions import TemplatesNotExpandedError
from annealbridge.models.cardinality import CardinalityConstraint
from annealbridge.models.constraint import Constraint
from annealbridge.models.objective import Objective
from annealbridge.models.quantities import Count, Quantity
from annealbridge.models.strict import InputModel
from annealbridge.models.templates import (
    CardinalityConstraintTemplate,
    ConstraintTemplate,
    IndexSet,
    Parameter,
    VariableFamily,
)
from annealbridge.models.variable import Variable

# Optional lists added after schema 1.1, left out of every dump while empty
# so an older problem dumps exactly as it did before they existed (schema
# 1.2 spec §4.3, §14.13).
_OMITTED_WHEN_EMPTY = (
    "cardinality_constraints",
    "index_sets",
    "parameters",
    "variable_families",
    "constraint_templates",
    "cardinality_constraint_templates",
)


# The schema layer rejects what is not a number at all (NaN / ±inf, which
# would also defeat every `value > limit` policy comparison); the semantic
# "> 0" rule is the problem validator's job so it surfaces as invalid_problem
# with a recommended_action instead of a bare type error. The numeric fields
# below are Quantity / Count (models/quantities.py) so a boolean or a string
# is refused rather than coerced (2026-09-09 review F-11).
def _finite(description: str):
    """An optional finite number field carrying ``description``."""
    return Field(default=None, allow_inf_nan=False, description=description)


class DWaveQPUOptions(InputModel):
    """Options specific to the D-Wave QPU backend (Phase 2 spec §12)."""

    annealing_time_us: Quantity | None = _finite(
        "Annealing time per read, in microseconds. Must be positive; null "
        "leaves the QPU's own default in place."
    )
    # None → Ocean 預設 (uniform_torque_compensation)
    chain_strength: Quantity | None = _finite(
        "Strength of the couplings inside an embedding chain. Must be "
        "positive; null uses Ocean's default (uniform_torque_compensation)."
    )
    auto_scale: bool = Field(
        default=True,
        description=(
            "Whether the sampler may rescale the model's biases into the "
            "QPU's own range."
        ),
    )


class LeapHybridBQMOptions(InputModel):
    """Options specific to the Leap hybrid BQM backend (Phase 2 spec §12)."""

    # None → sampler 最小值
    time_limit_seconds: Quantity | None = _finite(
        "Time budget for the hybrid solver, in seconds. Must be positive; "
        "null uses the sampler's own minimum for the model, and a value below "
        "that minimum is raised to it and reported in the result metadata."
    )


class LeapHybridCQMOptions(InputModel):
    """Options specific to the Leap hybrid CQM backend (Phase 3a spec §18)."""

    # None → sampler 最小值
    time_limit_seconds: Quantity | None = _finite(
        "Time budget for the hybrid CQM solver, in seconds. Must be positive; "
        "a value below the sampler's minimum is raised to it and reported in "
        "the result metadata."
    )


class FujitsuDAOptions(InputModel):
    """Options specific to the Fujitsu Digital Annealer backend (Phase 3b spec §20.2).

    ``None`` means "do not send the field" so the vendor default applies
    (time_limit_sec 10, num_run 16, num_group 1, num_output_solution 5).
    The ranges are the vendor's documented ranges for QUBO API V4."""

    time_limit_seconds: Count | None = Field(
        default=None,
        ge=1,
        le=3600,
        description=(
            "Annealing time budget in seconds, within the vendor's documented "
            "range. Null sends nothing, so the vendor default applies."
        ),
    )
    num_run: Count | None = Field(
        default=None,
        ge=1,
        le=1024,
        description=(
            "Number of parallel annealing runs, within the vendor's "
            "documented range. Null sends nothing, so the vendor default "
            "applies."
        ),
    )
    num_group: Count | None = Field(
        default=None,
        ge=1,
        le=16,
        description=(
            "Number of groups per run, within the vendor's documented range. "
            "Null sends nothing, so the vendor default applies."
        ),
    )
    num_output_solution: Count | None = Field(
        default=None,
        ge=1,
        le=1024,
        description=(
            "Number of solutions returned per group, within the vendor's "
            "documented range. Null sends nothing, so the vendor default "
            "applies."
        ),
    )


class SimulatedBifurcationOptions(InputModel):
    """Options specific to the simulated_bifurcation backend.

    The two variants of Goto et al. (2021) are problem-dependent in which
    one wins, so the choice is the caller's; the numerical constants of the
    dynamics are not exposed."""

    mode: Literal["discrete", "ballistic"] = Field(
        default="discrete",
        description=(
            "Which simulated bifurcation variant to run: 'discrete' (dSB, "
            "the force uses the signs of the positions; the default, and the "
            "stronger one on dense problems) or 'ballistic' (bSB, the force "
            "uses the continuous positions; better on some small "
            "penalty-dominated problems where dSB stalls)."
        ),
    )


class SolverPreferences(InputModel):
    """Caller preferences for solver backend and search parameters.

    Each backend-specific option block is a field named exactly like the
    backend it belongs to (3a §9.3 naming contract): a backend declares its
    limited parameters as dotted paths such as
    ``"leap_hybrid_cqm.time_limit_seconds"`` and the service reads them by
    that path, so the block name and the backend name must agree.
    """

    backend: Literal[
        "simulated_annealing",
        "exact",
        "tabu",
        "simulated_bifurcation",
        "dwave_qpu",
        "leap_hybrid_bqm",
        "leap_hybrid_cqm",
        "fujitsu_da",
    ] = Field(
        default="simulated_annealing",
        description=(
            "Solver backend to run the problem on: one of the names the "
            "capabilities tool lists, which also says whether it is "
            "available and enabled on this server. Never substituted."
        ),
    )
    num_reads: Count = Field(
        default=100,
        description=(
            "Number of samples to request. Must be positive; ignored (with a "
            "PARAMETER_IGNORED warning when non-default) by backends that do "
            "not sample repeatedly."
        ),
    )
    num_sweeps: Count = Field(
        default=1000,
        description=(
            "Annealing sweeps per read. Must be positive; ignored (with a "
            "PARAMETER_IGNORED warning when non-default) by backends that "
            "take no sweeps."
        ),
    )
    seed: Count | None = Field(
        default=None,
        description=(
            "Random seed for backends that support seeding, giving "
            "reproducible sampling; ignored (with a SEED_IGNORED warning) on "
            "the others. A backend that declares a seed range (seed_min / "
            "seed_max in get_optimization_capabilities) refuses a seed "
            "outside it with INVALID_SOLVER_PREFERENCE."
        ),
    )
    top_k: Count = Field(
        default=5,
        description=(
            "Maximum number of ranked solutions to return. Must be positive; "
            "a backend that returns a single sample yields at most one."
        ),
    )
    max_retries: Count = Field(
        default=3,
        description=(
            "Additional attempts, each with a doubled hard-constraint "
            "penalty, when no feasible solution was found. Zero or more; "
            "ignored on exhaustive backends and on the CQM path."
        ),
    )
    # Batch 4 (G), postprocess spec 2026-09-23: repair and
    # feasibility-preserving local search over the original variables. "auto"
    # is the default since 2026-12-22, when measurements on mid-size problems
    # showed the untouched samples far from the optimum. A
    # plain string rather than an options block, so the validator's
    # option-block rule (block name == backend name) never applies to it.
    postprocess: Literal["auto", "none", "repair_local_search"] = Field(
        default="auto",
        description=(
            "Post-processing of each attempt's samples: \"auto\" (the default) "
            "runs repair_local_search on a non-exhaustive backend when the "
            "problem has a hard constraint, and \"none\" never runs it. "
            "Under auto a problem too large for the server's ceilings is "
            "solved without it, with a POSTPROCESS_SKIPPED warning. "
            '"repair_local_search" takes the best postprocess_candidates '
            "distinct samples, greedily repairs the infeasible ones and moves "
            "the feasible ones to a local optimum by single-variable steps and "
            "pair moves inside shared hard constraints (e.g. a swap within a "
            "one-hot group). Every produced assignment is re-validated against "
            "the original problem and marked by Solution.source; it costs "
            "local CPU time only. Asked for by name, it is refused with "
            "POSTPROCESS_LIMIT when it does not fit, and ignored, with "
            "PARAMETER_IGNORED, on an exhaustive backend."
        ),
    )
    postprocess_candidates: Count = Field(
        default=10,
        description=(
            "How many distinct samples per attempt post-processing starts "
            "from, best first. Must be positive and at most the server's "
            "max_postprocess_candidates; ignored (with PARAMETER_IGNORED "
            "when non-default) when post-processing does not run: postprocess "
            'is "none", or "auto" on an exhaustive backend or a problem '
            "without a hard constraint."
        ),
    )
    # Finite only (2026-09-09 review F-08): ``nan`` would silently disable
    # every hard penalty and ``inf`` would break the compiled model.
    penalty_multiplier: Quantity = Field(
        default=2.0,
        allow_inf_nan=False,
        description=(
            "Multiplier applied to the server's penalty scale for the first "
            "attempt's hard-constraint penalty. Must be finite and positive; "
            "leave at the default, as hard penalties are sized by the server."
        ),
    )
    # Batch 6 (J), time-limit spec 2026-09-24. A ceiling, not a budget: the
    # remote option blocks' ``time_limit_seconds`` is a run time handed to
    # the vendor, which uses all of it; this stops early. Named apart on
    # purpose so the two are never mistaken for each other.
    wall_clock_limit_seconds: Quantity | None = Field(
        default=None,
        allow_inf_nan=False,
        description=(
            "Upper bound on this solve's wall-clock time in seconds, measured "
            "from the moment the server starts it; null (the default) means "
            "no limit. When it runs out the solve stops at its next "
            "checkpoint, re-validates and ranks what it completed, and "
            "reports wall_clock_limit_reached with a WALL_CLOCK_LIMIT_REACHED "
            "warning: such a result is partial and, even with a seed, may "
            "differ between runs and machines. Stages that cannot be "
            "interrupted (validation, compilation, re-validation) still run "
            "to the end, so the solve can overrun it slightly. Must be finite "
            "and positive; refused with WALL_CLOCK_LIMIT_UNSUPPORTED on a "
            "backend whose capabilities do not declare supports_interrupt. "
            "Not the time_limit_seconds of a remote backend's option block, "
            "which is a run time the vendor spends in full."
        ),
    )
    simulated_bifurcation: SimulatedBifurcationOptions | None = Field(
        default=None,
        description=(
            "Options for the simulated_bifurcation backend. Filling in a "
            "block that does not match the selected backend raises "
            "PARAMETER_IGNORED."
        ),
    )
    dwave_qpu: DWaveQPUOptions | None = Field(
        default=None,
        description=(
            "Options for the dwave_qpu backend. Filling in a block that does "
            "not match the selected backend raises PARAMETER_IGNORED."
        ),
    )
    leap_hybrid_bqm: LeapHybridBQMOptions | None = Field(
        default=None,
        description=(
            "Options for the leap_hybrid_bqm backend. Filling in a block that "
            "does not match the selected backend raises PARAMETER_IGNORED."
        ),
    )
    leap_hybrid_cqm: LeapHybridCQMOptions | None = Field(
        default=None,
        description=(
            "Options for the leap_hybrid_cqm backend. Filling in a block that "
            "does not match the selected backend raises PARAMETER_IGNORED."
        ),
    )
    fujitsu_da: FujitsuDAOptions | None = Field(
        default=None,
        description=(
            "Options for the fujitsu_da backend. Filling in a block that does "
            "not match the selected backend raises PARAMETER_IGNORED."
        ),
    )


class OptimizationProblem(InputModel):
    """A structured combinatorial optimization problem."""

    # Oldest first: capabilities reports the last value as schema_version.
    version: Literal["1.0", "1.1", "1.2", "1.3"] = Field(
        default="1.0",
        description=(
            'Problem schema version. Each version is a superset of the one '
            'before: "1.1" or later is required as soon as any variable is an '
            'integer, "1.2" or later as soon as cardinality_constraints is '
            'used, and "1.3" as soon as index sets, parameters, variable '
            "families or templates are."
        ),
    )
    name: str = Field(
        description="Problem name; echoed in reports, logs and results."
    )
    description: str | None = Field(
        default=None,
        description=(
            "Free text describing the problem. For humans only; never sent to "
            "a remote vendor."
        ),
    )
    variables: list[Variable] = Field(
        description=(
            "The decision variables. At least one is required, and every name "
            "referenced by a term must be declared here."
        )
    )
    objective: Objective = Field(
        description="What to minimize or maximize over the declared variables."
    )
    constraints: list[Constraint] = Field(
        description=(
            "Hard and soft linear constraints over the declared variables. "
            "Required, but may be empty ([]); to limit how many of a set of "
            "binary variables are chosen, use cardinality_constraints."
        )
    )
    # Schema 1.2 spec §4.3. Optional and empty by default, so a 1.0 / 1.1
    # document parses, and reports its format errors, exactly as before.
    cardinality_constraints: list[CardinalityConstraint] = Field(
        default_factory=list,
        description=(
            "Version 1.2 or later: constraints on how many of a list of "
            "binary variables are chosen (exactly, at most or at least k). "
            "Ids share one namespace with constraints. Optional; may be "
            "empty."
        ),
    )
    # Schema 1.3 spec §14. Optional and empty by default; a problem that
    # still holds any of them is expanded before anything else reads it.
    index_sets: list[IndexSet] = Field(
        default_factory=list,
        description=(
            "Version 1.3 or later: ordered sets of elements that the "
            "templates' indices range over. Optional; may be empty."
        ),
    )
    parameters: list[Parameter] = Field(
        default_factory=list,
        description=(
            "Version 1.3 or later: tables of numbers keyed by index set "
            "elements, referenced as name[i,j]. Optional; may be empty."
        ),
    )
    variable_families: list[VariableFamily] = Field(
        default_factory=list,
        description=(
            "Version 1.3 or later: one variable per combination of index set "
            "elements. Optional; may be empty."
        ),
    )
    constraint_templates: list[ConstraintTemplate] = Field(
        default_factory=list,
        description=(
            "Version 1.3 or later: linear constraints repeated over index "
            "sets. Optional; may be empty."
        ),
    )
    cardinality_constraint_templates: list[CardinalityConstraintTemplate] = Field(
        default_factory=list,
        description=(
            "Version 1.3 or later: cardinality constraints repeated over "
            "index sets. Optional; may be empty."
        ),
    )
    solver: SolverPreferences = Field(
        default_factory=SolverPreferences,
        description=(
            "Backend choice and search parameters. Optional: every field has "
            "a default."
        ),
    )

    @model_serializer(mode="wrap")
    def _omit_empty_optional_lists(self, handler: SerializerFunctionWrapHandler):
        """Leave each empty list added after schema 1.1 out of every dump.

        A ``1.0`` / ``1.1`` problem then dumps exactly as it did before the
        fields existed, and that dump is still accepted by a server that
        does not know them (spec §4.3); the objective's own template lists
        are left out the same way. Parsing the dump back restores the empty
        defaults, so the round trip is unchanged.
        """
        data = handler(self)
        if isinstance(data, dict):
            for name in _OMITTED_WHEN_EMPTY:
                if not getattr(self, name):
                    data.pop(name, None)
        return data

    def template_fields(self) -> list[str]:
        """The non-empty template fields, in the order they are reported.

        Index sets, parameters and families first, then the objective's two
        template lists (as ``objective.<name>``), then the two constraint
        template lists (schema 1.3 spec §14.1).
        """
        names = [
            name
            for name in ("index_sets", "parameters", "variable_families")
            if getattr(self, name)
        ]
        names += self.objective.template_fields()
        names += [
            name
            for name in ("constraint_templates", "cardinality_constraint_templates")
            if getattr(self, name)
        ]
        return names

    def has_templates(self) -> bool:
        """Whether any template field is non-empty, i.e. not yet expanded."""
        return bool(
            self.index_sets
            or self.parameters
            or self.variable_families
            or self.constraint_templates
            or self.cardinality_constraint_templates
            or self.objective.has_templates()
        )

    def require_expanded(self, operation: str) -> None:
        """Raise :class:`TemplatesNotExpandedError` if templates remain.

        Every public function that reads the problem's variables, objective
        or constraints calls this first (spec §14.12): ignoring a template
        would silently drop variables, terms or constraints, and a dropped
        constraint lets an infeasible assignment pass re-validation. The
        check only looks at whether seven lists are empty.
        """
        if self.has_templates():
            raise TemplatesNotExpandedError(
                f"{operation} needs an expanded problem, but "
                f"{', '.join(self.template_fields())} still hold templates; "
                "expand it with annealbridge.validation.expand_problem first"
            )

    def all_constraints(self) -> list[Constraint]:
        """Every constraint in the one order the whole pipeline uses.

        The linear ``constraints`` in declaration order, then each
        ``cardinality_constraints`` entry lowered to a linear constraint
        with every coefficient 1 (:class:`LoweredCardinalityConstraint`), in
        declaration order (spec §5.2-§5.3). Estimates, both compilers,
        re-validation, post-processing and routing read constraints only
        through here, so none of them can miss a cardinality constraint;
        ``tests/architecture`` holds the rest of ``src`` to that. Each
        lowered object is reused only while its declaration is unchanged
        (``CardinalityConstraint.lowered``). For a problem without
        cardinality constraints this is the ``constraints`` list's own
        objects, in order. Refuses a problem whose templates are not yet
        expanded (:meth:`require_expanded`).
        """
        self.require_expanded("all_constraints()")
        return [
            *self.constraints,
            *(constraint.lowered() for constraint in self.cardinality_constraints),
        ]


def require_problem(problem: object, caller: str) -> None:
    """Raise ``TypeError`` unless ``problem`` is an :class:`OptimizationProblem`.

    Passing anything else (typically the raw ``dict`` a document was parsed
    into) is a programming error in the caller, not a domain failure, so it
    is raised rather than reported as a validation error. Every public entry
    point that accepts a problem calls this before doing anything else, so
    a wrong type fails at once with a message naming ``caller``, the type
    received and the fix, instead of an ``AttributeError`` from deep inside.
    Subclasses and instances built with ``model_construct`` pass.
    """
    if not isinstance(problem, OptimizationProblem):
        raise TypeError(
            f"{caller} expects an OptimizationProblem, got "
            f"{type(problem).__name__}; build one with "
            "OptimizationProblem.model_validate(data)"
        )
