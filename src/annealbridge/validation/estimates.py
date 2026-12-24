"""Shared pure arithmetic for validation, penalty and compilation.

Single source of truth (Phase 2 spec §20) for the formulas that both the
problem validator (estimates, warnings) and the compiler / penalty strategy
rely on. Everything here is deterministic arithmetic over the raw problem
models: no BQM is ever built, nothing is logged, and no solver is known.

``compiler/slack.py`` and ``penalty/strategy.py`` import these functions so
the validator's estimates can never drift from what compilation actually
produces.

Bounds (3b spec §8)
-------------------
Every formula takes an optional ``bounds`` mapping ``{name: (lower, upper)}``
from :func:`variable_bounds`. ``None`` (the default) means "every variable is
binary", which is exactly the Phase 1/2/3a behaviour, so every existing
single-argument caller is unchanged — and for an all-binary problem each
function returns the *same float, bit for bit* whether ``bounds`` is passed
or not (``tests/unit/test_golden_phase3a.py`` and
``test_estimates_bounds.py`` prove it). Names absent from a given mapping are
binary too: that covers the slack bits the compiler generates and the
internal ``__slack_total`` pseudo-variable below.
"""

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction

from annealbridge.models import (
    Constraint,
    LinearTerm,
    LoweredCardinalityConstraint,
    ModelType,
    Objective,
    OptimizationProblem,
)
from annealbridge.validation.tolerance import satisfies

Bounds = Mapping[str, tuple[int, int]]

_BINARY_BOUNDS: tuple[int, int] = (0, 1)


def variable_bounds(problem: OptimizationProblem) -> dict[str, tuple[int, int]]:
    """Return ``{name: (lower, upper)}`` for every declared variable.

    Binary variables map to ``(0, 1)``. Only meaningful after the validator's
    error pass (``Variable.bounds()`` raises for incomplete integer bounds).
    """
    problem.require_expanded("variable_bounds")
    return {variable.name: variable.bounds() for variable in problem.variables}


def integer_encoding_bits(lower: int, upper: int) -> int:
    """Number of bits the BQM path needs for an integer in ``lower..upper``.

    ``(upper - lower).bit_length()``: the same count
    :func:`compute_slack_coefficients` uses for a slack in ``0..S`` — integer
    variables and slacks share one binary expansion (3b §14). A binary
    variable (``0..1``) is one bit, so this also counts business binaries.
    """
    if upper < lower:
        raise ValueError(f"upper bound {upper} is below lower bound {lower}")
    return (upper - lower).bit_length()


def _bounds_of(bounds: Bounds | None, name: str) -> tuple[int, int]:
    if bounds is None:
        return _BINARY_BOUNDS
    return bounds.get(name, _BINARY_BOUNDS)


def _linear_width(bounds: Bounds | None, name: str) -> int:
    """``upper - lower``: how far ``x`` (and so ``c * x`` per unit ``|c|``) can move."""
    lower, upper = _bounds_of(bounds, name)
    return upper - lower


def _square_width(lower: int, upper: int) -> int:
    """``max(x*x) - min(x*x)`` over the integers ``lower..upper``.

    The maximum is ``M**2`` with ``M = max(|lower|, |upper|)``. The minimum
    is ``0`` when the range contains zero (an attainable integer), otherwise
    the square of the endpoint closest to zero. The four corner products
    ``lower*lower, lower*upper, upper*upper`` would over-estimate a range
    straddling zero (``-4..4`` gives 32 instead of the true 16), so squares
    are handled exactly rather than as a product of two variables.
    """
    largest = max(abs(lower), abs(upper))
    smallest = 0 if lower <= 0 <= upper else min(abs(lower), abs(upper))
    return largest * largest - smallest * smallest


def _product_width(bounds: Bounds | None, name1: str, name2: str) -> int:
    """``max(x*y) - min(x*y)`` over ``x in lower_1..upper_1, y in lower_2..upper_2``.

    ``x * y`` is bilinear: for a fixed ``y`` it is linear in ``x`` and takes
    its extremes at the endpoints of ``x``, and symmetrically in ``y``, so
    both extremes sit at one of the four corners of the box (all integers,
    so attainable). For two binary variables the corners are ``{0, 0, 0,
    1}`` and the width is ``1``. ``x * x`` is a square, not a product of
    two independent variables: see :func:`_square_width`.
    """
    lower_1, upper_1 = _bounds_of(bounds, name1)
    if name1 == name2:
        return _square_width(lower_1, upper_1)
    lower_2, upper_2 = _bounds_of(bounds, name2)
    corners = (lower_1 * lower_2, lower_1 * upper_2, upper_1 * lower_2, upper_1 * upper_2)
    return max(corners) - min(corners)


def _term_range(value: float, lower: int, upper: int) -> tuple[float, float]:
    """``(min, max)`` of ``value * x`` over ``x in lower..upper``."""
    if lower == 0 and upper == 1:
        # The literal Phase 1 expression, kept so all-binary results stay
        # bit-identical (including the sign of a zero coefficient).
        return min(value, 0.0), max(value, 0.0)
    at_lower, at_upper = value * lower, value * upper
    if at_lower <= at_upper:
        return at_lower, at_upper
    return at_upper, at_lower


def accumulate_terms(terms: Iterable[LinearTerm]) -> dict[str, float]:
    """Sum coefficients per variable; duplicate variables accumulate (spec §15)."""
    coefficients: dict[str, float] = {}
    for term in terms:
        coefficients[term.variable] = coefficients.get(term.variable, 0.0) + term.coefficient
    return coefficients


def nonzero_coefficients(terms: Iterable[LinearTerm]) -> dict[str, float]:
    """``accumulate_terms`` with the variables whose sum is exactly ``0.0`` dropped.

    The one definition of "the effective coefficients of a constraint"
    (2026-09-09 review F-13b): both compilers and both estimate paths
    (``max_soft_energy``, ``analyze_inequality``) go through it, so a
    constraint whose terms cancel is a constant constraint everywhere.
    Order is first appearance, as in ``accumulate_terms``.
    """
    return {
        variable: value
        for variable, value in accumulate_terms(terms).items()
        if value != 0.0
    }


def lhs_bounds(
    coefficients: dict[str, float], bounds: Bounds | None = None
) -> tuple[float, float]:
    """Return ``(lhs_min, lhs_max)`` of ``sum(a_i * x_i)`` over the variables' ranges.

    ``lhs_min = sum(min(a_i * lo_i, a_i * hi_i))`` and symmetrically for the
    maximum; with binary bounds (the default) this is ``sum(min(a_i, 0))`` /
    ``sum(max(a_i, 0))`` exactly as before.

    Must be called on *accumulated* coefficients (one entry per variable):
    per-term bounds over-estimate the range when a variable repeats with
    mixed signs, which is exactly how validator and compiler used to
    disagree on trivial infeasibility.
    """
    ranges = {
        variable: _term_range(value, *_bounds_of(bounds, variable))
        for variable, value in coefficients.items()
    }
    lhs_min = sum(low for low, _ in ranges.values())
    lhs_max = sum(high for _, high in ranges.values())
    return lhs_min, lhs_max


def compute_slack_coefficients(slack_range: int) -> list[int]:
    """Return binary-expansion coefficients for a slack in ``0..slack_range``.

    Uses ``m = slack_range.bit_length()`` bits (== ceil(log2(S+1)) without
    floating point): the first ``m - 1`` coefficients are ``1, 2, ..., 2^(m-2)``
    and the last is the remainder ``S - (2^(m-1) - 1)``, so every integer in
    ``0..S`` is representable and no bit combination exceeds ``S``.
    """
    if slack_range < 0:
        raise ValueError(f"slack range must be >= 0, got {slack_range}")
    if slack_range == 0:
        return []
    num_bits = slack_range.bit_length()
    coefficients = [1 << k for k in range(num_bits - 1)]
    coefficients.append(slack_range - ((1 << (num_bits - 1)) - 1))
    return coefficients


def compute_objective_scale(objective: Objective, bounds: Bounds | None = None) -> float:
    """Return ``max(1.0, sum over every term of |c| * width(term))``.

    An upper bound on the objective's *range* ``objective_max -
    objective_min`` over the declared bounds, which is what the penalty
    derivation of spec §18 needs (``lambda > penalty_scale >= range +
    soft_bound`` makes every hard-infeasible assignment cost more than the
    best feasible one). ``width(term)`` is the exact ``max - min`` of that
    single term over the box:

    - ``c * x``: ``|c| * (upper - lower)``.
    - ``c * x * y`` (``x != y``): ``|c| * (max P - min P)`` over the four
      corner products ``P`` (bilinear, see :func:`_product_width`).
    - ``c * x * x``: ``|c| * (M**2 - m**2)`` with ``M = max(|lower|,
      |upper|)`` and ``m = 0`` when the range contains zero, else the
      smaller endpoint magnitude (see :func:`_square_width`).

    Proof of the bound: for any two assignments ``a, b`` inside the box,
    ``f(a) - f(b) = sum_k (t_k(a) - t_k(b)) <= sum_k width(t_k)``; take
    ``a`` at the maximum and ``b`` at the minimum. Sub-additivity needs no
    independence, so the raw term lists are used verbatim (duplicates are
    not merged first) exactly as the spec formula reads.

    For a binary variable ``upper - lower == 1`` and the product corners are
    ``{0, 0, 0, 1}``, so every term contributes ``abs(c) * 1``: the
    all-binary result is the Phase 1 ``sum(|coefficients|)`` bit for bit
    (``tests/unit/test_golden_phase3a.py``).

    2026-09-09 review (F-06): the 3b formula ``sum(|c| * M)`` with ``M =
    max(|lower|, |upper|)`` bounded ``max|objective|`` instead. For an
    integer with ``lower < 0`` the range is up to twice that, so with
    ``penalty_multiplier`` 1.5 the compiled model's global minimum could be
    infeasible and with the default 2.0 an infeasible assignment could tie
    it. With a range that excludes zero the magnitude bound was larger than
    needed; the scale is now the range either way.
    """
    objective.require_expanded("compute_objective_scale")
    total = sum(
        abs(term.coefficient) * _linear_width(bounds, term.variable)
        for term in objective.linear_terms
    )
    total += sum(
        abs(term.coefficient) * _product_width(bounds, term.variable1, term.variable2)
        for term in objective.quadratic_terms
    )
    return max(1.0, total)


def _max_abs_affine(
    coefficients: dict[str, float], constant: float, bounds: Bounds | None = None
) -> float:
    """Return ``max |sum(c_i * y_i) + constant|`` over the variables' ranges.

    An affine function of independent box-bounded variables attains its
    extremes at the vertices where every variable sits at the bound that
    minimises / maximises its own term, so the maximum absolute value is
    exactly ``max(|lhs_min + constant|, |lhs_max + constant|)``.
    """
    lhs_min, lhs_max = lhs_bounds(coefficients, bounds)
    return max(abs(lhs_min + constant), abs(lhs_max + constant))


def compute_soft_energy_bound(
    constraint: Constraint,
    bounds: Bounds | None = None,
    *,
    analysis: "InequalityAnalysis | None" = None,
) -> float:
    """Upper bound on the energy one soft constraint can add to the BQM.

    Mirrors the compiler's squared form (spec §10.2): ``weight * (sum(a_i x_i)
    [+ slack] - rhs)^2``. The maximum of the squared affine term over every
    assignment (declared variables *and* the slack bits the compiler will
    generate) is ``weight * D^2`` with ``D`` from :func:`_max_abs_affine`;
    for a single constraint this is the exact maximum, not just a bound.

    Case analysis follows ``encode_slack`` so the two can never drift:

    - ``==``: no slack, ``D = max(|lhs_min - rhs|, |lhs_max - rhs|)``.
    - redundant inequality: the compiler emits nothing -> ``0``.
    - inequality with slack range ``S >= 0``: the slack bits add exactly
      ``S`` to the normalized lhs maximum.
    - trivially infeasible *soft* inequality: the compiler clamps to zero
      slack bits, so the bound uses no slack either.

    Returns ``0.0`` for a hard constraint: hard penalties are chosen by the
    penalty strategy, never bounded by a weight (spec §10.4).

    ``analysis`` is the caller's already-computed
    ``analyze_inequality(constraint, bounds)`` for *this* inequality under
    *these* bounds, as for :func:`count_slack_bits`.
    """
    if constraint.type != "soft" or constraint.weight is None:
        return 0.0
    weight = constraint.weight

    if constraint.operator == "==":
        coefficients = nonzero_coefficients(constraint.terms)
        deviation = _max_abs_affine(coefficients, -constraint.rhs, bounds)
        return weight * deviation * deviation

    if analysis is None:
        analysis = analyze_inequality(constraint, bounds)
    if analysis.redundant:
        return 0.0
    slack_range = analysis.slack_range
    assert slack_range is not None  # non-redundant analysis always sets it
    slack_total = float(sum(compute_slack_coefficients(max(slack_range, 0))))
    coefficients = dict(analysis.coefficients)
    if slack_total:
        # A binary pseudo-variable standing for "all slack bits set"; it is
        # never in ``bounds`` and therefore ranges over 0..1 as intended.
        coefficients["__slack_total"] = slack_total
    deviation = _max_abs_affine(coefficients, -analysis.rhs, bounds)
    return weight * deviation * deviation


def compute_penalty_scale(problem: OptimizationProblem) -> float:
    """Return ``objective_scale + sum(soft energy bounds)`` (spec §18).

    The hard penalty must dominate the *whole* non-penalty energy landscape,
    which is the objective plus every soft term the compiler emits. With
    ``lambda > penalty_scale`` any assignment violating a hard constraint by
    at least one unit costs more than the best feasible assignment can gain.

    ``objective_scale`` itself stays objective-only (it is what the agent
    compares soft weights against); this function only *adds* the soft
    contribution, it never feeds a weight into the penalty as a value. For a
    problem without soft constraints the result equals ``objective_scale``
    exactly, so Phase 1 behaviour is unchanged. Both parts use the problem's
    variable bounds (3b §8).
    """
    bounds = variable_bounds(problem)
    soft_bound = compute_soft_energy_total(problem, bounds)
    return compute_objective_scale(problem.objective, bounds) + soft_bound


def compute_soft_energy_total(
    problem: OptimizationProblem,
    bounds: Bounds | None = None,
    *,
    problem_analysis: "ProblemAnalysis | None" = None,
) -> float:
    """Sum of :func:`compute_soft_energy_bound` over every constraint.

    The soft part of :func:`compute_penalty_scale`, on its own so the problem
    validator can add it to the objective scale it already computed instead
    of walking the objective a second time (2026-11-18 review R-11). The
    summation order is the one ``compute_penalty_scale`` always used, so the
    penalty scale is the same float bit for bit.

    With ``problem_analysis`` (see :class:`ProblemAnalysis`) its bounds,
    constraints and analyses are used and ``bounds`` is not read.
    """
    if problem_analysis is None:
        return sum(
            compute_soft_energy_bound(constraint, bounds)
            for constraint in problem.all_constraints()
        )
    problem.require_expanded("compute_soft_energy_total")
    return sum(
        compute_soft_energy_bound(constraint, problem_analysis.bounds, analysis=analysis)
        for constraint, analysis in zip(
            problem_analysis.all_constraints, problem_analysis.inequalities, strict=True
        )
    )


def equality_violation_step_below_one(constraint: Constraint) -> bool:
    """Whether an ``==`` constraint can be violated by less than one unit.

    The hard-penalty derivation (:func:`compute_penalty_scale`, spec §18)
    assumes a violated hard constraint is off by at least ``1``. Inequalities
    get that from their integer coefficients (NON_INTEGER_INEQUALITY); an
    equality may carry fractions, and then ``lambda * violation**2`` can be
    far smaller than the objective gain it has to outweigh (2026-11-18 review
    R-01).

    Every variable takes integer values, so for any assignment ``lhs - rhs``
    is an integer multiple of ``g``, the greatest common divisor of the
    accumulated non-zero coefficients and the rhs taken as exact rationals
    (a float *is* a rational with a power-of-two denominator). ``g >= 1``
    therefore guarantees every non-zero violation is at least ``1``; this
    returns ``True`` exactly when ``g < 1``. That is a sufficient test, not
    a necessary one: ``1.5 x + 2.5 y == 4`` has ``g = 0.5`` although no 0/1
    assignment violates it by less than ``1.5`` (deciding that in general is
    a subset-sum problem).

    All-integer constraints (``g`` is then a positive integer) return before
    any rational arithmetic, so the common case costs one pass of
    ``float.is_integer``. A constraint without a non-zero coefficient has a
    constant lhs and returns ``False``. Non-finite values are the error
    pass's business and must not reach this function.
    """
    values = [*nonzero_coefficients(constraint.terms).values()]
    if not values:
        return False
    if constraint.rhs != 0.0:
        values.append(constraint.rhs)
    if all(value.is_integer() for value in values):
        return False
    ratios = [abs(value).as_integer_ratio() for value in values]
    # Denominators are powers of two, so the largest is their common multiple.
    denominator = max(den for _, den in ratios)
    numerator = 0
    for num, den in ratios:
        numerator = math.gcd(numerator, num * (denominator // den))
    return numerator < denominator


# The largest multiplier :func:`suggest_integer_scaling` proposes: enough for
# decimals of up to six places. A float that needs more is far more often
# arithmetic noise (``0.1 + 0.2``) or a rounded ratio (``1 / 3``) than a
# number somebody typed, and neither has a rewrite worth suggesting.
MAX_SUGGESTED_MULTIPLIER = 1_000_000

# Integers up to here are exact in float64, so a suggested value survives the
# JSON round trip unchanged.
_EXACT_INTEGER_LIMIT = 2**53


@dataclass(frozen=True)
class IntegerScaling:
    """A multiplier that turns one constraint's numbers into integers.

    ``coefficients`` holds one entry per term, in the order the terms were
    given (repeated variables are not summed), and ``rhs`` the scaled
    right-hand side; every value is ``multiplier`` times the original.
    """

    multiplier: int
    coefficients: tuple[int, ...]
    rhs: int


def suggest_integer_scaling(
    coefficients: Sequence[float], rhs: float
) -> IntegerScaling | None:
    """The smallest positive integer that makes every value an integer.

    For the NON_INTEGER_INEQUALITY message only: the validator never rewrites
    a constraint, it tells the caller what the rewrite would be.

    A JSON number such as ``0.6`` is not a binary fraction, so its float has
    no small exact multiplier (the exact value is a ratio over ``2**54``).
    Each value is therefore read as the shortest decimal that round-trips to
    the same float -- ``repr``, which is what a document parsed to that float
    most plausibly said -- and taken as that exact rational (``0.6`` is
    ``3/5``). The multiplier is the least common multiple of the
    denominators, so nothing smaller works for these decimals.

    ``None`` -- no suggestion -- when

    * a value is not finite;
    * the multiplier would exceed :data:`MAX_SUGGESTED_MULTIPLIER`: ``1/3``
      and ``0.30000000000000004`` end here, their intended value is unknown
      and is not guessed;
    * a scaled value is beyond ``2**53``, or dividing it by the multiplier
      does not give the original float back. The second cannot happen for a
      value read through ``repr`` (integer division is correctly rounded);
      it is checked so a wrong number can never be printed.

    Values that are all integers already give multiplier ``1``.
    """
    values = [*coefficients, rhs]
    if not all(math.isfinite(value) for value in values):
        return None
    ratios = [Fraction(repr(float(value))) for value in values]
    multiplier = 1
    for ratio in ratios:
        multiplier = math.lcm(multiplier, ratio.denominator)
        if multiplier > MAX_SUGGESTED_MULTIPLIER:
            return None
    scaled: list[int] = []
    for value, ratio in zip(values, ratios, strict=True):
        integer = ratio.numerator * (multiplier // ratio.denominator)
        if abs(integer) > _EXACT_INTEGER_LIMIT or integer / multiplier != value:
            return None
        scaled.append(integer)
    return IntegerScaling(
        multiplier=multiplier, coefficients=tuple(scaled[:-1]), rhs=scaled[-1]
    )


@dataclass(frozen=True)
class InequalityAnalysis:
    """Pure-arithmetic view of one inequality constraint.

    ``coefficients`` and ``rhs`` are normalized to the ``<=`` form (a ``>=``
    constraint has both sides multiplied by -1) with zero coefficients
    dropped. ``slack_range`` is ``int(round(rhs - lhs_min))`` — negative for
    a trivially infeasible constraint (a hard one is rejected by the
    validator before compilation; the compiler clamps a soft one) — and is
    ``None`` when ``redundant``.

    That ``int(round(...))`` is exact, not approximate, for every problem
    the validator accepts (2026-09-09 review F-24): inequality coefficients
    and rhs are integer-valued, and ``INEQUALITY_MAGNITUDE_TOO_LARGE``
    rejects a constraint whose ``sum(|c| * max|bound|) + |rhs|`` exceeds
    2^53, so every product and every partial sum in :func:`lhs_bounds` is
    an integer float64 represents exactly.

    The one exception is the tolerance band (review F-04, 2026-09-11). At
    magnitude ``1e12`` and above the §23.1 hybrid tolerance reaches one
    whole unit, so ``lhs_min = rhs + 1`` is a *satisfied* assignment as far
    as the problem validator and the solution validator are concerned even
    though ``rhs - lhs_min`` is ``-1``. A negative raw range that
    :func:`annealbridge.validation.tolerance.satisfies` still accepts is
    therefore reported as ``slack_range = 0``: the validator says
    ``lhs_min`` is feasible, so no slack is needed, and the BQM penalty
    degrades to ``lambda * (lhs - rhs)**2``, still minimal exactly at
    ``lhs = lhs_min``. A range outside the tolerance keeps its negative
    value, so the ``< 0`` branches of :func:`count_slack_bits` and
    ``compiler.slack.encode_slack`` behave exactly as before.
    """

    coefficients: dict[str, float]
    rhs: float
    lhs_min: float
    lhs_max: float
    redundant: bool
    slack_range: int | None


def analyze_inequality(
    constraint: Constraint, bounds: Bounds | None = None
) -> InequalityAnalysis:
    """Analyze a ``<=`` or ``>=`` constraint without building anything."""
    if constraint.operator not in ("<=", ">="):
        raise ValueError(
            f"analyze_inequality only handles inequalities, got "
            f"{constraint.operator!r} for constraint {constraint.id}"
        )

    coefficients = nonzero_coefficients(constraint.terms)
    rhs = constraint.rhs
    if constraint.operator == ">=":
        coefficients = {variable: -value for variable, value in coefficients.items()}
        rhs = -rhs

    lhs_min, lhs_max = lhs_bounds(coefficients, bounds)
    redundant = lhs_max <= rhs
    slack_range: int | None
    if redundant:
        slack_range = None
    else:
        raw = rhs - lhs_min
        # A raw range the §23.1 tolerance still accepts needs no slack
        # (review F-04): the validators call ``lhs_min`` feasible, so the
        # estimate and the encoding must agree instead of raising. The
        # normalized ``<=`` form is equivalent to the problem validator's
        # ``satisfies(">=", lhs_max, rhs)`` test for a ``>=`` constraint,
        # because the tolerance only depends on the magnitudes.
        if raw < 0 and satisfies("<=", lhs_min, rhs):
            slack_range = 0
        else:
            slack_range = int(round(raw))
    return InequalityAnalysis(
        coefficients=coefficients,
        rhs=rhs,
        lhs_min=lhs_min,
        lhs_max=lhs_max,
        redundant=redundant,
        slack_range=slack_range,
    )


@dataclass(frozen=True)
class ProblemAnalysis:
    """Every constraint of one problem with its inequality analysis.

    What :func:`count_slack_bits` takes for one constraint (``analysis=``),
    for a whole problem: the caller builds it once with
    :func:`analyze_problem` and hands it to each estimate, so a constraint
    is lowered and analysed once however many estimates read it (2026-11-18
    review R-06). ``all_constraints`` is one ``problem.all_constraints()``
    list and ``inequalities`` is aligned with it: the
    ``analyze_inequality(constraint, bounds)`` of an inequality, ``None``
    for an equality.

    Only a way to pass results along: every function that accepts it
    returns exactly what it returns without it. It describes the problem as
    it was when built, so it must not outlive the call that built it.
    """

    bounds: Bounds
    all_constraints: Sequence[Constraint]
    inequalities: Sequence[InequalityAnalysis | None]


def analyze_problem(
    problem: OptimizationProblem,
    *,
    bounds: Bounds | None = None,
    constraints: Sequence[Constraint] | None = None,
) -> ProblemAnalysis:
    """Analyse every inequality of ``problem`` once (see :class:`ProblemAnalysis`).

    ``bounds`` and ``constraints`` are the caller's already-computed
    ``variable_bounds(problem)`` and ``problem.all_constraints()``; either
    is computed here when left out. Like every estimate, only meaningful
    after the validator's error pass, and refused for a problem whose
    templates are not expanded.
    """
    problem.require_expanded("analyze_problem")
    bounds = variable_bounds(problem) if bounds is None else bounds
    constraints = problem.all_constraints() if constraints is None else constraints
    return ProblemAnalysis(
        bounds=bounds,
        all_constraints=constraints,
        inequalities=[
            analyze_inequality(constraint, bounds)
            if constraint.operator in ("<=", ">=")
            else None
            for constraint in constraints
        ],
    )


def _problem_view(
    problem: OptimizationProblem, problem_analysis: ProblemAnalysis | None
) -> tuple[Bounds, Sequence[Constraint], Sequence[InequalityAnalysis | None] | None]:
    """``(bounds, constraints, analyses)`` for an estimate.

    From ``problem_analysis`` when the caller has one; otherwise computed
    from the problem, with no analyses, so the estimate analyses each
    inequality itself exactly as it did before the parameter existed.
    Either way a problem whose templates are not expanded is refused: the
    analysis stands in for ``variable_bounds`` and ``all_constraints()``,
    so it keeps their guard (schema 1.3 spec §14.12).
    """
    if problem_analysis is None:
        return variable_bounds(problem), problem.all_constraints(), None
    problem.require_expanded("an estimate")
    return (
        problem_analysis.bounds,
        problem_analysis.all_constraints,
        problem_analysis.inequalities,
    )


def uses_pairwise_penalty(constraint: Constraint) -> bool:
    """Whether the BQM path encodes ``constraint`` as a pairwise penalty.

    True for a *declared* hard at-most-one only: a lowered cardinality
    constraint (schema 1.2, ``OptimizationProblem.cardinality_constraints``)
    with ``"<=" 1`` over two or more variables, which the validator has
    already made distinct and binary. Its penalty is
    ``λ·Σ_{i<j} x_i x_j``: zero while at most one is chosen, at least ``λ``
    otherwise, with no slack variable (schema 1.2 spec §7.1). Soft ones keep
    the slack encoding, whose cost equals the validator's
    ``weight × violation²`` (principle 6), and a linear constraint of the same
    shape keeps it too, so no ``1.0`` / ``1.1`` document compiles
    differently.

    A BQM encoding decision, kept here beside the slack arithmetic so the
    estimates (:func:`count_slack_bits`) and the compiler read the very same
    predicate; validation of solutions never looks at it (the architecture
    tests hold that).
    """
    return (
        isinstance(constraint, LoweredCardinalityConstraint)
        and constraint.type == "hard"
        and constraint.operator == "<="
        and constraint.rhs == 1.0
        and len(constraint.terms) >= 2
    )


def count_slack_bits(
    constraint: Constraint,
    bounds: Bounds | None = None,
    *,
    analysis: InequalityAnalysis | None = None,
) -> int:
    """Number of slack variables compilation will generate for ``constraint``.

    Equality constraints, redundant inequalities and a declared hard
    at-most-one (:func:`uses_pairwise_penalty`) need none. A trivially
    infeasible *soft* inequality counts as zero bits, matching the
    compiler's explicit clamp in ``encode_slack``. A trivially infeasible
    *hard* inequality is never silently clamped: ``validate_problem`` rejects
    it with TRIVIALLY_INFEASIBLE before any estimate is made, so reaching it
    here is a programming error and raises. The count goes through
    :func:`compute_slack_coefficients` — the same function ``encode_slack``
    uses — so the two can never drift.

    "Trivially infeasible" here means the same thing it means to the
    validator: :func:`analyze_inequality` already reports ``slack_range = 0``
    for a negative raw range that the §23.1 tolerance accepts (review F-04),
    so such a constraint counts zero bits rather than raising.

    ``analysis`` is the caller's already-computed
    ``analyze_inequality(constraint, bounds)``; when passed it must be the
    analysis of *this* constraint under *these* bounds (avoids analysing the
    same inequality twice, 2026-09-11 batch 4 performance fix).
    """
    if uses_pairwise_penalty(constraint):
        return 0
    if constraint.operator not in ("<=", ">="):
        return 0
    if analysis is None:
        analysis = analyze_inequality(constraint, bounds)
    if analysis.redundant:
        return 0
    slack_range = analysis.slack_range
    assert slack_range is not None  # non-redundant analysis always sets it
    if slack_range < 0:
        if constraint.type == "hard":
            raise ValueError(
                f"Hard constraint {constraint.id} is trivially infeasible; "
                "validate_problem must reject it before estimating"
            )
        return 0
    return len(compute_slack_coefficients(slack_range))


def constraint_bit_count(
    constraint: Constraint,
    bounds: Bounds | None = None,
    *,
    analysis: InequalityAnalysis | None = None,
) -> int:
    """Number of compiled bits one constraint's penalty couples together.

    Every distinct variable the constraint mentions contributes its encoding
    bits (one for a binary variable, :func:`integer_encoding_bits` for an
    integer one) plus the slack bits the constraint generates. On the BQM
    path a squared penalty forms a clique over exactly these bits, which is
    what the density warning and :func:`estimate_encoded_interactions` need.

    ``analysis`` is forwarded to :func:`count_slack_bits`: the caller's
    already-computed ``analyze_inequality(constraint, bounds)`` for *this*
    constraint under *these* bounds (2026-09-11 batch 4 performance fix).
    """
    names = {term.variable for term in constraint.terms}
    business_bits = sum(integer_encoding_bits(*_bounds_of(bounds, name)) for name in names)
    return business_bits + count_slack_bits(constraint, bounds, analysis=analysis)


def estimate_compiled_variables(
    problem: OptimizationProblem, *, problem_analysis: ProblemAnalysis | None = None
) -> int:
    """Estimate the BQM-path compiled variable count (3b §8).

    ``binary variables + sum(integer encoding bits) + sum(slack bits)`` —
    pure arithmetic (spec §20), no BQM is built. For a problem that passes
    ``validate_problem`` this equals ``BQMCompiler.compile(...).num_variables``
    exactly: the compiler adds one bit per binary variable, the encoding
    bits of every integer variable, and one variable per slack bit.

    ``problem_analysis`` is the caller's :func:`analyze_problem` of this
    problem, when it has one; the result is the same either way.
    """
    bounds, constraints, analyses = _problem_view(problem, problem_analysis)
    declared = sum(
        integer_encoding_bits(*bounds[name])
        for name in {variable.name for variable in problem.variables}
    )
    slack_bits = 0
    for index, constraint in enumerate(constraints):
        if constraint.operator in ("<=", ">="):
            analysis = (
                analyze_inequality(constraint, bounds) if analyses is None else analyses[index]
            )
            slack_bits += count_slack_bits(constraint, bounds, analysis=analysis)
        else:
            slack_bits += count_slack_bits(constraint, bounds)
    return declared + slack_bits


def estimate_cqm_variables(
    problem: OptimizationProblem, *, problem_analysis: ProblemAnalysis | None = None
) -> int:
    """Estimate the CQM-path compiled variable count (3b §9.4, §15.3).

    Every declared variable is native, so the count is ``len(variables)``
    plus one integer slack per *soft* inequality that the CQM compiler
    writes in objective form: it mentions at least one integer variable (in
    its accumulated, non-zero coefficients), is not redundant, and has a
    positive slack range. Hard constraints, equalities, binary-only soft
    constraints and clamped (``slack_range <= 0``) ones add nothing. For an
    all-binary problem this is the plain variable count, as in 3a.

    ``problem_analysis`` is the caller's :func:`analyze_problem` of this
    problem, when it has one; the result is the same either way.
    """
    bounds, constraints, analyses = _problem_view(problem, problem_analysis)
    integer_names = {
        variable.name for variable in problem.variables if variable.type == "integer"
    }
    slack_variables = 0
    for index, constraint in enumerate(constraints):
        if constraint.type != "soft" or constraint.operator not in ("<=", ">="):
            continue
        analysis = analyze_inequality(constraint, bounds) if analyses is None else analyses[index]
        assert analysis is not None  # an inequality always has an analysis
        if analysis.redundant or analysis.slack_range is None:
            continue
        if analysis.slack_range <= 0:
            continue
        if integer_names.isdisjoint(analysis.coefficients):
            continue
        slack_variables += 1
    return len(problem.variables) + slack_variables


def estimate_model_variables(
    problem: OptimizationProblem,
    model_type: ModelType,
    *,
    problem_analysis: ProblemAnalysis | None = None,
) -> int:
    """Compiled variable count of the path a backend's ``model_type`` takes.

    Dispatches to :func:`estimate_compiled_variables` (``"bqm"``) or
    :func:`estimate_cqm_variables` (``"cqm"``). For a problem that passes
    ``validate_problem`` each equals the respective compiler's
    ``compile(...).num_variables`` exactly (pinned by the compiler tests),
    which is what lets the service refuse an over-limit exhaustive solve
    *before* compiling (2026-09-09 review F-14) and the validator and
    routing report the same number. ``problem_analysis`` is handed on to
    whichever of the two is called.
    """
    if model_type == "bqm":
        return estimate_compiled_variables(problem, problem_analysis=problem_analysis)
    return estimate_cqm_variables(problem, problem_analysis=problem_analysis)


def estimate_encoded_interactions(
    problem: OptimizationProblem, *, problem_analysis: ProblemAnalysis | None = None
) -> int:
    """Upper bound on the quadratic interactions the BQM path produces (3b §8).

    Binary-encoding an integer variable turns every product it takes part
    in into a product of bit vectors: an objective term ``c * x * y``
    contributes ``bits(x) * bits(y)`` interactions (``x * x`` contributes
    ``bits(x) * (bits(x) - 1) / 2``), and each non-redundant constraint's
    squared penalty couples all of its :func:`constraint_bit_count` bits
    ``B`` pairwise, ``B * (B - 1) / 2``. Drives the INTEGER_QUADRATIC_BLOWUP
    warning; it deliberately ignores that different terms may share a pair.

    ``problem_analysis`` is the caller's :func:`analyze_problem` of this
    problem, when it has one; the result is the same either way.
    """
    bounds, constraints, analyses = _problem_view(problem, problem_analysis)
    bits = {name: integer_encoding_bits(lower, upper) for name, (lower, upper) in bounds.items()}

    total = 0
    for term in problem.objective.quadratic_terms:
        bits_1 = bits.get(term.variable1, 1)
        bits_2 = bits.get(term.variable2, 1)
        if term.variable1 == term.variable2:
            total += bits_1 * (bits_1 - 1) // 2
        else:
            total += bits_1 * bits_2
    for index, constraint in enumerate(constraints):
        analysis: InequalityAnalysis | None = None
        if constraint.operator in ("<=", ">="):
            analysis = (
                analyze_inequality(constraint, bounds) if analyses is None else analyses[index]
            )
            assert analysis is not None  # an inequality always has an analysis
            if analysis.redundant:
                continue
        clique = constraint_bit_count(constraint, bounds, analysis=analysis)
        total += clique * (clique - 1) // 2
    return total


# Problem shape for solver routing (2026-09-17, the third shape 2026-12-24).
# Three shapes, all pure arithmetic over the raw problem, that a backend's
# ``strong_on_large_dense`` / ``strong_on_exact_counts`` /
# ``weak_on_penalty_dominated`` declaration is matched against. All are
# shapes of the *bqm path*: that is where the measurements behind the
# declarations were taken, and where hard constraints become penalties. The
# large-dense thresholds come from the measurements recorded in ``CHANGELOG.md`` and
# ``docs/backends.md``: on a fully dense ±1 SK instance the local heuristics
# are close at 200 variables and clearly apart at 1000, and the small
# hard-constrained examples are where the dense-matrix heuristic is weakest.
LARGE_DENSE_VARIABLES_THRESHOLD = 500
DENSE_INTERACTION_RATIO_THRESHOLD = 0.5
# The largest compiled size of the exact-count shape, inclusive. It is the
# upper edge of what was measured (``docs/backends.md``): on rosters of up to
# 1920 compiled variables the tabu search gave clearly better answers than
# the annealer in seconds, at 2880 it took about five minutes, and nothing
# was measured in between.
EXACT_COUNT_VARIABLES_LIMIT = 2000


def _is_effective(constraint: Constraint, bounds: Bounds) -> bool:
    """Whether the bqm path emits anything for ``constraint``.

    A constraint with no non-zero coefficient, or an inequality that
    :func:`analyze_inequality` finds redundant under the bounds, compiles to
    nothing (the compiler skips it and :func:`estimate_encoded_interactions`
    counts no clique for it), so it shapes neither density nor penalties.
    """
    if not nonzero_coefficients(constraint.terms):
        return False
    if constraint.operator in ("<=", ">="):
        return not analyze_inequality(constraint, bounds).redundant
    return True


def effective_hard_constraints(
    problem: OptimizationProblem, bounds: Bounds | None = None
) -> list[Constraint]:
    """The hard constraints the bqm path turns into penalty terms."""
    bounds = variable_bounds(problem) if bounds is None else bounds
    return [
        constraint
        for constraint in problem.all_constraints()
        if constraint.type == "hard" and _is_effective(constraint, bounds)
    ]


def coupled_variable_pairs(
    problem: OptimizationProblem, bounds: Bounds | None = None
) -> set[frozenset[str]]:
    """Distinct unordered pairs of declared variables the bqm path couples.

    A pair is coupled by the objective when its quadratic coefficients sum
    to a non-zero value (duplicate terms are merged by the compiler, and
    coefficients that cancel leave no edge), and by every effective
    constraint, hard or soft, whose squared penalty couples all of its
    variables pairwise. Counted at the variable level, before integer
    encoding and without slack bits, and each pair once however many terms
    or constraints mention it: this is the edge set of the compiled model
    projected onto the declared variables, not the term count.
    """
    bounds = variable_bounds(problem) if bounds is None else bounds
    weights: dict[frozenset[str], float] = {}
    for term in problem.objective.quadratic_terms:
        if term.variable1 == term.variable2:
            continue  # an integer square couples bits of one variable only
        pair = frozenset((term.variable1, term.variable2))
        weights[pair] = weights.get(pair, 0.0) + term.coefficient
    pairs = {pair for pair, weight in weights.items() if weight != 0}
    for constraint in problem.all_constraints():
        if not _is_effective(constraint, bounds):
            continue
        names = sorted(nonzero_coefficients(constraint.terms))
        for index, first in enumerate(names):
            for second in names[index + 1 :]:
                pairs.add(frozenset((first, second)))
    return pairs


def estimate_interaction_density(problem: OptimizationProblem) -> float:
    """Coupled variable pairs per possible pair, in ``[0, 1]``.

    ``len(coupled_variable_pairs(problem)) / (m * (m - 1) / 2)`` with ``m``
    the number of declared variables. Fewer than two variables have no pair
    and give 0.0.
    """
    problem.require_expanded("estimate_interaction_density")
    count = len(problem.variables)
    pairs = count * (count - 1) // 2
    if pairs <= 0:
        return 0.0
    return len(coupled_variable_pairs(problem)) / pairs


def is_large_dense(
    problem: OptimizationProblem,
    estimated_variables: int,
    model_type: ModelType | None,
) -> bool:
    """The shape ``strong_on_large_dense`` is declared for.

    On the bqm path only: at least :data:`LARGE_DENSE_VARIABLES_THRESHOLD`
    estimated compiled variables (the caller's bqm estimate, slack and
    integer bits included), an interaction density of at least
    :data:`DENSE_INTERACTION_RATIO_THRESHOLD`, and no effective hard
    constraint. The strength was measured on unconstrained dense models,
    and an effective hard constraint makes the penalty-dominated shape
    below instead, whatever the size: the two shapes never overlap.
    """
    if model_type != "bqm":
        return False
    if estimated_variables < LARGE_DENSE_VARIABLES_THRESHOLD:
        return False
    if effective_hard_constraints(problem):
        return False
    return estimate_interaction_density(problem) >= DENSE_INTERACTION_RATIO_THRESHOLD


def is_exact_count_cover(
    problem: OptimizationProblem,
    estimated_variables: int,
    model_type: ModelType | None,
) -> bool:
    """The shape ``strong_on_exact_counts`` is declared for.

    "Exactly N of these" rules that together reach every variable: rosters,
    assignments, tours, timetables. On the bqm path only, and all of:

    - at most :data:`EXACT_COUNT_VARIABLES_LIMIT` estimated compiled
      variables (the caller's bqm estimate, slack bits included);
    - every variable is binary. An integer variable is encoded into bits of
      different weight, which is not the structure that was measured;
    - at least one effective hard constraint, and within each of them all
      effective coefficients are equal, so that it counts its variables
      however it is written (repeated variables are accumulated first);
    - every declared variable has a non-zero coefficient in at least one
      effective hard ``==`` constraint with a positive rhs. A ``>=`` does not
      count: on covering problems the annealer was measured to be better.

    A special case of the penalty-dominated shape below, and never the large
    dense one above, which has no effective hard constraint.
    """
    if model_type != "bqm" or estimated_variables > EXACT_COUNT_VARIABLES_LIMIT:
        return False
    if any(variable.type != "binary" for variable in problem.variables):
        return False
    hard_constraints = effective_hard_constraints(problem)
    if not hard_constraints:
        return False
    covered: set[str] = set()
    for constraint in hard_constraints:
        coefficients = nonzero_coefficients(constraint.terms)
        if len(set(coefficients.values())) != 1:
            return False
        if constraint.operator == "==" and constraint.rhs > 0:
            covered.update(coefficients)
    return all(variable.name in covered for variable in problem.variables)


def is_penalty_dominated(problem: OptimizationProblem, model_type: ModelType | None) -> bool:
    """The shape ``weak_on_penalty_dominated`` is declared for.

    On the bqm path every effective hard constraint becomes a penalty term
    (a squared one, or the pairwise ``λ·Σ x_i x_j`` of a declared hard
    at-most-one, :func:`uses_pairwise_penalty`) whose multiplier dominates
    the objective by construction (see ``penalty/strategy.py``), so the
    shape is "bqm with at least one
    effective hard constraint", at any size. The cqm path keeps hard
    constraints native and never has it.
    """
    return model_type == "bqm" and bool(effective_hard_constraints(problem))
