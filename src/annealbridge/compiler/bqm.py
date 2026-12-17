"""BQM compiler: OptimizationProblem -> dimod.BinaryQuadraticModel (spec §15)."""

import logging
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

import dimod
import numpy as np

from annealbridge.compiler.base import select_business_columns
from annealbridge.compiler.integer_encoding import (
    AffineForm,
    Linear,
    Quadratic,
    encode_integer_variables,
    expand_square,
    substitute_linear,
)
from annealbridge.compiler.objective import bqm_has_finite_biases, build_objective_bqm
from annealbridge.compiler.slack import encode_slack, nonzero_coefficients
from annealbridge.exceptions import CompilationError, NonFiniteModelError
from annealbridge.models import (
    CompiledProblem,
    Constraint,
    ConstraintTrace,
    IntegerEncoding,
    ModelType,
    Objective,
    OptimizationProblem,
)
from annealbridge.validation.estimates import (
    Bounds,
    compute_objective_scale,
    uses_pairwise_penalty,
    variable_bounds,
)

if TYPE_CHECKING:
    from annealbridge.solvers.base import RawSolverResult

logger = logging.getLogger(__name__)

_COMPILER_NAME = "BQMCompiler"


# The settled interactions and the contributions still waiting to be merged
# are keyed by one ``int64`` per pair: ``(low index << 32) | high index``.
_KEY_SHIFT = 32
_KEY_MASK = (1 << _KEY_SHIFT) - 1

# A hard squared penalty or a pairwise penalty over at least this many
# compiled variables has its pairs built as numpy arrays; below it the
# per-step numpy overhead costs more than the Python loop it replaces
# (a problem made of thousands of two- or three-variable constraints would
# compile several times slower), so those keep the scalar path. Both paths
# produce the same floats.
_BLOCK_MIN_TERMS = 16

# Waiting contributions are merged into the settled interactions once
# there are at least ``max(_MERGE_FLOOR, _MERGE_FACTOR * settled)`` of
# them. The check runs after every constraint, so what waits never
# exceeds that bound plus one constraint's pairs: the working memory of a
# compile follows the final interaction count and the widest constraint,
# not the number of constraints, however many of them cover the same
# pairs. The factor keeps the merges amortised (a merge triggered by the
# bound sorts at most ``1 + 1 / _MERGE_FACTOR`` times what arrived since
# the last one; only the final merge of :meth:`_BiasAccumulator.to_bqm`
# runs below the bound); the floor keeps a small model to a single merge.
_MERGE_FLOOR = 1 << 16
_MERGE_FACTOR = 2


class _BiasAccumulator:
    """Linear, quadratic and offset contributions gathered before dimod builds the model.

    The penalty terms used to go into a live ``dimod.BinaryQuadraticModel``
    one ``add_linear`` / ``add_quadratic`` call at a time, about a
    microsecond each through the cython layer, which was most of a compile
    on a model with tens of thousands of interactions (2026-09-11 batch 4
    performance fix). This accumulator keeps the very same arithmetic:
    every bias is the same chain of float additions in the very order the
    ``add_*`` calls ran (the objective first, then each constraint's
    penalty in constraint order), and :meth:`to_bqm` hands the finished
    vectors to ``from_numpy_vectors``, which only copies them. A pair is
    keyed by variable index without orientation, exactly as dimod keys an
    interaction, so a contribution to ``(v, u)`` lands on the ``(u, v)``
    entry; the first contribution sets the entry (dimod inserts a new
    interaction's bias as given) and every later one adds. A variable is
    registered with linear bias ``0.0``, as ``add_variable`` does, and the
    registration order is the model's variable order, which the 3a golden
    test pins.

    The quadratic part is not folded as it arrives (2026-12-17 performance
    fix: a dict insert per contribution was most of a compile on a model
    with wide constraints, millions of contributions for under a million
    interactions). Contributions wait, in arrival order, as scalars
    (:meth:`add_quadratic`) or as whole arrays (:meth:`add_quadratic_block`),
    and :meth:`merge` folds them into the settled interactions, which stay
    in first-contribution order. The result is the one the entry-by-entry
    fold gives, bit for bit: same interactions, same order, same chain of
    additions per bias, ``-0.0`` included.
    ``tests/unit/test_bqm_accumulation_reference.py`` holds it to a frozen
    copy of the dict implementation.
    """

    def __init__(self) -> None:
        self._order: list[str] = []
        self._index: dict[str, int] = {}
        self._linear: list[float] = []
        # Settled interactions in first-contribution order. Both arrays are
        # replaced by a merge, never written in place, so copies share them.
        self._keys = np.empty(0, dtype=np.int64)
        self._biases = np.empty(0, dtype=np.float64)
        # Contributions not merged yet: the blocks in arrival order, then
        # the scalars (sealed into a block before another block arrives).
        self._blocks: list[tuple[np.ndarray, np.ndarray]] = []
        self._block_size = 0
        self._scalar_keys: list[int] = []
        self._scalar_biases: list[float] = []
        self.offset: float = 0.0

    def add_variable(self, name: str) -> None:
        if name in self._index:
            return
        self._index[name] = len(self._order)
        self._order.append(name)
        self._linear.append(0.0)

    def add_linear(self, name: str, bias: float) -> None:
        self._linear[self._index[name]] += bias

    def add_quadratic(self, u: str, v: str, bias: float) -> None:
        i = self._index[u]
        j = self._index[v]
        if i == j:
            raise ValueError(f"{u!r} cannot have an interaction with itself")
        self._scalar_keys.append(
            (i << _KEY_SHIFT) | j if i < j else (j << _KEY_SHIFT) | i
        )
        self._scalar_biases.append(bias)

    def indices(self, names: Iterable[str]) -> np.ndarray:
        """The model indices of ``names`` as an ``int64`` array, in their order."""
        index = self._index
        return np.array([index[name] for name in names], dtype=np.int64)

    def add_quadratic_block(
        self, first: np.ndarray, second: np.ndarray, biases: np.ndarray
    ) -> None:
        """Add ``biases[k]`` to the pair ``(first[k], second[k])`` for every ``k``.

        ``first`` and ``second`` hold model indices (``int64``) and
        ``biases`` is ``float64``. The contributions count as arriving in
        array order, after everything added so far, exactly as that many
        :meth:`add_quadratic` calls would. ``biases`` is kept, not copied:
        the caller must not write to it afterwards. An empty block adds
        nothing.
        """
        if len(first) == 0:
            return
        same = first == second
        if same.any():
            name = self._order[int(first[int(np.argmax(same))])]
            raise ValueError(f"{name!r} cannot have an interaction with itself")
        self._seal_scalars()
        keys = np.minimum(first, second)
        keys <<= _KEY_SHIFT
        keys |= np.maximum(first, second)
        self._blocks.append((keys, biases))
        self._block_size += len(keys)

    def _seal_scalars(self) -> None:
        """Turn the waiting scalar contributions into a block, keeping their place."""
        if not self._scalar_keys:
            return
        self._blocks.append(
            (
                np.array(self._scalar_keys, dtype=np.int64),
                np.array(self._scalar_biases, dtype=np.float64),
            )
        )
        self._block_size += len(self._scalar_keys)
        self._scalar_keys = []
        self._scalar_biases = []

    def merge_when_due(self) -> None:
        """Merge once the waiting contributions reach the bound (see ``_MERGE_FLOOR``)."""
        waiting = self._block_size + len(self._scalar_keys)
        if waiting >= max(_MERGE_FLOOR, _MERGE_FACTOR * len(self._keys)):
            self.merge()

    def merge(self) -> None:
        """Fold every waiting contribution into the settled interactions.

        The settled entries and the waiting contributions are laid out in
        arrival order (a settled bias stands for the contributions already
        folded into it, so it comes first) and sorted by pair with a
        *stable* sort: each pair's contributions end up adjacent and still
        in arrival order. ``np.bincount`` then adds them one at a time in
        that order, which is the chain of additions ``entry += bias`` made;
        a pairwise or buffered sum (``np.sum``, ``np.add.reduceat``) would
        round differently and an indexed ``+=`` would drop repeats. The
        waiting contributions are never summed among themselves first:
        float addition is not associative, so ``(settled + a) + b`` must
        not become ``settled + (a + b)``.

        ``np.bincount`` starts every sum from ``0.0`` where the entry
        started from its first contribution. ``0.0 + x`` is ``x`` bit for
        bit unless ``x`` is ``-0.0``, and a sum of floats is ``-0.0`` only
        when every operand is, so the two differ exactly on the pairs whose
        contributions are all ``-0.0`` (a zero or underflowed product with
        a negative factor); those are set back to ``-0.0``.

        The pairs come out in the order of their first contribution, the
        order a dict keeps: the settled ones stay where they are (each is
        its own first occurrence, at the front) and the new ones follow.
        """
        self._seal_scalars()
        if not self._blocks:
            return
        keys = np.concatenate([self._keys, *(block[0] for block in self._blocks)])
        biases = np.concatenate([self._biases, *(block[1] for block in self._blocks)])
        self._blocks = []
        self._block_size = 0

        by_key = np.argsort(keys, kind="stable")
        sorted_keys = keys[by_key]
        starts = np.empty(len(keys), dtype=bool)
        starts[0] = True
        np.not_equal(sorted_keys[1:], sorted_keys[:-1], out=starts[1:])
        group = np.cumsum(starts, dtype=np.int64)
        group -= 1
        count = int(group[-1]) + 1

        sorted_biases = biases[by_key]
        sums = np.bincount(group, weights=sorted_biases, minlength=count)
        zero = sorted_biases == 0.0
        if zero.any():
            negative_zero = zero & np.signbit(sorted_biases)
            if negative_zero.any():
                others = np.bincount(group, weights=~negative_zero, minlength=count)
                sums[others == 0.0] = -0.0

        # ``firsts[g]`` is where pair ``g`` first appears in arrival order
        # (the sort is stable); ranking those positions gives each pair its
        # place in the output.
        firsts = by_key[starts]
        is_first = np.zeros(len(keys), dtype=bool)
        is_first[firsts] = True
        rank = np.cumsum(is_first, dtype=np.int64)[firsts]
        rank -= 1
        merged = np.empty(count, dtype=np.float64)
        merged[rank] = sums
        self._keys = keys[is_first]
        self._biases = merged

    def copy(self) -> "_BiasAccumulator":
        """An independent accumulator in the same state.

        The lists are new, the floats immutable and the arrays never
        written in place, so adding to the copy never touches this one (the
        prepared snapshot of :class:`PreparedBQM`).
        """
        other = _BiasAccumulator()
        other._order = list(self._order)
        other._index = dict(self._index)
        other._linear = list(self._linear)
        other._keys = self._keys
        other._biases = self._biases
        other._blocks = list(self._blocks)
        other._block_size = self._block_size
        other._scalar_keys = list(self._scalar_keys)
        other._scalar_biases = list(self._scalar_biases)
        other.offset = self.offset
        return other

    def to_bqm(self) -> dimod.BinaryQuadraticModel:
        self.merge()
        return dimod.BinaryQuadraticModel.from_numpy_vectors(
            np.array(self._linear, dtype=np.float64),
            (self._keys >> _KEY_SHIFT, self._keys & _KEY_MASK, self._biases),
            self.offset,
            "BINARY",
            variable_order=self._order,
        )


def _add_squared_penalty(
    model: _BiasAccumulator,
    coefficients: Mapping[str, float],
    constant: float,
    lam: float,
) -> None:
    """Add ``lam * (sum(c_i * y_i) + constant)^2`` to ``model``.

    The expansion is :func:`expand_square`'s (2026-09-09 review F-13a: the
    one the CQM path's ``expand_square_qm`` uses). Every compiled variable
    is a bit here, so ``y^2 == y`` and the whole diagonal folds into the
    linear bias. All contributions accumulate (dimod ``add_*`` semantics),
    never overwrite.

    A narrow term goes through :func:`expand_square` itself. From
    ``_BLOCK_MIN_TERMS`` variables on, the pairs are built as arrays
    instead of one dict entry each (2026-12-17 performance fix): the same
    pairs in the same order, ``(0, 1), (0, 2), ..., (1, 2), ...``, each
    bias the same two multiplications, ``((2.0 * lam) * c_i) * c_j``. The
    linear biases and the offset are the scalar expressions of
    :func:`expand_square`, written out again. An overflow is left to
    :func:`_check_finite`, as the scalar arithmetic leaves it.
    """
    count = len(coefficients)
    if count < _BLOCK_MIN_TERMS:
        _add_expansion(model, *expand_square(coefficients, constant, lam))
        return
    for variable, value in coefficients.items():
        model.add_linear(variable, lam * (value * value + 2.0 * constant * value))
    values = np.fromiter(coefficients.values(), dtype=np.float64, count=count)
    indices = model.indices(coefficients)
    first, second = np.triu_indices(count, 1)
    with np.errstate(over="ignore", invalid="ignore"):
        scaled = (2.0 * lam) * values
        biases = scaled[first] * values[second]
    model.add_quadratic_block(indices[first], indices[second], biases)
    model.offset += lam * constant * constant


def _add_expansion(
    model: _BiasAccumulator, linear: Linear, quadratic: Quadratic, offset: float
) -> None:
    """Add one :func:`expand_square` result to ``model``.

    Linear entries first, then the pairs, then the offset: the order the
    penalty term has always been added in. A soft constraint's cached
    expansion (:class:`_ConstraintStep`) is replayed through here, so it
    lands exactly as a fresh one would.
    """
    for variable, value in linear.items():
        model.add_linear(variable, value)
    for (var_i, var_j), value in quadratic.items():
        model.add_quadratic(var_i, var_j, value)
    model.offset += offset


def _add_pairwise(model: _BiasAccumulator, names: tuple[str, ...], lam: float) -> None:
    """Add ``lam * sum(x_i * x_j for i < j)`` over ``names`` to ``model``.

    The encoding of a declared hard at-most-one (schema 1.2 spec §7.1):
    zero while at most one variable is chosen, ``lam * C(k, 2) >= lam``
    once ``k >= 2`` are, so the hard-penalty dominance argument holds as it
    does for the slack encoding, with no slack variable and no linear or
    constant part. The pairs go in declaration order, ``(0, 1), (0, 2),
    ..., (1, 2), ...``, like every other contribution (accumulated, never
    overwritten); from ``_BLOCK_MIN_TERMS`` variables on they are handed
    over as one array block in that same order.
    """
    count = len(names)
    if count < _BLOCK_MIN_TERMS:
        for position, first in enumerate(names):
            for second in names[position + 1 :]:
                model.add_quadratic(first, second, lam)
        return
    indices = model.indices(names)
    first_position, second_position = np.triu_indices(count, 1)
    model.add_quadratic_block(
        indices[first_position],
        indices[second_position],
        np.full(len(first_position), lam, dtype=np.float64),
    )


def _check_finite(
    bqm: dimod.BinaryQuadraticModel, problem: OptimizationProblem, hard_penalty: float
) -> None:
    """Raise :class:`NonFiniteModelError` if any bias of ``bqm`` is not finite.

    The test itself is :func:`bqm_has_finite_biases`, the vectorised form of
    the very predicate the CQM path runs as :func:`has_finite_biases`
    (review F-06); the wording stays here because the hard penalty is this
    path's own.
    """
    if not bqm_has_finite_biases(bqm):
        raise NonFiniteModelError(
            f"Compiled model of problem {problem.name} has a non-finite bias "
            f"at hard_penalty={hard_penalty!r}: the penalty or coefficient "
            f"arithmetic overflowed the floating-point range"
        )


@dataclass(frozen=True)
class _ConstraintStep:
    """One constraint's penalty term with everything but the hard penalty settled.

    ``coefficients`` and ``constant`` are the squared term over compiled
    variables, slack bits already merged in; ``slack_variables`` are
    registered right before the term is added, as a fresh compile does. A
    soft constraint's term does not depend on the hard penalty, so it is
    expanded once with the constraint's own weight (``soft_weight``) into
    ``soft_expansion``; a hard one is expanded per compile. A redundant
    inequality adds nothing. A declared hard at-most-one
    (``uses_pairwise_penalty``) carries its variables in ``pairwise_names``
    and no squared term (empty ``coefficients``, ``constant`` 0.0): its
    penalty is :func:`_add_pairwise` at the compile's hard penalty. Read
    only: every :meth:`PreparedBQM.compile` replays the same steps.
    """

    constraint: Constraint
    slack_variables: tuple[str, ...]
    coefficients: Mapping[str, float]
    constant: float
    slack_range: int | None
    redundant: bool
    soft_weight: float | None
    soft_expansion: tuple[Linear, Quadratic, float] | None
    pairwise_names: tuple[str, ...] = ()


def _replay_step(
    model: _BiasAccumulator,
    step: _ConstraintStep,
    hard_penalty: float,
    internal_variables: set[str],
) -> ConstraintTrace:
    """Add ``step``'s penalty term to ``model`` and return its trace."""
    constraint = step.constraint
    # §10.4: hard penalty and soft weight come from different sources and
    # must never substitute for each other.
    if constraint.type == "hard":
        lam = hard_penalty
    else:
        assert step.soft_weight is not None  # set by _prepare_constraint
        lam = step.soft_weight
    if not step.redundant:
        for name in step.slack_variables:
            model.add_variable(name)
        internal_variables.update(step.slack_variables)
        if step.pairwise_names:
            _add_pairwise(model, step.pairwise_names, lam)
        elif step.soft_expansion is None:
            _add_squared_penalty(model, step.coefficients, step.constant, lam)
        else:
            _add_expansion(model, *step.soft_expansion)
        # Once per constraint: this is what bounds the waiting contributions
        # (see ``_MERGE_FLOOR``).
        model.merge_when_due()
    return ConstraintTrace(
        constraint_id=constraint.id,
        constraint_type=constraint.type,
        operator=constraint.operator,
        source_description=constraint.description,
        generated_variables=list(step.slack_variables),
        penalty=lam,
        slack_range=step.slack_range,
        redundant=step.redundant,
        compiler=_COMPILER_NAME,
    )


@dataclass(frozen=True)
class PreparedBQM:
    """:meth:`BQMCompiler.prepare`'s result: a compile short of the hard penalty.

    ``base`` holds every business variable (or encoding bit) registered and
    the objective accumulated; ``steps`` holds one :class:`_ConstraintStep`
    per constraint. :meth:`compile` copies ``base`` and replays the steps in
    constraint order, so every bias is the same chain of float additions a
    from-scratch compile makes, and nothing held here ever changes: any
    number of compiles, at any penalties, in any order, each equal bit for
    bit to ``BQMCompiler().compile(problem, hard_penalty)`` (variable order,
    biases and offset). Each compiled problem gets its own copy of the
    integer encodings, as a fresh compile would.
    """

    problem: OptimizationProblem
    base: _BiasAccumulator
    encoding_bits: frozenset[str]
    integer_encodings: dict[str, IntegerEncoding]
    objective_scale: float
    steps: tuple[_ConstraintStep, ...]

    def compile(self, hard_penalty: float | None) -> CompiledProblem:
        """Finish the compile with ``hard_penalty`` as the hard-constraint lambda."""
        if hard_penalty is None:
            raise CompilationError("BQMCompiler requires a hard_penalty; got None")
        model = self.base.copy()
        internal_variables = set(self.encoding_bits)
        constraint_trace = [
            _replay_step(model, step, hard_penalty, internal_variables)
            for step in self.steps
        ]
        bqm = model.to_bqm()
        # 2026-09-09 review (F-07): the penalty arithmetic is plain float
        # multiplication, which overflows to ``inf`` silently; a model with
        # a non-finite bias must never reach a backend.
        _check_finite(bqm, self.problem, hard_penalty)

        compiled = CompiledProblem(
            model_type="bqm",
            model=bqm,
            original_problem=self.problem,
            internal_variables=internal_variables,
            constraint_trace=constraint_trace,
            hard_penalty=hard_penalty,
            objective_scale=self.objective_scale,
            num_variables=bqm.num_variables,
            num_interactions=bqm.num_interactions,
            integer_encodings={
                name: encoding.model_copy(deep=True)
                for name, encoding in self.integer_encodings.items()
            },
        )
        logger.info(
            "Compiled problem %s: %d variables (%d internal, %d integer encoded), "
            "hard_penalty=%s",
            self.problem.name,
            compiled.num_variables,
            len(internal_variables),
            len(self.integer_encodings),
            hard_penalty,
        )
        return compiled


class BQMCompiler:
    """Compiles an :class:`OptimizationProblem` into a binary quadratic model.

    Maximization objectives are converted to minimization energy by negating
    every objective coefficient including the constant, so that
    ``energy == sign * objective + sum(penalties)`` holds exactly.
    The input problem is never mutated.

    Integer variables (IR 1.1) are binary-expanded into ``__int_<name>_<k>``
    bits (3b §14): every objective and constraint expression is rewritten
    through the variables' affine forms before it enters the model, and
    :meth:`decode` folds the bits back into integer values. A binary-only
    problem has identity forms and compiles exactly as before.
    """

    @property
    def model_type(self) -> ModelType:
        return "bqm"

    @property
    def uses_hard_penalty(self) -> bool:
        return True

    def compile(
        self,
        problem: OptimizationProblem,
        hard_penalty: float | None,
    ) -> CompiledProblem:
        """Compile ``problem``; hard constraints use ``hard_penalty`` as lambda.

        ``hard_penalty`` must be a float: the BQM compiler expresses hard
        constraints as penalty terms, so ``None`` is a caller (service)
        error, not a problem error.
        """
        if hard_penalty is None:
            raise CompilationError("BQMCompiler requires a hard_penalty; got None")
        return self.prepare(problem).compile(hard_penalty)

    def prepare(self, problem: OptimizationProblem) -> PreparedBQM:
        """Every step of :meth:`compile` that does not depend on the hard penalty.

        Integer encodings, variable registration, the objective, each
        constraint's substitution and slack encoding and every soft
        penalty run here, once and in :meth:`compile`'s order (so a problem
        error surfaces exactly as it would there); the returned
        :class:`PreparedBQM` finishes the compile for any hard penalty.
        :meth:`compile` itself is ``prepare(problem).compile(hard_penalty)``,
        so there is one code path.
        """
        problem.require_expanded("BQMCompiler.prepare")
        bounds = variable_bounds(problem)
        forms, encodings = encode_integer_variables(problem)
        # The biases accumulate outside dimod, which builds the model once
        # at the end (batch 4); the registration order below is the model's
        # variable order.
        model = _BiasAccumulator()
        encoding_bits: set[str] = set()
        for variable in problem.variables:
            # A binary variable is registered under its own name (the 3a
            # order and naming, which the golden test pins); an integer
            # variable contributes its encoding bits in ``k`` order instead.
            encoding = encodings.get(variable.name)
            if encoding is None:
                model.add_variable(variable.name)
                continue
            for bit in encoding.bits:
                model.add_variable(bit)
            encoding_bits.update(encoding.bits)

        self._compile_objective(model, problem.objective, forms)
        # Settle the objective's pairs once, so no compile sorts them again.
        model.merge()

        steps = tuple(
            self._prepare_constraint(constraint, bounds, forms)
            for constraint in problem.all_constraints()
        )
        return PreparedBQM(
            problem=problem,
            base=model,
            encoding_bits=frozenset(encoding_bits),
            integer_encodings=encodings,
            objective_scale=compute_objective_scale(problem.objective, bounds),
            steps=steps,
        )

    def decode(
        self, compiled: CompiledProblem, raw: "RawSolverResult"
    ) -> "RawSolverResult":
        """Business-variable view of a BQM backend's bit matrix (3b §13).

        Without integer variables this is pure column selection and keeps
        the backend's ``int8`` bit matrix. With integer variables the
        result is ``int64``: each integer column is
        ``lower + bits @ coefficients`` over its encoding bits, binary
        columns are copied, and the bit and slack columns are dropped. The
        encoding guarantees every value lies within the variable's bounds,
        so nothing is clamped. ``energies``, the row order, ``backend`` and
        ``metadata`` pass through untouched.
        """
        encodings = compiled.integer_encodings
        if not encodings:
            return select_business_columns(compiled, raw)

        column = {name: index for index, name in enumerate(raw.variables)}

        def column_of(name: str, kind: str) -> int:
            try:
                return column[name]
            except KeyError:
                raise ValueError(
                    f"solver result from backend '{raw.backend}' lacks {kind} {name!r}"
                ) from None

        names = [variable.name for variable in compiled.original_problem.variables]
        samples = np.empty((raw.num_samples, len(names)), dtype=np.int64)
        for position, name in enumerate(names):
            encoding = encodings.get(name)
            if encoding is None:
                samples[:, position] = raw.samples[:, column_of(name, "business variable")]
                continue
            bit_columns = [column_of(bit, "encoding bit") for bit in encoding.bits]
            bits = raw.samples[:, bit_columns].astype(np.int64, copy=False)
            coefficients = np.asarray(encoding.coefficients, dtype=np.int64)
            samples[:, position] = encoding.lower + bits @ coefficients
        return raw.model_copy(update={"variables": names, "samples": samples})

    def _compile_objective(
        self,
        model: _BiasAccumulator,
        objective: Objective,
        forms: Mapping[str, AffineForm],
    ) -> None:
        # Shared with the CQM compiler (3a §14). The objective model's biases
        # are added into the pre-registered variables exactly like ``update``
        # did (``0.0 + bias`` per linear entry, one entry per pair, the
        # offset added once), so the output is unchanged.
        objective_bqm = build_objective_bqm(objective, forms)
        for variable, bias in objective_bqm.linear.items():
            model.add_linear(variable, float(bias))
        for u, v, bias in objective_bqm.iter_quadratic():
            model.add_quadratic(u, v, float(bias))
        model.offset += float(objective_bqm.offset)

    def _prepare_pairwise(
        self, constraint: Constraint, forms: Mapping[str, AffineForm]
    ) -> _ConstraintStep:
        """The step of a declared hard at-most-one (schema 1.2 spec §7.1).

        No slack and no squared term: the variables are kept for
        :func:`_add_pairwise`, which runs at each compile's hard penalty.
        The validator guarantees distinct binary variables; a problem that
        skipped it gets a plain :class:`CompilationError` here rather than
        a model with a self-interaction or an encoding bit in the pairs.
        """
        names = tuple(term.variable for term in constraint.terms)
        if len(set(names)) != len(names):
            raise CompilationError(
                f"Cardinality constraint {constraint.id} lists a variable more "
                "than once; validate_problem must reject it before compiling"
            )
        for name in names:
            if forms.get(name) != AffineForm(constant=0.0, coefficients={name: 1.0}):
                raise CompilationError(
                    f"Cardinality constraint {constraint.id} counts {name!r}, "
                    "which is not a declared binary variable; validate_problem "
                    "must reject it before compiling"
                )
        return _ConstraintStep(
            constraint=constraint,
            slack_variables=(),
            coefficients={},
            constant=0.0,
            slack_range=None,
            redundant=False,
            soft_weight=None,
            soft_expansion=None,
            pairwise_names=names,
        )

    def _prepare_constraint(
        self,
        constraint: Constraint,
        bounds: Bounds,
        forms: Mapping[str, AffineForm],
    ) -> _ConstraintStep:
        if uses_pairwise_penalty(constraint):
            return self._prepare_pairwise(constraint, forms)

        # §10.4: a soft constraint's lambda is its own weight, never the
        # hard penalty; a hard constraint's is supplied per compile.
        soft_weight: float | None = None
        if constraint.type != "hard":
            if constraint.weight is None:
                raise CompilationError(
                    f"Soft constraint {constraint.id} has no weight"
                )
            soft_weight = constraint.weight

        slack_variables: tuple[str, ...] = ()
        slack_range: int | None = None
        redundant = False
        coefficients: dict[str, float] = {}
        constant = 0.0

        # 3b §14.1 / §14.3: the business coefficients are rewritten through
        # the affine forms, which turns an integer variable into its bits
        # and moves ``sum(c * lower)`` into the penalty's constant. Identity
        # forms (binary variables) leave both exactly as they were.
        if constraint.operator == "==":
            coefficients, shift = substitute_linear(
                nonzero_coefficients(constraint.terms), forms
            )
            constant = shift - constraint.rhs
        else:
            # ``encode_slack`` sizes the slack from the variables' bounds via
            # the same ``analyze_inequality`` the estimates use, so the
            # range ``rhs - lhs_min`` already covers the integer lhs.
            encoding = encode_slack(constraint, bounds)
            redundant = encoding.redundant
            slack_range = encoding.slack_range
            if not redundant:
                slack_variables = tuple(encoding.slack_coefficients)
                coefficients, shift = substitute_linear(encoding.coefficients, forms)
                for name, value in encoding.slack_coefficients.items():
                    coefficients[name] = coefficients.get(name, 0.0) + float(value)
                constant = encoding.constant + shift

        # The soft term is fixed by the constraint's own weight, so its
        # expansion is done once here; a hard term waits for the penalty.
        soft_expansion = None
        if soft_weight is not None and not redundant:
            soft_expansion = expand_square(coefficients, constant, soft_weight)
        return _ConstraintStep(
            constraint=constraint,
            slack_variables=slack_variables,
            coefficients=coefficients,
            constant=constant,
            slack_range=slack_range,
            redundant=redundant,
            soft_weight=soft_weight,
            soft_expansion=soft_expansion,
        )
