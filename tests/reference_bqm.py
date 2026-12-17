"""BQM 懲罰項累加的凍結對照組（僅供測試對照）。

本模組是 2026-12-17 向量化之前的實作（commit 9e8f5c8）中
``annealbridge.compiler.bqm`` 的 ``_BiasAccumulator``、``_add_squared_penalty``、
``_add_expansion``、``_add_pairwise``，以及
``annealbridge.compiler.integer_encoding.expand_square`` 的逐字凍結：只改了
名稱，運算式、運算順序、迴圈順序與 dict 的設定 / 累加語意一字未改。
``frozen_compile`` 依 ``BQMCompiler.prepare`` + ``_prepare_constraint`` +
``_prepare_pairwise`` + ``_replay_step`` + ``PreparedBQM.compile`` 的流程逐步
抄錄，但完全不使用正式碼的累加器、``_add_*``、``_replay_step``、
``PreparedBQM`` 與 ``expand_square``；只重用本次不會變動的正式碼
（整數編碼、目標式、代換、slack 編碼、估算函式）。

不得為了讓測試通過而修改本檔：正式碼的輸出必須與這裡逐位元相同。
"""

from dataclasses import dataclass

import dimod
import numpy as np

from annealbridge.compiler.integer_encoding import (
    AffineForm,
    Linear,
    Quadratic,
    encode_integer_variables,
    substitute_linear,
)
from annealbridge.compiler.objective import build_objective_bqm
from annealbridge.compiler.slack import encode_slack, nonzero_coefficients
from annealbridge.exceptions import CompilationError
from annealbridge.models import ConstraintTrace, OptimizationProblem
from annealbridge.validation.estimates import (
    compute_objective_scale,
    uses_pairwise_penalty,
    variable_bounds,
)

__all__ = [
    "FrozenBiasAccumulator",
    "FrozenCompileResult",
    "frozen_add_expansion",
    "frozen_add_pairwise",
    "frozen_add_squared_penalty",
    "frozen_compile",
    "frozen_expand_square",
]

_COMPILER_NAME = "BQMCompiler"


class FrozenBiasAccumulator:
    """``_BiasAccumulator``（dict 版）的逐字凍結。

    變數依註冊順序排列、註冊時 linear bias 為 ``0.0``；pair 以不分方向的
    變數索引為鍵，第一次貢獻直接設定該項、之後每次累加。
    """

    def __init__(self) -> None:
        self._order: list[str] = []
        self._index: dict[str, int] = {}
        self._linear: list[float] = []
        self._quadratic: dict[tuple[int, int], float] = {}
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
        key = (i, j) if i < j else (j, i)
        if key in self._quadratic:
            self._quadratic[key] += bias
        else:
            self._quadratic[key] = bias

    def vectors(
        self,
    ) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        """交給 ``from_numpy_vectors`` 的引數，建法與 :meth:`to_bqm` 完全相同。

        回傳 ``(variable_order, linear, row, col, bias, offset)``。
        """
        count = len(self._quadratic)
        pairs = np.fromiter(
            self._quadratic.keys(), dtype=np.dtype((np.int64, 2)), count=count
        ).reshape(count, 2)
        biases = np.fromiter(self._quadratic.values(), dtype=np.float64, count=count)
        return (
            list(self._order),
            np.array(self._linear, dtype=np.float64),
            np.ascontiguousarray(pairs[:, 0]),
            np.ascontiguousarray(pairs[:, 1]),
            biases,
            self.offset,
        )

    def to_bqm(self) -> dimod.BinaryQuadraticModel:
        count = len(self._quadratic)
        pairs = np.fromiter(
            self._quadratic.keys(), dtype=np.dtype((np.int64, 2)), count=count
        ).reshape(count, 2)
        biases = np.fromiter(self._quadratic.values(), dtype=np.float64, count=count)
        return dimod.BinaryQuadraticModel.from_numpy_vectors(
            np.array(self._linear, dtype=np.float64),
            (
                np.ascontiguousarray(pairs[:, 0]),
                np.ascontiguousarray(pairs[:, 1]),
                biases,
            ),
            self.offset,
            "BINARY",
            variable_order=self._order,
        )


def frozen_expand_square(
    coefficients: dict[str, float],
    constant: float,
    weight: float,
) -> tuple[Linear, Quadratic, float]:
    """``expand_square`` 的逐字凍結，``fold_square`` 固定為全部折疊（BQM 路徑）。"""
    linear: Linear = {}
    quadratic: Quadratic = {}
    items = list(coefficients.items())
    for variable, value in items:
        linear[variable] = weight * (value * value + 2.0 * constant * value)
    for i, (var_i, value_i) in enumerate(items):
        for j in range(i + 1, len(items)):
            var_j, value_j = items[j]
            quadratic[(var_i, var_j)] = 2.0 * weight * value_i * value_j
    return linear, quadratic, weight * constant * constant


def frozen_add_squared_penalty(
    model: FrozenBiasAccumulator,
    coefficients: dict[str, float],
    constant: float,
    lam: float,
) -> None:
    """``_add_squared_penalty`` 的逐字凍結。"""
    frozen_add_expansion(model, *frozen_expand_square(coefficients, constant, lam))


def frozen_add_expansion(
    model: FrozenBiasAccumulator, linear: Linear, quadratic: Quadratic, offset: float
) -> None:
    """``_add_expansion`` 的逐字凍結：先 linear、再 pair、最後 offset。"""
    for variable, value in linear.items():
        model.add_linear(variable, value)
    for (var_i, var_j), value in quadratic.items():
        model.add_quadratic(var_i, var_j, value)
    model.offset += offset


def frozen_add_pairwise(
    model: FrozenBiasAccumulator, names: tuple[str, ...], lam: float
) -> None:
    """``_add_pairwise`` 的逐字凍結：依宣告順序加入每一對 ``lam``。"""
    for position, first in enumerate(names):
        for second in names[position + 1 :]:
            model.add_quadratic(first, second, lam)


@dataclass(frozen=True)
class FrozenCompileResult:
    """:func:`frozen_compile` 的結果。

    ``vectors`` 是交給 ``from_numpy_vectors`` 的
    ``(variable_order, linear, row, col, bias, offset)``，``bqm`` 是
    ``to_bqm()`` 的結果。
    """

    vectors: tuple[list[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]
    bqm: dimod.BinaryQuadraticModel
    internal_variables: set[str]
    constraint_trace: list[ConstraintTrace]
    objective_scale: float


def frozen_compile(
    problem: OptimizationProblem, hard_penalty: float
) -> FrozenCompileResult:
    """等同 ``BQMCompiler().prepare(problem).compile(hard_penalty)`` 的累加部分。

    流程逐步抄錄自 9e8f5c8：註冊變數、加入目標式，再依
    ``problem.all_constraints()`` 的順序逐條加入懲罰項（pairwise、``==``、
    不等式 slack、redundant、soft）。soft 限制在正式碼是 prepare 時展開、
    compile 時重播；這裡直接在該步驟展開並加入，數值相同。不檢查有限性
    （那是 ``_check_finite`` 的職責，不屬於累加）。
    """
    problem.require_expanded("frozen_compile")
    bounds = variable_bounds(problem)
    forms, encodings = encode_integer_variables(problem)
    model = FrozenBiasAccumulator()
    internal_variables: set[str] = set()
    for variable in problem.variables:
        encoding = encodings.get(variable.name)
        if encoding is None:
            model.add_variable(variable.name)
            continue
        for bit in encoding.bits:
            model.add_variable(bit)
        internal_variables.update(encoding.bits)

    # BQMCompiler._compile_objective
    objective_bqm = build_objective_bqm(problem.objective, forms)
    for variable, bias in objective_bqm.linear.items():
        model.add_linear(variable, float(bias))
    for u, v, bias in objective_bqm.iter_quadratic():
        model.add_quadratic(u, v, float(bias))
    model.offset += float(objective_bqm.offset)

    constraint_trace: list[ConstraintTrace] = []
    for constraint in problem.all_constraints():
        pairwise_names: tuple[str, ...] = ()
        slack_variables: tuple[str, ...] = ()
        slack_range: int | None = None
        redundant = False
        coefficients: dict[str, float] = {}
        constant = 0.0
        soft_weight: float | None = None

        if uses_pairwise_penalty(constraint):
            # BQMCompiler._prepare_pairwise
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
            pairwise_names = names
        else:
            # BQMCompiler._prepare_constraint
            if constraint.type != "hard":
                if constraint.weight is None:
                    raise CompilationError(
                        f"Soft constraint {constraint.id} has no weight"
                    )
                soft_weight = constraint.weight
            if constraint.operator == "==":
                coefficients, shift = substitute_linear(
                    nonzero_coefficients(constraint.terms), forms
                )
                constant = shift - constraint.rhs
            else:
                encoding = encode_slack(constraint, bounds)
                redundant = encoding.redundant
                slack_range = encoding.slack_range
                if not redundant:
                    slack_variables = tuple(encoding.slack_coefficients)
                    coefficients, shift = substitute_linear(encoding.coefficients, forms)
                    for name, value in encoding.slack_coefficients.items():
                        coefficients[name] = coefficients.get(name, 0.0) + float(value)
                    constant = encoding.constant + shift

        # _replay_step
        if constraint.type == "hard":
            lam = hard_penalty
        else:
            assert soft_weight is not None
            lam = soft_weight
        if not redundant:
            for name in slack_variables:
                model.add_variable(name)
            internal_variables.update(slack_variables)
            if pairwise_names:
                frozen_add_pairwise(model, pairwise_names, lam)
            else:
                frozen_add_squared_penalty(model, coefficients, constant, lam)
        constraint_trace.append(
            ConstraintTrace(
                constraint_id=constraint.id,
                constraint_type=constraint.type,
                operator=constraint.operator,
                source_description=constraint.description,
                generated_variables=list(slack_variables),
                penalty=lam,
                slack_range=slack_range,
                redundant=redundant,
                compiler=_COMPILER_NAME,
            )
        )

    return FrozenCompileResult(
        vectors=model.vectors(),
        bqm=model.to_bqm(),
        internal_variables=internal_variables,
        constraint_trace=constraint_trace,
        objective_scale=compute_objective_scale(problem.objective, bounds),
    )
