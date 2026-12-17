"""BQM 懲罰項累加與凍結對照組（``tests/reference_bqm.py``）的隨機對照測試。

正式碼 ``BQMCompiler.prepare(...).compile(...)`` 的輸出必須與 9e8f5c8 的逐字
凍結 ``frozen_compile`` 在兩層都逐位元相同：

* 交給 dimod 的陣列層：攔截 ``dimod.BinaryQuadraticModel.from_numpy_vectors``
  的引數（variable order、linear、row / col / bias、offset、vartype）。dimod
  0.12 會把 quadratic 的 ``-0.0`` 轉成 ``+0.0``，只比最終模型看不到這類差異；
  攔截器只看呼叫引數，不依賴正式碼內部屬性。
* 最終模型層：``to_numpy_vectors`` 的結果，加上 trace、內部變數、
  objective scale 與變數 / interaction 數。

題庫：小型隨機題、中型題（跨過 16 項門檻）、schema 1.2 cardinality 題、
``-0.0`` 與邊界題，以及一題稠密大題。每題用同一個 ``PreparedBQM`` 依序以多個
hard penalty 編譯（含反序與重複），每次都與凍結版比對。所有隨機部分都用固定
種子；不 skip、不 xfail。
"""

import functools
import inspect
import random
import time
from collections.abc import Callable

import dimod
import numpy as np
import pytest

from annealbridge.compiler import BQMCompiler
from annealbridge.compiler import bqm as bqm_module
from annealbridge.compiler.bqm import _BiasAccumulator
from annealbridge.exceptions import CompilationError, NonFiniteModelError
from annealbridge.models import OptimizationProblem
from tests.builders import hard, lin, quad, soft
from tests.reference_bqm import (
    FrozenBiasAccumulator,
    FrozenCompileResult,
    frozen_compile,
)

# ---------------------------------------------------------------------------
# Penalty 序列：遞增、反序、重複，以及（小型題與邊界題）正負零
# ---------------------------------------------------------------------------

PENALTY_BASE = [0.31, 1e3 / 3, 7.77e5]
PENALTY_SEQUENCE = [
    *PENALTY_BASE,
    *reversed(PENALTY_BASE),
    2.48,
    2.48,
    0.31,
    1e3,
    0.31,
]
PENALTY_SEQUENCE_WITH_ZEROS = [*PENALTY_SEQUENCE, 0.0, -0.0, 0.31, -0.0, 0.0]

SMALL_MINIMUM = 300
MEDIUM_MINIMUM = 30
CARDINALITY_MINIMUM = 40

CONSTRAINT_COEFFICIENTS = (1, 2, 3, -1, -2, 5, 0.1, 1 / 3, -0.7, 2.5)
SOFT_WEIGHTS = (0.3, 1.7, 3, 1 / 7)
OBJECTIVE_COEFFICIENTS = (0.1, 1 / 3, -0.7, 1e6 + 0.1, 7.3e-3)

Vectors = tuple


# ---------------------------------------------------------------------------
# 攔截 from_numpy_vectors
# ---------------------------------------------------------------------------

_ORIGINAL_FROM_NUMPY_VECTORS = dimod.BinaryQuadraticModel.__dict__[
    "from_numpy_vectors"
].__func__
_FROM_NUMPY_VECTORS_SIGNATURE = inspect.signature(_ORIGINAL_FROM_NUMPY_VECTORS)


@pytest.fixture
def recorded_calls(monkeypatch) -> list[Vectors]:
    """記錄每一次 ``from_numpy_vectors`` 的引數，並照常呼叫原函式。

    每筆是 ``(variable_order, linear, row, col, bias, offset, vartype)``，
    陣列在呼叫當下複製，之後的任何修改都不影響紀錄。
    """
    calls: list[Vectors] = []

    def recording(cls, *args, **kwargs):
        bound = _FROM_NUMPY_VECTORS_SIGNATURE.bind(cls, *args, **kwargs)
        bound.apply_defaults()
        arguments = bound.arguments
        row, col, bias = arguments["quadratic"]
        order = arguments["variable_order"]
        calls.append(
            (
                None if order is None else list(order),
                np.array(arguments["linear"], dtype=np.float64, copy=True),
                np.array(row, copy=True),
                np.array(col, copy=True),
                np.array(bias, dtype=np.float64, copy=True),
                arguments["offset"],
                arguments["vartype"],
            )
        )
        return _ORIGINAL_FROM_NUMPY_VECTORS(cls, *args, **kwargs)

    monkeypatch.setattr(
        dimod.BinaryQuadraticModel, "from_numpy_vectors", classmethod(recording)
    )
    return calls


# ---------------------------------------------------------------------------
# 比對工具（兩層皆逐位元）
# ---------------------------------------------------------------------------


def assert_same_vectors(recorded: Vectors, frozen_vectors: Vectors) -> None:
    """交給 dimod 的陣列逐位元相同（含 ``-0.0`` 的符號）。"""
    got_order, got_linear, got_row, got_col, got_bias, got_offset, got_vartype = recorded
    want_order, want_linear, want_row, want_col, want_bias, want_offset = frozen_vectors
    assert got_order == list(want_order), "variable_order differs"
    assert (
        np.asarray(got_linear, dtype=np.float64).tobytes()
        == np.asarray(want_linear, dtype=np.float64).tobytes()
    ), "linear biases differ"
    assert (
        np.asarray(got_row).astype(np.int64).tobytes()
        == np.asarray(want_row).astype(np.int64).tobytes()
    ), "row indices differ"
    assert (
        np.asarray(got_col).astype(np.int64).tobytes()
        == np.asarray(want_col).astype(np.int64).tobytes()
    ), "col indices differ"
    assert (
        np.asarray(got_bias, dtype=np.float64).tobytes()
        == np.asarray(want_bias, dtype=np.float64).tobytes()
    ), "quadratic biases differ"
    assert float(got_offset).hex() == float(want_offset).hex(), "offset differs"
    assert dimod.as_vartype(got_vartype) is dimod.BINARY, "vartype differs"


def assert_same_bqm(actual: dimod.BinaryQuadraticModel, expected) -> None:
    """兩個 dimod BQM 逐位元相同：變數順序、係數（含 dtype）、offset、vartype。"""
    a_lin, (a_row, a_col, a_quad), a_off, a_labels = actual.to_numpy_vectors(
        return_labels=True
    )
    e_lin, (e_row, e_col, e_quad), e_off, e_labels = expected.to_numpy_vectors(
        return_labels=True
    )
    assert list(a_labels) == list(e_labels), "labels differ"
    for name, got, want in (
        ("linear", a_lin, e_lin),
        ("row", a_row, e_row),
        ("col", a_col, e_col),
        ("quadratic", a_quad, e_quad),
    ):
        assert got.dtype == want.dtype, f"{name} dtype differs"
        assert got.tobytes() == want.tobytes(), f"{name} differs"
    assert float(a_off).hex() == float(e_off).hex(), "offset differs"
    assert actual.vartype == expected.vartype, "vartype differs"


def assert_matches_frozen(compiled, recorded: Vectors, frozen: FrozenCompileResult) -> None:
    """正式碼的一次 compile 與凍結版兩層都逐位元相同。"""
    assert_same_vectors(recorded, frozen.vectors)
    assert_same_bqm(compiled.model, frozen.bqm)
    assert compiled.internal_variables == frozen.internal_variables
    assert compiled.constraint_trace == frozen.constraint_trace
    assert compiled.objective_scale.hex() == frozen.objective_scale.hex()
    assert compiled.num_variables == frozen.bqm.num_variables
    assert compiled.num_interactions == frozen.bqm.num_interactions


def has_negative_zero(values) -> bool:
    array = np.asarray(values, dtype=np.float64)
    return bool(np.any(np.signbit(array) & (array == 0)))


def run_penalty_sequence(
    problem: OptimizationProblem,
    penalties: list[float],
    label: str,
    calls: list[Vectors],
) -> list[FrozenCompileResult]:
    """同一個 PreparedBQM 依序 compile ``penalties``，每次都與凍結版比對。"""
    prepared = BQMCompiler().prepare(problem)
    cache: dict[str, FrozenCompileResult] = {}
    results = []
    for penalty in penalties:
        calls.clear()
        compiled = prepared.compile(penalty)
        assert len(calls) == 1, f"{label}: expected one from_numpy_vectors call"
        recorded = calls[0]
        key = float(penalty).hex()
        if key not in cache:
            cache[key] = frozen_compile(problem, penalty)
        frozen = cache[key]
        try:
            assert_matches_frozen(compiled, recorded, frozen)
        except AssertionError as exc:
            raise AssertionError(f"{label} hard_penalty={penalty!r}: {exc}") from exc
        results.append(frozen)
    return results


# ---------------------------------------------------------------------------
# 題目產生器
# ---------------------------------------------------------------------------


def _problem(
    variables: list[dict],
    constraints: list[dict],
    *,
    linear: list[dict] | None = None,
    quadratic: list[dict] | None = None,
    direction: str = "minimize",
    version: str = "1.1",
    cardinality: list[dict] | None = None,
    name: str = "reference",
) -> OptimizationProblem:
    payload = {
        "version": version,
        "name": name,
        "variables": variables,
        "objective": {
            "direction": direction,
            "linear_terms": linear or [],
            "quadratic_terms": quadratic or [],
        },
        "constraints": constraints,
        "solver": {"backend": "simulated_annealing"},
    }
    if cardinality is not None:
        payload["cardinality_constraints"] = cardinality
    return OptimizationProblem.model_validate(payload)


def _binary(name: str) -> dict:
    return {"name": name, "type": "binary"}


def _integer(name: str, lower: int, upper: int) -> dict:
    return {"name": name, "type": "integer", "lower_bound": lower, "upper_bound": upper}


def _bounds_of(variable: dict) -> tuple[int, int]:
    if variable["type"] == "binary":
        return 0, 1
    return variable["lower_bound"], variable["upper_bound"]


def _lhs_range(terms: list[dict], bounds: dict[str, tuple[int, int]]) -> tuple[float, float]:
    accumulated: dict[str, float] = {}
    for term in terms:
        accumulated[term["variable"]] = (
            accumulated.get(term["variable"], 0.0) + term["coefficient"]
        )
    low = high = 0.0
    for name, value in accumulated.items():
        lower, upper = bounds[name]
        low += min(value * lower, value * upper)
        high += max(value * lower, value * upper)
    return low, high


def _inequality_rhs(
    rng: random.Random, operator: str, low: float, high: float
) -> float:
    """多數落在 lhs 範圍內；少數 redundant 或（刻意）不可能滿足。"""
    draw = rng.random()
    if draw < 0.1:  # redundant
        return round(high + rng.uniform(0.5, 5.0), 1) if operator == "<=" else round(
            low - rng.uniform(0.5, 5.0), 1
        )
    if draw < 0.15:  # 不可能滿足：hard 會在 prepare 被拒，soft 會被 clamp
        return round(low - 2.0, 1) if operator == "<=" else round(high + 2.0, 1)
    return round(rng.uniform(low, high), 1)


def _objective_coefficient(rng: random.Random) -> float:
    if rng.random() < 0.5:
        return rng.choice(OBJECTIVE_COEFFICIENTS)
    return rng.uniform(-3.0, 3.0)


def _random_objective(
    rng: random.Random, variables: list[dict], quadratic_count: int
) -> tuple[list[dict], list[dict]]:
    names = [variable["name"] for variable in variables]
    linear = [
        lin(name, _objective_coefficient(rng)) for name in names if rng.random() < 0.7
    ]
    quadratic = []
    integers = [v["name"] for v in variables if v["type"] == "integer"]
    for _ in range(quadratic_count):
        if integers and rng.random() < 0.1:
            name = rng.choice(integers)
            quadratic.append(quad(name, name, _objective_coefficient(rng)))
        elif len(names) >= 2:
            first, second = rng.sample(names, 2)
            quadratic.append(quad(first, second, _objective_coefficient(rng)))
    return linear, quadratic


def small_random_problem(seed: int) -> OptimizationProblem:
    """小型隨機題：2–14 個變數、1–12 條限制，binary 與有界整數混合。"""
    rng = random.Random(seed)
    count = rng.randint(2, 14)
    variables = []
    for index in range(count):
        if rng.random() < 0.35:
            lower = rng.randint(-3, 1)
            variables.append(_integer(f"k{index}", lower, lower + rng.randint(1, 6)))
        else:
            variables.append(_binary(f"x{index}"))
    bounds = {variable["name"]: _bounds_of(variable) for variable in variables}
    names = list(bounds)

    constraints = []
    for index in range(rng.randint(1, 12)):
        size = rng.randint(1, min(count, 6))
        terms = [
            lin(name, rng.choice(CONSTRAINT_COEFFICIENTS))
            for name in rng.sample(names, size)
        ]
        if rng.random() < 0.1:  # 重複項：同一變數的係數累加
            terms.append(lin(terms[0]["variable"], rng.choice(CONSTRAINT_COEFFICIENTS)))
        operator = rng.choice(["==", "<=", ">="])
        low, high = _lhs_range(terms, bounds)
        if operator == "==":
            rhs = round(rng.uniform(low, high), 1)
        else:
            rhs = _inequality_rhs(rng, operator, low, high)
        if rng.random() < 0.5:
            constraints.append(hard(f"h{index}", operator, rhs, terms))
        else:
            constraints.append(
                soft(f"s{index}", operator, rhs, terms, rng.choice(SOFT_WEIGHTS))
            )
    linear, quadratic = _random_objective(rng, variables, rng.randint(0, 2 * count))
    return _problem(
        variables,
        constraints,
        linear=linear,
        quadratic=quadratic,
        direction=rng.choice(["minimize", "maximize"]),
        name=f"small_{seed}",
    )


def medium_problem(seed: int) -> OptimizationProblem:
    """中型題：30–60 個變數、每條限制 10–40 項，含一條 redundant 不等式。"""
    rng = random.Random(seed)
    count = rng.randint(30, 60)
    variables = []
    for index in range(count):
        if rng.random() < 0.3:
            lower = rng.randint(-2, 0)
            variables.append(_integer(f"k{index}", lower, lower + rng.randint(1, 4)))
        else:
            variables.append(_binary(f"x{index}"))
    bounds = {variable["name"]: _bounds_of(variable) for variable in variables}
    names = list(bounds)

    def coefficient() -> float:
        if rng.random() < 0.85:
            return rng.choice((1, 2, 3, -1, -2, 5))
        return rng.choice(CONSTRAINT_COEFFICIENTS)

    constraints = []
    for index in range(rng.randint(4, 8)):
        size = rng.randint(10, min(40, count))
        terms = [lin(name, coefficient()) for name in rng.sample(names, size)]
        operator = rng.choice(["==", "<=", ">="])
        low, high = _lhs_range(terms, bounds)
        rhs = round(low + rng.uniform(0.3, 0.7) * (high - low), 1)
        if index % 3 == 1:
            constraints.append(
                soft(f"s{index}", operator, rhs, terms, rng.choice(SOFT_WEIGHTS))
            )
        else:
            constraints.append(hard(f"h{index}", operator, rhs, terms))
    redundant_terms = [lin(name, coefficient()) for name in rng.sample(names, 12)]
    constraints.append(hard("always", "<=", 1e4, redundant_terms))
    linear, quadratic = _random_objective(rng, variables, rng.randint(count, 2 * count))
    return _problem(
        variables,
        constraints,
        linear=linear,
        quadratic=quadratic,
        direction=rng.choice(["minimize", "maximize"]),
        name=f"medium_{seed}",
    )


def cardinality_problem(seed: int) -> OptimizationProblem:
    """schema 1.2：hard ``<= 1``（pairwise）與其他 cardinality、linear 限制共用 binary。"""
    rng = random.Random(seed)
    count = rng.randint(16, 30) if seed % 2 == 0 else rng.randint(2, 15)
    binaries = [f"x{index}" for index in range(count)]
    variables = [_binary(name) for name in binaries]
    if rng.random() < 0.5:
        variables.append(_integer("k0", -1, 4))
    bounds = {variable["name"]: _bounds_of(variable) for variable in variables}

    def subset(minimum: int) -> list[str]:
        return rng.sample(binaries, rng.randint(minimum, count))

    cardinality = [
        {"id": "amo_all", "type": "hard", "variables": list(binaries), "operator": "<=", "rhs": 1}
        if seed % 4 < 2
        else {"id": "amo_some", "type": "hard", "variables": subset(2), "operator": "<=", "rhs": 1}
    ]
    for index in range(rng.randint(1, 4)):
        chosen = subset(1)
        kind = rng.choice(["amo", "exact", "least", "soft"])
        if kind == "amo" and len(chosen) >= 2:
            cardinality.append(
                {"id": f"amo{index}", "type": "hard", "variables": chosen, "operator": "<=", "rhs": 1}
            )
        elif kind == "exact":
            cardinality.append(
                {
                    "id": f"exact{index}",
                    "type": "hard",
                    "variables": chosen,
                    "operator": "==",
                    "rhs": rng.randint(0, len(chosen)),
                }
            )
        elif kind == "least":
            cardinality.append(
                {"id": f"least{index}", "type": "hard", "variables": chosen, "operator": ">=", "rhs": 1}
            )
        else:
            cardinality.append(
                {
                    "id": f"pref{index}",
                    "type": "soft",
                    "variables": chosen,
                    "operator": rng.choice(["==", "<=", ">="]),
                    "rhs": rng.randint(0, len(chosen)),
                    "weight": rng.choice(SOFT_WEIGHTS),
                }
            )

    constraints = []
    names = list(bounds)
    for index in range(rng.randint(1, 3)):
        terms = [
            lin(name, rng.choice(CONSTRAINT_COEFFICIENTS))
            for name in rng.sample(names, rng.randint(2, min(len(names), 8)))
        ]
        operator = rng.choice(["==", "<=", ">="])
        low, high = _lhs_range(terms, bounds)
        rhs = round(low + rng.uniform(0.2, 0.8) * (high - low), 1)
        if rng.random() < 0.5:
            constraints.append(hard(f"lin{index}", operator, rhs, terms))
        else:
            constraints.append(
                soft(f"lin{index}", operator, rhs, terms, rng.choice(SOFT_WEIGHTS))
            )
    linear, quadratic = _random_objective(rng, variables, rng.randint(0, count))
    return _problem(
        variables,
        constraints,
        linear=linear,
        quadratic=quadratic,
        direction=rng.choice(["minimize", "maximize"]),
        version="1.2",
        cardinality=cardinality,
        name=f"cardinality_{seed}",
    )


def _build_bank(
    generator: Callable[[int], OptimizationProblem], minimum: int, start: int
) -> tuple[list[tuple[int, OptimizationProblem]], int]:
    """依序產生直到有 ``minimum`` 題可編譯；回傳（題目，被拒題數）。"""
    bank: list[tuple[int, OptimizationProblem]] = []
    rejected = 0
    seed = start
    while len(bank) < minimum and seed < start + 10 * minimum:
        problem = generator(seed)
        try:
            BQMCompiler().prepare(problem)
        except CompilationError:
            rejected += 1
        else:
            bank.append((seed, problem))
        seed += 1
    return bank, rejected


@functools.cache
def small_bank():
    return _build_bank(small_random_problem, SMALL_MINIMUM, 0)


@functools.cache
def medium_bank():
    return _build_bank(medium_problem, MEDIUM_MINIMUM, 10_000)


@functools.cache
def cardinality_bank():
    return _build_bank(cardinality_problem, CARDINALITY_MINIMUM, 20_000)


# ---------------------------------------------------------------------------
# 手寫的 -0.0 與邊界題
# ---------------------------------------------------------------------------

_TINY = 1e-200


def _ge_hard() -> OptimizationProblem:
    """``>=`` hard：正規化後係數為負、slack 係數為正。"""
    return _problem(
        [_binary("a"), _binary("b"), _binary("c"), _integer("n", -1, 3)],
        [hard("floor", ">=", 2, [lin("a", 1), lin("b", 2), lin("c", 1), lin("n", 1)])],
        linear=[lin("a", -1), lin("b", 0.5), lin("n", 1 / 3)],
        quadratic=[quad("a", "b", 2)],
    )


def _tiny_hard() -> OptimizationProblem:
    """``1e-200`` 與 ``-1e-200`` 同在一條 hard 限制：pair 乘積下溢成 ``-0.0``。"""
    return _problem(
        [_binary("a"), _binary("b"), _binary("c")],
        [hard("tiny", "==", 0, [lin("a", _TINY), lin("b", -_TINY), lin("c", 1)])],
        linear=[lin("c", 1)],
    )


def _tiny_soft() -> OptimizationProblem:
    """同上，soft 版（weight 固定，不隨 hard penalty 改變）。"""
    return _problem(
        [_binary("a"), _binary("b"), _binary("c")],
        [soft("tiny", "==", 0, [lin("a", _TINY), lin("b", -_TINY), lin("c", 1)], 1.7)],
        linear=[lin("a", 1)],
    )


def _maximize_zero_quadratic() -> OptimizationProblem:
    """maximize 且目標式 quadratic 係數為 ``0.0``（取負後為 ``-0.0``）。"""
    return _problem(
        [_binary("a"), _binary("b"), _binary("c")],
        [hard("one", "==", 1, [lin("a", 1), lin("c", 1)])],
        linear=[lin("a", 2), lin("b", 1)],
        quadratic=[quad("a", "b", 0.0), quad("b", "c", 1.5)],
        direction="maximize",
    )


def _negative_zero_then_nonzero() -> OptimizationProblem:
    """同一對變數：第一條限制給 ``-0.0``，後面的限制給非零。"""
    return _problem(
        [_binary("a"), _binary("b"), _binary("c")],
        [
            hard("first", "==", 0, [lin("a", _TINY), lin("b", -_TINY)]),
            soft("second", "==", 1, [lin("a", 1), lin("b", 2), lin("c", 1)], 0.3),
            hard("third", "<=", 1, [lin("b", 1), lin("a", 1)]),
        ],
    )


def _negative_zero_only() -> OptimizationProblem:
    """同一對變數：每條限制都給 ``-0.0``。"""
    return _problem(
        [_binary("a"), _binary("b"), _binary("c")],
        [
            hard("first", "==", 0, [lin("a", _TINY), lin("b", -_TINY)]),
            soft("second", "==", 0, [lin("b", -_TINY), lin("a", _TINY)], 1 / 7),
            hard("third", "==", 0, [lin("a", -_TINY), lin("b", _TINY), lin("c", 0.5)]),
        ],
        linear=[lin("c", 1)],
    )


def _pairwise_with_tiny() -> OptimizationProblem:
    """pairwise 與下溢 ``-0.0`` 落在同一對變數上（schema 1.2）。"""
    return _problem(
        [_binary("a"), _binary("b"), _binary("c"), _binary("d")],
        [hard("tiny", "==", 0, [lin("a", _TINY), lin("b", -_TINY), lin("d", 1)])],
        linear=[lin("a", -1), lin("b", -1), lin("c", -1)],
        version="1.2",
        cardinality=[
            {"id": "amo", "type": "hard", "variables": ["a", "b", "c"], "operator": "<=", "rhs": 1},
            {"id": "two", "type": "soft", "variables": ["b", "c", "d"], "operator": "==", "rhs": 2, "weight": 0.3},
        ],
    )


def _only_redundant() -> OptimizationProblem:
    """只有 redundant 限制。"""
    return _problem(
        [_binary("a"), _binary("b"), _integer("n", 0, 3)],
        [
            hard("loose", "<=", 50, [lin("a", 1), lin("b", 2), lin("n", 3)]),
            soft("never", ">=", -50, [lin("a", 1), lin("n", 1)], 1.7),
        ],
        linear=[lin("a", 1), lin("n", -0.7)],
        quadratic=[quad("a", "b", 0.1)],
    )


def _no_quadratic() -> OptimizationProblem:
    """完全沒有 quadratic：0 個 interaction。"""
    return _problem(
        [_binary("a"), _binary("b"), _binary("c")],
        [
            hard("single", "==", 1, [lin("a", 1)]),
            soft("solo", "==", 0, [lin("b", 2.5)], 3),
            hard("loose", "<=", 10, [lin("a", 1), lin("c", 1)]),
        ],
        linear=[lin("a", 1), lin("b", -1), lin("c", 0.1)],
    )


def _zero_bias_interaction() -> OptimizationProblem:
    """目標式 quadratic 係數為 ``0.0``：bias 為零的 interaction 仍存在。"""
    return _problem(
        [_binary("a"), _binary("b"), _binary("c")],
        [hard("single", "==", 1, [lin("c", 1)])],
        linear=[lin("a", 1)],
        quadratic=[quad("a", "b", 0.0)],
    )


EDGE_CASES: dict[str, Callable[[], OptimizationProblem]] = {
    "ge_hard": _ge_hard,
    "tiny_hard": _tiny_hard,
    "tiny_soft": _tiny_soft,
    "maximize_zero_quadratic": _maximize_zero_quadratic,
    "negative_zero_then_nonzero": _negative_zero_then_nonzero,
    "negative_zero_only": _negative_zero_only,
    "pairwise_with_tiny": _pairwise_with_tiny,
    "only_redundant": _only_redundant,
    "no_quadratic": _no_quadratic,
    "zero_bias_interaction": _zero_bias_interaction,
}


def dense_problem() -> OptimizationProblem:
    """120 個整數變數（0..7）、4 條涵蓋全部變數的 hard ``<=``。"""
    rng = random.Random(424242)
    variables = [_integer(f"n{index}", 0, 7) for index in range(120)]
    names = [variable["name"] for variable in variables]
    constraints = [
        hard(f"cap{index}", "<=", 5, [lin(name, rng.randint(1, 3)) for name in names])
        for index in range(4)
    ]
    return _problem(
        variables,
        constraints,
        linear=[lin(name, rng.uniform(-3.0, 3.0)) for name in names],
        quadratic=[quad(*rng.sample(names, 2), rng.uniform(-1.0, 1.0)) for _ in range(60)],
        direction="maximize",
        name="dense",
    )


# ---------------------------------------------------------------------------
# 題庫大小與涵蓋
# ---------------------------------------------------------------------------


class TestBanks:
    def test_small_bank_size_and_coverage(self):
        bank, _ = small_bank()
        assert len(bank) >= SMALL_MINIMUM
        constraints = [c for _, p in bank for c in p.all_constraints()]
        assert any(c.type == "soft" for c in constraints)
        assert any(c.type == "hard" for c in constraints)
        assert {c.operator for c in constraints} == {"==", "<=", ">="}
        assert any(v.type == "integer" and v.lower_bound < 0 for _, p in bank for v in p.variables)
        traces = [
            t for _, p in bank for t in frozen_compile(p, 1.0).constraint_trace
        ]
        assert any(t.redundant for t in traces)
        assert any(t.generated_variables for t in traces)

    def test_medium_bank_size_and_coverage(self):
        bank, _ = medium_bank()
        assert len(bank) >= MEDIUM_MINIMUM
        sizes = [len(c.terms) for _, p in bank for c in p.constraints]
        assert min(sizes) < 16 <= max(sizes)
        assert any(
            t.redundant for _, p in bank for t in frozen_compile(p, 1.0).constraint_trace
        )
        assert any(c.type == "soft" for _, p in bank for c in p.constraints)

    def test_cardinality_bank_size_and_coverage(self):
        bank, _ = cardinality_bank()
        assert len(bank) >= CARDINALITY_MINIMUM
        lowered = [c for _, p in bank for c in p.all_constraints()[len(p.constraints) :]]
        pairwise = [
            c for c in lowered if c.type == "hard" and c.operator == "<=" and c.rhs == 1.0
        ]
        assert any(len(c.terms) >= 16 for c in pairwise)
        assert any(len(c.terms) < 16 for c in pairwise)
        assert any(c.type == "hard" and c.operator == "==" for c in lowered)
        assert any(c.type == "hard" and c.operator == ">=" for c in lowered)
        assert any(c.type == "soft" for c in lowered)
        # pairwise 的 pair 與 linear 限制的平方懲罰 pair 重疊
        assert any(
            {t.variable for t in amo.terms}
            & {t.variable for c in p.constraints for t in c.terms}
            for _, p in bank
            for amo in p.all_constraints()[len(p.constraints) :]
            if amo.type == "hard" and amo.operator == "<=" and amo.rhs == 1.0
        )

    def test_pairs_receive_repeated_contributions(self, monkeypatch):
        """題庫中確實有 interaction 數 < 各步驟 pair 貢獻總數的題目。"""
        contributions = [0]
        original = FrozenBiasAccumulator.add_quadratic

        def counting(self, u, v, bias):
            contributions[0] += 1
            original(self, u, v, bias)

        monkeypatch.setattr(FrozenBiasAccumulator, "add_quadratic", counting)
        repeated = 0
        for _, problem in small_bank()[0]:
            contributions[0] = 0
            result = frozen_compile(problem, 1.0)
            if result.bqm.num_interactions < contributions[0]:
                repeated += 1
        assert repeated > 0


# ---------------------------------------------------------------------------
# 與凍結版逐位元相同
# ---------------------------------------------------------------------------

SMALL_CHUNKS = 10
MEDIUM_CHUNKS = 5
CARDINALITY_CHUNKS = 4


class TestMatchesFrozen:
    @pytest.mark.parametrize("chunk", range(SMALL_CHUNKS))
    def test_small_random(self, chunk, recorded_calls):
        for seed, problem in small_bank()[0][chunk::SMALL_CHUNKS]:
            run_penalty_sequence(
                problem, PENALTY_SEQUENCE_WITH_ZEROS, f"small seed={seed}", recorded_calls
            )

    @pytest.mark.parametrize("chunk", range(MEDIUM_CHUNKS))
    def test_medium(self, chunk, recorded_calls):
        for seed, problem in medium_bank()[0][chunk::MEDIUM_CHUNKS]:
            run_penalty_sequence(
                problem, PENALTY_SEQUENCE, f"medium seed={seed}", recorded_calls
            )

    @pytest.mark.parametrize("chunk", range(CARDINALITY_CHUNKS))
    def test_cardinality(self, chunk, recorded_calls):
        for seed, problem in cardinality_bank()[0][chunk::CARDINALITY_CHUNKS]:
            run_penalty_sequence(
                problem, PENALTY_SEQUENCE_WITH_ZEROS, f"cardinality seed={seed}", recorded_calls
            )

    @pytest.mark.parametrize("case", sorted(EDGE_CASES))
    def test_edge_case(self, case, recorded_calls):
        run_penalty_sequence(
            EDGE_CASES[case](), PENALTY_SEQUENCE_WITH_ZEROS, f"edge {case}", recorded_calls
        )

    def test_dense(self, recorded_calls):
        problem = dense_problem()
        started = time.perf_counter()
        results = run_penalty_sequence(problem, PENALTY_SEQUENCE, "dense", recorded_calls)
        elapsed = time.perf_counter() - started
        assert 360 <= results[0].bqm.num_variables <= 400
        assert results[0].bqm.num_interactions > 60_000
        # 寬鬆上限，只為攔下數量級的退化（機器忙碌時仍應遠低於此）。
        assert elapsed < 120.0

    def test_from_scratch_compile(self, recorded_calls):
        """``BQMCompiler().compile``（從頭編譯）也與凍結版相同。"""
        problems = [
            *(p for _, p in small_bank()[0][::15]),
            *(p for _, p in medium_bank()[0][::6]),
            *(p for _, p in cardinality_bank()[0][::8]),
            *(build() for build in EDGE_CASES.values()),
        ]
        for problem in problems:
            for penalty in (0.31, 7.77e5, -0.0):
                recorded_calls.clear()
                compiled = BQMCompiler().compile(problem, penalty)
                assert len(recorded_calls) == 1
                try:
                    assert_matches_frozen(
                        compiled, recorded_calls[0], frozen_compile(problem, penalty)
                    )
                except AssertionError as exc:
                    raise AssertionError(
                        f"{problem.name} hard_penalty={penalty!r}: {exc}"
                    ) from exc


class TestEdgeCaseProperties:
    """確認邊界題真的測到它們要測的東西。"""

    def test_negative_zero_reaches_the_bias_array(self):
        for case in ("tiny_hard", "tiny_soft", "negative_zero_only"):
            result = frozen_compile(EDGE_CASES[case](), 0.31)
            assert has_negative_zero(result.vectors[4]), case
        assert has_negative_zero(frozen_compile(_ge_hard(), -0.0).vectors[4])

    def test_shapes(self):
        assert all(t.redundant for t in frozen_compile(_only_redundant(), 1.0).constraint_trace)
        assert frozen_compile(_no_quadratic(), 1.0).bqm.num_interactions == 0
        result = frozen_compile(_zero_bias_interaction(), 1.0)
        assert result.bqm.num_interactions == 1
        assert result.bqm.get_quadratic("a", "b") == 0.0


# ---------------------------------------------------------------------------
# 自我交互與比對工具的自我檢查
# ---------------------------------------------------------------------------


def test_self_interaction_is_rejected_by_both():
    messages = []
    for accumulator in (FrozenBiasAccumulator(), _BiasAccumulator()):
        accumulator.add_variable("a")
        with pytest.raises(ValueError) as caught:
            accumulator.add_quadratic("a", "a", 1.0)
        messages.append(str(caught.value))
    assert messages == ["'a' cannot have an interaction with itself"] * 2


class TestComparatorsCatchDifferences:
    @staticmethod
    def _recorded_and_frozen(problem, penalty, calls):
        calls.clear()
        compiled = BQMCompiler().compile(problem, penalty)
        recorded = calls[0]
        frozen = frozen_compile(problem, penalty)
        assert_matches_frozen(compiled, recorded, frozen)
        return compiled, recorded, frozen

    def test_one_ulp_in_a_bias(self, recorded_calls):
        _, recorded, frozen = self._recorded_and_frozen(_ge_hard(), 0.31, recorded_calls)
        order, linear, row, col, bias, offset = frozen.vectors
        nudged = bias.copy()
        nudged[0] = np.nextafter(nudged[0], np.inf)
        with pytest.raises(AssertionError):
            assert_same_vectors(recorded, (order, linear, row, col, nudged, offset))
        nudged_linear = linear.copy()
        nudged_linear[0] = np.nextafter(nudged_linear[0], -np.inf)
        with pytest.raises(AssertionError):
            assert_same_vectors(recorded, (order, nudged_linear, row, col, bias, offset))
        with pytest.raises(AssertionError):
            assert_same_vectors(
                recorded,
                (order, linear, row, col, bias, float(np.nextafter(offset, np.inf))),
            )

    def test_one_ulp_in_the_model(self, recorded_calls):
        compiled, _, frozen = self._recorded_and_frozen(_ge_hard(), 0.31, recorded_calls)
        other = frozen.bqm.copy()
        u, v = next(iter(other.quadratic))
        other.set_quadratic(u, v, float(np.nextafter(other.get_quadratic(u, v), np.inf)))
        with pytest.raises(AssertionError):
            assert_same_bqm(compiled.model, other)

    def test_negative_zero_versus_zero(self, recorded_calls):
        _, recorded, frozen = self._recorded_and_frozen(_tiny_hard(), 0.31, recorded_calls)
        order, linear, row, col, bias, offset = frozen.vectors
        assert has_negative_zero(bias)
        flipped = np.where(np.signbit(bias) & (bias == 0), 0.0, bias)
        assert not has_negative_zero(flipped)
        with pytest.raises(AssertionError):
            assert_same_vectors(recorded, (order, linear, row, col, flipped, offset))

    def test_swapped_interaction_order(self, recorded_calls):
        _, recorded, frozen = self._recorded_and_frozen(_ge_hard(), 0.31, recorded_calls)
        order, linear, row, col, bias, offset = frozen.vectors
        assert len(bias) >= 2
        swap = np.arange(len(bias))
        swap[[0, 1]] = swap[[1, 0]]
        with pytest.raises(AssertionError):
            assert_same_vectors(
                recorded, (order, linear, row[swap], col[swap], bias[swap], offset)
            )


# ---------------------------------------------------------------------------
# 強迫走向量化路徑與多次合併
# ---------------------------------------------------------------------------

# (``_BLOCK_MIN_TERMS``, ``_MERGE_FLOOR``)：預設值下，小題永遠走逐筆路徑且只
# 合併一次。把門檻壓低讓每條限制都走區塊路徑，把合併下限壓低讓每條限制後
# 都合併；極大的門檻則讓全部限制走逐筆路徑但仍多次合併。
FORCED_PATHS = [(2, 1 << 16), (2, 1), (2, 7), (5, 40), (1 << 30, 3)]


@pytest.fixture(params=FORCED_PATHS, ids=lambda p: f"block{p[0]}-floor{p[1]}")
def forced_path(request, monkeypatch):
    block_min_terms, merge_floor = request.param
    monkeypatch.setattr(bqm_module, "_BLOCK_MIN_TERMS", block_min_terms)
    monkeypatch.setattr(bqm_module, "_MERGE_FLOOR", merge_floor)
    return request.param


class TestForcedPathsMatchFrozen:
    def test_small_random(self, forced_path, recorded_calls):
        for seed, problem in small_bank()[0][::3]:
            run_penalty_sequence(
                problem, PENALTY_SEQUENCE_WITH_ZEROS, f"small seed={seed}", recorded_calls
            )

    def test_medium(self, forced_path, recorded_calls):
        for seed, problem in medium_bank()[0][::3]:
            run_penalty_sequence(
                problem, PENALTY_SEQUENCE, f"medium seed={seed}", recorded_calls
            )

    def test_cardinality(self, forced_path, recorded_calls):
        for seed, problem in cardinality_bank()[0]:
            run_penalty_sequence(
                problem, PENALTY_SEQUENCE_WITH_ZEROS, f"cardinality seed={seed}", recorded_calls
            )

    @pytest.mark.parametrize("case", sorted(EDGE_CASES))
    def test_edge_case(self, case, forced_path, recorded_calls):
        run_penalty_sequence(
            EDGE_CASES[case](), PENALTY_SEQUENCE_WITH_ZEROS, f"edge {case}", recorded_calls
        )

    def test_overflow_raises_without_a_numpy_warning(self, forced_path):
        """區塊路徑的溢位與逐筆路徑一樣不出警告，交給有限性檢查回報。"""
        problem = _ge_hard()
        prepared = BQMCompiler().prepare(problem)
        with pytest.raises(NonFiniteModelError):
            prepared.compile(1.7e308)
        compiled = prepared.compile(2.48)
        assert_same_bqm(compiled.model, frozen_compile(problem, 2.48).bqm)


def test_default_thresholds():
    """預設門檻：題庫的涵蓋 assert（16 的兩側）是照這個值寫的。"""
    assert bqm_module._BLOCK_MIN_TERMS == 16
    assert bqm_module._MERGE_FLOOR == 1 << 16
    assert bqm_module._MERGE_FACTOR == 2


# ---------------------------------------------------------------------------
# 累加器本身：逐筆與區塊貢獻交錯、任意時點合併
# ---------------------------------------------------------------------------

# 浮點加法不滿足結合律的值，加上正負零：合併若先把待處理的貢獻互相加總、
# 或從 0.0 起加，位元就會不同。
ACCUMULATOR_VALUES = (0.1, 0.2, 0.3, 1 / 3, -0.7, 1e16, -1e16, 1.0, -0.0, 0.0, 7.3e-3)


class TestAccumulatorAgainstFrozen:
    @pytest.mark.parametrize("seed", range(40))
    def test_interleaved_scalar_and_block_contributions(self, seed):
        rng = random.Random(seed)
        names = [f"v{index}" for index in range(rng.randint(2, 9))]
        production = _BiasAccumulator()
        frozen = FrozenBiasAccumulator()
        for name in names:
            production.add_variable(name)
            frozen.add_variable(name)
        for _ in range(rng.randint(1, 25)):
            action = rng.random()
            if action < 0.4:
                for _ in range(rng.randint(1, 6)):
                    u, v = rng.sample(names, 2)
                    bias = rng.choice(ACCUMULATOR_VALUES)
                    production.add_quadratic(u, v, bias)
                    frozen.add_quadratic(u, v, bias)
            elif action < 0.8:
                pairs = [rng.sample(names, 2) for _ in range(rng.randint(1, 12))]
                biases = [rng.choice(ACCUMULATOR_VALUES) for _ in pairs]
                production.add_quadratic_block(
                    production.indices(u for u, _ in pairs),
                    production.indices(v for _, v in pairs),
                    np.array(biases, dtype=np.float64),
                )
                for (u, v), bias in zip(pairs, biases, strict=True):
                    frozen.add_quadratic(u, v, bias)
            elif action < 0.9:
                production.merge()
            else:
                # 複本之後各自累加，互不影響（PreparedBQM.base 的用法）。
                clone = production.copy()
                u, v = rng.sample(names, 2)
                clone.add_quadratic(u, v, 123.456)
                clone.merge()
        got = production.to_bqm().to_numpy_vectors(return_labels=True)
        assert production._keys.dtype == np.int64
        rows = production._keys >> 32
        cols = production._keys & ((1 << 32) - 1)
        _, _, want_row, want_col, want_bias, _ = frozen.vectors()
        assert rows.tobytes() == want_row.tobytes()
        assert cols.tobytes() == want_col.tobytes()
        assert production._biases.tobytes() == want_bias.tobytes()
        assert_same_bqm(production.to_bqm(), frozen.to_bqm())
        assert len(got[1][2]) == len(want_bias)

    def test_all_negative_zero_entry_survives_several_merges(self):
        production = _BiasAccumulator()
        for name in ("a", "b", "c"):
            production.add_variable(name)
        production.add_quadratic("a", "b", -0.0)
        production.merge()
        production.add_quadratic("b", "a", -0.0)
        production.add_quadratic("a", "c", -0.0)
        production.add_quadratic("a", "c", 0.0)
        production.merge()
        production.add_quadratic_block(
            production.indices(["b"]), production.indices(["a"]), np.array([-0.0])
        )
        production.merge()
        assert production._biases.tobytes() == np.array([-0.0, 0.0]).tobytes()

    def test_empty_block_adds_nothing(self):
        production = _BiasAccumulator()
        for name in ("a", "b"):
            production.add_variable(name)
        empty = np.empty(0, dtype=np.int64)
        production.add_quadratic_block(empty, empty, np.empty(0, dtype=np.float64))
        production.merge()
        assert production.to_bqm().num_interactions == 0
        production.add_quadratic("a", "b", 0.3)
        production.add_quadratic_block(empty, empty, np.empty(0, dtype=np.float64))
        production.add_quadratic("b", "a", 0.1)
        assert production.to_bqm().get_quadratic("a", "b") == 0.3 + 0.1

    def test_block_self_interaction_is_rejected_like_the_scalar_path(self):
        names = tuple(f"x{index}" for index in range(20))
        duplicated = (*names[:7], "x3", *names[7:])
        messages = []
        for threshold in (2, 1 << 30):
            model = _BiasAccumulator()
            for name in names:
                model.add_variable(name)
            original = bqm_module._BLOCK_MIN_TERMS
            bqm_module._BLOCK_MIN_TERMS = threshold
            try:
                with pytest.raises(ValueError) as caught:
                    bqm_module._add_pairwise(model, duplicated, 1.0)
            finally:
                bqm_module._BLOCK_MIN_TERMS = original
            messages.append(str(caught.value))
        assert messages == ["'x3' cannot have an interaction with itself"] * 2

    def test_waiting_contributions_stay_bounded(self, monkeypatch):
        """限制再多，待合併的貢獻也不超過「上限 + 單一限制的 pair 數」。"""
        monkeypatch.setattr(bqm_module, "_MERGE_FLOOR", 64)
        problem = dense_problem()
        prepared = BQMCompiler().prepare(problem)
        widest = max(len(step.coefficients) for step in prepared.steps)
        widest_pairs = widest * (widest - 1) // 2
        peaks = []
        original = _BiasAccumulator.merge_when_due

        def watching(self):
            waiting = self._block_size + len(self._scalar_keys)
            settled = len(self._keys)
            peaks.append((waiting, settled))
            original(self)
            assert self._block_size + len(self._scalar_keys) < max(
                64, bqm_module._MERGE_FACTOR * len(self._keys)
            )

        monkeypatch.setattr(_BiasAccumulator, "merge_when_due", watching)
        compiled = prepared.compile(3.3)
        assert len(peaks) == len(prepared.steps)
        for waiting, settled in peaks:
            assert waiting < max(64, bqm_module._MERGE_FACTOR * settled) + widest_pairs + 1
            assert waiting <= bqm_module._MERGE_FACTOR * compiled.num_interactions + widest_pairs


def test_changing_a_compiled_model_leaves_the_prepared_base_alone(recorded_calls):
    """只有 redundant 限制時，編譯結果與 base 共用已結算陣列；dimod 必須是複製。"""
    problem = _only_redundant()
    prepared = BQMCompiler().prepare(problem)
    first = prepared.compile(1.0)
    u, v = next(iter(first.model.quadratic))
    first.model.set_quadratic(u, v, 99.0)
    first.model.add_linear(u, 5.0)
    run_penalty_sequence(problem, PENALTY_SEQUENCE, "only_redundant", recorded_calls)
    recorded_calls.clear()
    again = prepared.compile(1.0)
    assert_matches_frozen(again, recorded_calls[0], frozen_compile(problem, 1.0))
