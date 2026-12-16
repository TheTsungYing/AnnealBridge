"""The type guard on every public entry point that accepts a problem
(src/annealbridge/models/problem.py ``require_problem``).

``OptimizationService.validate`` / ``recommend`` / ``solve`` and
``validate_problem`` / ``validate_problem_full`` / ``expand_problem`` take an
:class:`OptimizationProblem`. Anything else -- typically the raw ``dict`` a
document was parsed into -- is a programming error in the caller: it raises
``TypeError`` naming the entry point, the type received and the fix, before
any work starts, instead of an ``AttributeError`` from deep inside. The
contract is not widened: a ``dict`` is refused, never coerced.
"""

import json
import time
from collections.abc import Callable

import pytest

from annealbridge.models import OptimizationProblem
from annealbridge.orchestration import ExecutionPolicy, OptimizationService
from annealbridge.validation import (
    expand_problem,
    validate_problem,
    validate_problem_full,
)
from tests.conftest import EXAMPLES_DIR


def _knapsack_payload() -> dict:
    return json.loads((EXAMPLES_DIR / "knapsack.json").read_text(encoding="utf-8"))


ENTRY_POINTS: dict[str, Callable[[object], object]] = {
    "OptimizationService.validate()": lambda p: OptimizationService().validate(p),
    "OptimizationService.recommend()": lambda p: OptimizationService().recommend(p),
    "OptimizationService.solve()": lambda p: OptimizationService().solve(p),
    "validate_problem()": validate_problem,
    "validate_problem_full()": validate_problem_full,
    "expand_problem()": expand_problem,
}

WRONG_INPUTS: dict[str, Callable[[], object]] = {
    "empty_dict": dict,
    "valid_problem_dict": _knapsack_payload,
    "none": lambda: None,
    "str": lambda: "text",
    "list": lambda: [1],
}


def _message(caller: str, type_name: str) -> str:
    return (
        f"{caller} expects an OptimizationProblem, got {type_name}; "
        "build one with OptimizationProblem.model_validate(data)"
    )


@pytest.mark.parametrize("caller", sorted(ENTRY_POINTS))
@pytest.mark.parametrize("label", sorted(WRONG_INPUTS))
def test_non_problem_raises_type_error(caller: str, label: str) -> None:
    wrong = WRONG_INPUTS[label]()
    with pytest.raises(TypeError) as excinfo:
        ENTRY_POINTS[caller](wrong)
    assert str(excinfo.value) == _message(caller, type(wrong).__name__)


def test_none_is_reported_as_nonetype() -> None:
    with pytest.raises(TypeError) as excinfo:
        validate_problem(None)
    assert str(excinfo.value) == _message("validate_problem()", "NoneType")


class _RecordingClock:
    def __init__(self) -> None:
        self.calls = 0

    def __call__(self) -> float:
        self.calls += 1
        return time.perf_counter()


def test_solve_raises_before_reading_the_clock_or_taking_a_slot() -> None:
    clock = _RecordingClock()
    service = OptimizationService(
        policy=ExecutionPolicy(max_concurrent_solves=1), clock=clock
    )
    for _ in range(3):
        with pytest.raises(TypeError):
            service.solve(_knapsack_payload())
    assert clock.calls == 0

    # The only concurrency slot is still free: a real solve goes through.
    result = service.solve(OptimizationProblem.model_validate(_knapsack_payload()))
    assert result.status == "success"
    assert clock.calls > 0


@pytest.mark.parametrize("caller", sorted(ENTRY_POINTS))
def test_the_suggested_fix_works(caller: str) -> None:
    problem = OptimizationProblem.model_validate(_knapsack_payload())
    ENTRY_POINTS[caller](problem)


class _ProblemSubclass(OptimizationProblem):
    pass


@pytest.mark.parametrize("caller", sorted(ENTRY_POINTS))
def test_subclass_instances_pass(caller: str) -> None:
    problem = _ProblemSubclass.model_validate(_knapsack_payload())
    ENTRY_POINTS[caller](problem)


@pytest.mark.parametrize("caller", sorted(ENTRY_POINTS))
def test_model_construct_instances_pass(caller: str) -> None:
    validated = OptimizationProblem.model_validate(_knapsack_payload())
    problem = OptimizationProblem.model_construct(
        **{name: getattr(validated, name) for name in OptimizationProblem.model_fields},
        _fields_set=validated.model_fields_set,
    )
    assert type(problem) is OptimizationProblem
    ENTRY_POINTS[caller](problem)


def test_solve_on_a_valid_problem_is_unchanged() -> None:
    problem = OptimizationProblem.model_validate(_knapsack_payload())
    result = OptimizationService().solve(problem)
    assert result.status == "success"
    assert result.solutions
    assert result.errors == []
