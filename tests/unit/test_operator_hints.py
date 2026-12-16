"""The rewrite hints for a comparison operator the IR does not have
(models/operators.py).

``<``, ``>``, ``!=`` and ``=`` are the symbols a person or a language model
writes first. Each is refused with pydantic's usual opening sentence followed
by a fixed hint chosen by the symbol, at every place an operator appears
(linear and cardinality constraints, and their templates). Any other value
keeps pydantic's plain message, no message echoes the submitted value, and
the published JSON Schema is unchanged.
"""

import copy
import json
import time
from typing import get_args

import pytest
from pydantic import ValidationError

from annealbridge.interfaces.capabilities import build_capabilities
from annealbridge.interfaces.problem_input import invalid_solve_result, parse_problem
from annealbridge.models import Constraint, OptimizationProblem, SolveError
from annealbridge.orchestration import ExecutionPolicy
from annealbridge.solvers import SolverRegistry

ALLOWED = "Input should be '==', '<=' or '>='"

# Written out in full rather than read from the module, so a change to any of
# them is a deliberate change to this test.
HINTS: dict[str, str] = {
    "<": (
        "Input should be '==', '<=' or '>='; there is no strict '<': every "
        "variable takes integer values and an inequality needs integer "
        "coefficients and rhs, so lhs < n is the same as lhs <= n - 1 "
        "(for example, < 10 becomes <= 9)"
    ),
    ">": (
        "Input should be '==', '<=' or '>='; there is no strict '>': every "
        "variable takes integer values and an inequality needs integer "
        "coefficients and rhs, so lhs > n is the same as lhs >= n + 1 "
        "(for example, > 3 becomes >= 4)"
    ),
    "!=": (
        "Input should be '==', '<=' or '>='; there is no '!=' and no single "
        "constraint replaces it: lhs != n means lhs <= n - 1 or lhs >= n + 1, "
        "an either-or that one linear constraint cannot express; model it "
        "with an extra binary variable that selects the side, or restate the "
        "requirement"
    ),
    "=": "Input should be '==', '<=' or '>='; write equality as '=='",
}

# Every list whose entries carry an ``operator`` field.
LOCATIONS = (
    "constraints",
    "cardinality_constraints",
    "constraint_templates",
    "cardinality_constraint_templates",
)

# Values that are neither allowed nor one of the four hinted symbols.
OTHER_INVALID = ("=<", "=>", "≤", "<>", 5, ["<"], None, "SECRET_SENTINEL_123")


def _document() -> dict:
    """The smallest 1.3 document with one entry in each of ``LOCATIONS``."""
    return {
        "version": "1.3",
        "name": "operators",
        "index_sets": [{"name": "item", "elements": ["a", "b"]}],
        "variable_families": [{"name": "pick", "indices": ["item"], "type": "binary"}],
        "variables": [
            {"name": "x", "type": "binary"},
            {"name": "y", "type": "binary"},
        ],
        "objective": {
            "direction": "maximize",
            "linear_terms": [{"variable": "x", "coefficient": 1}],
        },
        "constraints": [
            {
                "id": "linear",
                "type": "hard",
                "terms": [{"variable": "x", "coefficient": 1}],
                "operator": "<=",
                "rhs": 1,
            }
        ],
        "cardinality_constraints": [
            {
                "id": "count",
                "type": "hard",
                "variables": ["x", "y"],
                "operator": "<=",
                "rhs": 1,
            }
        ],
        "constraint_templates": [
            {
                "id": "linear_template",
                "type": "hard",
                "terms": [
                    {
                        "for_each": ["i in item"],
                        "coefficient": 1,
                        "variable": "pick[i]",
                    }
                ],
                "operator": "<=",
                "rhs": 1,
            }
        ],
        "cardinality_constraint_templates": [
            {
                "id": "count_template",
                "type": "hard",
                "variables": [{"for_each": ["i in item"], "variable": "pick[i]"}],
                "operator": "<=",
                "rhs": 1,
            }
        ],
    }


def _with_operator(location: str, operator: object) -> dict:
    document = _document()
    document[location][0]["operator"] = operator
    return document


def _errors(document: dict) -> list[SolveError]:
    parsed = parse_problem(document)
    assert isinstance(parsed, list), parsed
    return parsed


def test_the_base_document_is_valid():
    assert isinstance(parse_problem(_document()), OptimizationProblem)


class TestHintedSymbols:
    @pytest.mark.parametrize("location", LOCATIONS)
    @pytest.mark.parametrize("symbol", list(HINTS))
    def test_each_symbol_gets_its_fixed_hint_everywhere(self, location, symbol):
        (error,) = _errors(_with_operator(location, symbol))

        assert error.code == "INVALID_FIELD_VALUE"
        assert error.path == f"{location}[0].operator"
        assert error.message == HINTS[symbol]

    @pytest.mark.parametrize("symbol", list(HINTS))
    def test_the_solve_result_message_is_the_hint(self, symbol):
        errors = _errors(_with_operator("constraints", symbol))

        result = invalid_solve_result(errors, time.perf_counter())

        assert result.status == "invalid_problem"
        assert result.message == HINTS[symbol]


class TestOtherInvalidValues:
    @pytest.mark.parametrize("location", LOCATIONS)
    @pytest.mark.parametrize("value", OTHER_INVALID, ids=repr)
    def test_any_other_value_keeps_the_plain_message(self, location, value):
        (error,) = _errors(_with_operator(location, value))

        assert error.code == "INVALID_FIELD_VALUE"
        assert error.path == f"{location}[0].operator"
        assert error.message == ALLOWED

    @pytest.mark.parametrize(
        "value",
        [value for value in OTHER_INVALID if isinstance(value, str | list)],
        ids=repr,
    )
    def test_the_value_is_not_echoed(self, value):
        errors = _errors(_with_operator("constraints", value))
        result = invalid_solve_result(errors, time.perf_counter())

        serialised = json.dumps(
            [error.model_dump(mode="json") for error in errors], ensure_ascii=False
        )
        result_json = result.model_dump_json()
        needle = value if isinstance(value, str) else json.dumps(value)
        for text in (serialised, result_json, json.dumps(json.loads(result_json))):
            assert needle not in text


class TestAllowedSymbols:
    @pytest.mark.parametrize("location", LOCATIONS)
    @pytest.mark.parametrize("symbol", ["==", "<=", ">="])
    def test_each_allowed_symbol_passes(self, location, symbol):
        assert isinstance(
            parse_problem(_with_operator(location, symbol)), OptimizationProblem
        )


class TestPythonApi:
    @pytest.mark.parametrize("location", LOCATIONS)
    def test_model_validate_raises_the_custom_error(self, location):
        with pytest.raises(ValidationError) as excinfo:
            OptimizationProblem.model_validate(_with_operator(location, "<"))

        (error,) = excinfo.value.errors()
        assert error["type"] == "unsupported_operator"
        assert error["msg"] == HINTS["<"]
        assert error["msg"].startswith(f"{ALLOWED}; ")
        assert "Value error" not in error["msg"]

    def test_an_unhinted_value_keeps_the_literal_error(self):
        with pytest.raises(ValidationError) as excinfo:
            OptimizationProblem.model_validate(_with_operator("constraints", "=<"))

        (error,) = excinfo.value.errors()
        assert error["type"] == "literal_error"
        assert error["msg"] == ALLOWED


class TestSchemaUnchanged:
    @pytest.mark.parametrize(
        "model",
        [
            "Constraint",
            "CardinalityConstraint",
            "ConstraintTemplate",
            "CardinalityConstraintTemplate",
        ],
    )
    def test_the_operator_property_is_the_plain_enum(self, model):
        schema = OptimizationProblem.model_json_schema()

        operator = schema["$defs"][model]["properties"]["operator"]

        assert operator["enum"] == ["==", "<=", ">="]
        assert operator["type"] == "string"

    def test_the_annotation_still_yields_the_three_symbols(self):
        # interfaces/capabilities.py lists the operators from this.
        annotation = Constraint.model_fields["operator"].annotation
        assert get_args(annotation) == ("==", "<=", ">=")

    def test_capabilities_list_the_three_symbols(self):
        capabilities = build_capabilities(
            SolverRegistry.default(), ExecutionPolicy(), include_schema=False
        )

        assert capabilities.supported_constraint_operators == ["==", "<=", ">="]

    def test_the_document_is_not_modified(self):
        document = _with_operator("constraints", "<")
        before = copy.deepcopy(document)

        parse_problem(document)

        assert document == before
