"""The presentation transform applied to the schemas tools/list publishes.

Unit-level guards for ``tool_surface``: a description may get shorter, never
different, and nothing that decides which documents a schema accepts may
move. The end-to-end guards (through a real MCP client, against the schemas
the SDK derives) are in ``test_schema_error_contract.py``.
"""

import copy

import pytest

from annealbridge.interfaces.mcp.tool_surface import (
    first_sentence,
    published_input_schema,
    published_output_schema,
)
from annealbridge.models import OptimizationProblem, SolveResult


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Inclusive lower bound. Required for integers.", "Inclusive lower bound."),
        # Whitespace, line breaks included, is collapsed before the cut.
        ("One  sentence\n    here. And another.", "One sentence here."),
        ("No full stop at all", "No full stop at all"),
        ("Ends with one.", "Ends with one."),
        ("", ""),
        # Abbreviations with inner stops do not end a sentence.
        (
            'A family reference, e.g. "x[i,p]". More text.',
            'A family reference, e.g. "x[i,p]".',
        ),
        ("No stop after e.g. this", "No stop after e.g. this"),
        ("Use a set, i.e. a list. Then more.", "Use a set, i.e. a list."),
        ("Seeds, limits, etc. are checked. Later text.", "Seeds, limits, etc. are checked."),
        ("Exact vs. heuristic backends. Later text.", "Exact vs. heuristic backends."),
        # A stop after a digit is left alone: a version or a count.
        (
            'Needs "version" 1.3. Each version accepts more. Third.',
            'Needs "version" 1.3. Each version accepts more.',
        ),
        # A stop inside a dotted name is not followed by whitespace.
        (
            "Write it as problem.solver.backend. Nothing else.",
            "Write it as problem.solver.backend.",
        ),
        # The next sentence may open with a lowercase field name.
        ("The verdict. success: a solution was found.", "The verdict."),
        ("Ends in a bracket (like this). Next.", "Ends in a bracket (like this)."),
    ],
)
def test_first_sentence(text, expected):
    assert first_sentence(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "Plain. Two.",
        "  leading and trailing  ",
        "tabs\tand\nnewlines. Next",
        "x" * 300,
    ],
)
def test_first_sentence_is_a_prefix_of_the_collapsed_text(text):
    assert " ".join(text.split()).startswith(first_sentence(text))


SCHEMA = {
    "type": "object",
    "title": "exampleArguments",
    "properties": {
        "problem": {
            "$ref": "#/$defs/Problem",
            "title": "Problem",
            "description": "The document. Kept whole at the top level.",
        },
        # A parameter that happens to be called "title" or "description" is
        # a name, not a keyword.
        "title": {"type": "string", "title": "Title", "description": "A. B."},
        "description": {"type": "string", "default": "x. y."},
    },
    "required": ["problem"],
    "$defs": {
        "Problem": {
            "type": "object",
            "title": "Problem",
            "description": "A problem. With detail.",
            "additionalProperties": False,
            "properties": {
                "name": {
                    "type": "string",
                    "title": "Name",
                    "description": "The name. Echoed in results.",
                    "minLength": 1,
                },
                "bound": {
                    "anyOf": [
                        {"type": "integer", "description": "An int. Really."},
                        {"type": "null"},
                    ],
                    "default": None,
                    "title": "Bound",
                },
                "options": {
                    "type": "array",
                    "items": {"type": "object", "description": "One. Two."},
                    # Data, not schema: an object default with schema-like
                    # keys must come through untouched.
                    "default": {"title": "t", "description": "Kept. Whole."},
                    "enum": [{"description": "Also kept. Whole."}],
                    "examples": [{"title": "kept"}],
                },
            },
            "required": ["name"],
        }
    },
}


def test_published_input_schema_keeps_parameter_descriptions_and_cuts_defs():
    original = copy.deepcopy(SCHEMA)

    published = published_input_schema(SCHEMA)

    # A copy: the source schema is never edited in place.
    assert SCHEMA == original
    assert published["additionalProperties"] is False
    assert published["title"] == "exampleArguments"
    assert published["required"] == ["problem"]
    top = published["properties"]
    assert top["problem"] == {
        "$ref": "#/$defs/Problem",
        "description": "The document. Kept whole at the top level.",
    }
    assert top["title"] == {"type": "string", "description": "A. B."}
    assert top["description"] == {"type": "string", "default": "x. y."}

    problem = published["$defs"]["Problem"]
    # The model keeps its title; only a property's generated one goes.
    assert problem["title"] == "Problem"
    assert problem["description"] == "A problem."
    assert problem["additionalProperties"] is False
    assert problem["required"] == ["name"]
    assert problem["properties"]["name"] == {
        "type": "string",
        "description": "The name.",
        "minLength": 1,
    }
    assert problem["properties"]["bound"] == {
        "anyOf": [{"type": "integer", "description": "An int."}, {"type": "null"}],
        "default": None,
    }
    options = problem["properties"]["options"]
    assert options["items"] == {"type": "object", "description": "One."}
    assert options["default"] == {"title": "t", "description": "Kept. Whole."}
    assert options["enum"] == [{"description": "Also kept. Whole."}]
    assert options["examples"] == [{"title": "kept"}]


def test_published_output_schema_cuts_every_description():
    published = published_output_schema(SCHEMA)

    assert "additionalProperties" not in published
    assert published["properties"]["problem"]["description"] == "The document."
    assert published["properties"]["title"]["description"] == "A."
    assert published["$defs"]["Problem"]["description"] == "A problem."


def test_the_models_own_schemas_are_not_touched():
    """The full text stays available: export-schema, annealbridge://schema
    and include_schema read the model's schema, which the transform copies."""
    before = OptimizationProblem.model_json_schema()
    published_input_schema(before)
    published_output_schema(SolveResult.model_json_schema())

    assert OptimizationProblem.model_json_schema() == before
    lower_bound = before["$defs"]["Variable"]["properties"]["lower_bound"]
    assert lower_bound["title"] == "Lower Bound"
    assert len(lower_bound["description"]) > len(
        first_sentence(lower_bound["description"])
    )
