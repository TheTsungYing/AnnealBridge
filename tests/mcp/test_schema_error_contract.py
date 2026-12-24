"""Contract guards for schema errors over MCP (roadmap batch 5, part B).

A problem document that does not fit the schema is parsed inside the tool
(``interfaces/problem_input.py``) instead of by the SDK, so it comes back in
the same shape as a semantic error. Three things must hold for that to be a
pure improvement:

* the model an AI writes against does not move: the ``input_schema``
  ``solve_optimization`` publishes is, structurally, what the bare
  ``problem: OptimizationProblem`` annotation (beside the optional
  ``detail``) publishes — every type, enum,
  bound, default, ``required`` and ``additionalProperties: false`` — and
  differs only in presentation (``tool_surface``): a description is cut to
  its first sentence and a property's generated ``title`` is dropped.
  ``validate_optimization_problem`` and ``recommend_backend`` take the same
  document but publish a pointer to that schema instead of two more copies;
* a schema-error result has exactly the fields, and the same non-error
  values, as the service's own result for a semantic error — whatever the
  host was shown, the server validates the whole document itself;
* a valid document is answered with the service's own result; a solve asked
  for in full adds one field to it, ``detail``.
"""

import copy
import json
from typing import Literal

import pytest
from mcp import Client
from mcp.server import MCPServer
from mcp.server.mcpserver.utilities.func_metadata import func_metadata

from annealbridge.interfaces.composition import build_state_from_policy
from annealbridge.interfaces.mcp import mcp
from annealbridge.models import OptimizationProblem
from annealbridge.orchestration import ExecutionPolicy
from tests.conftest import EXAMPLES_DIR

pytestmark = pytest.mark.anyio

PROBLEM_TOOLS = (
    "validate_optimization_problem",
    "recommend_backend",
    "solve_optimization",
)


def _knapsack() -> dict:
    return json.loads((EXAMPLES_DIR / "knapsack.json").read_text(encoding="utf-8"))


def _semantic_error_document() -> dict:
    document = _knapsack()
    document["constraints"][0]["terms"][0]["variable"] = "not_declared"
    return document


def _schema_error_document() -> dict:
    document = _knapsack()
    document["not_a_field"] = 1
    return document


def _bare_annotation_schema(tool_name: str) -> dict:
    """The input schema the SDK derives from ``problem: OptimizationProblem``
    and the plain form of the solve tool's other argument."""

    async def reference(  # pragma: no cover
        problem: OptimizationProblem, detail: Literal["compact", "full"] = "compact"
    ):
        raise NotImplementedError

    reference.__name__ = tool_name
    return func_metadata(reference).arg_model.model_json_schema(by_alias=True)


async def _call(tool: str, problem: object, **arguments: str) -> dict:
    async with Client(mcp) as client:
        result = await client.call_tool(tool, {"problem": problem, **arguments})
    assert result.is_error is False, result.content
    return result.structured_content


def _schema_objects(node: object, path: str = ""):
    """Yield ``(path, schema)`` for every schema object under ``node``.

    Written independently of the transform under test: names under
    ``properties`` / ``$defs`` are names, and values that are data (a
    default, an enum) are not descended into.
    """
    if isinstance(node, dict):
        yield path, node
        for key, value in node.items():
            if key in ("properties", "$defs"):
                for name, sub in value.items():
                    yield from _schema_objects(sub, f"{path}/{key}/{name}")
            elif key in ("default", "enum", "const", "examples", "required"):
                continue
            elif isinstance(value, dict | list):
                yield from _schema_objects(value, f"{path}/{key}")
    elif isinstance(node, list):
        for index, item in enumerate(node):
            yield from _schema_objects(item, f"{path}/{index}")


def _structure(schema: dict) -> dict:
    """``schema`` without what the published form may change: every
    description, and the ``title`` of a schema directly under ``properties``.

    The root ``title`` goes too: it is the name the SDK gives its argument
    model, published up to mcp 2.3 and dropped by 2.4, so it says nothing
    about which documents the tool takes."""
    stripped = copy.deepcopy(schema)
    stripped.pop("title", None)
    for path, node in _schema_objects(stripped):
        if isinstance(node.get("description"), str):
            del node["description"]
        is_property = path.rsplit("/", 2)[-2:-1] == ["properties"]
        if is_property and isinstance(node.get("title"), str):
            del node["title"]
    return stripped


def _descriptions(schema: dict) -> dict[str, str]:
    return {
        path: node["description"]
        for path, node in _schema_objects(schema)
        if isinstance(node.get("description"), str)
    }


async def _published_tools() -> dict:
    async with Client(mcp) as client:
        return {tool.name: tool for tool in (await client.list_tools()).tools}


async def _derived_tools() -> dict:
    """The tools as the SDK derives them, before this server's transform."""
    return {tool.name: tool for tool in await MCPServer.list_tools(mcp)}


async def test_solve_input_schema_is_structurally_the_bare_annotation():
    solve = (await _published_tools())["solve_optimization"]
    bare = _bare_annotation_schema("solve_optimization")

    # Still the full model, refusing unknown keys at every level: nothing
    # but presentation differs from what the bare annotation publishes.
    assert solve.input_schema["properties"]["problem"] == {
        "$ref": "#/$defs/OptimizationProblem"
    }
    assert solve.input_schema["required"] == ["problem"]
    expected = _structure(bare)
    # The one structural addition: the tool itself takes no other argument
    # (tests/mcp/test_tool_arguments.py).
    expected["additionalProperties"] = False
    assert json.dumps(_structure(solve.input_schema), sort_keys=True) == json.dumps(
        expected, sort_keys=True
    )
    for name, definition in solve.input_schema["$defs"].items():
        assert definition["additionalProperties"] is False, name


async def test_published_descriptions_are_the_first_sentences_of_the_models():
    """Shorter, never different: each published description is a prefix of
    the model's own (whitespace collapsed), none is dropped or left empty."""
    published, derived = await _published_tools(), await _derived_tools()
    assert published.keys() == derived.keys()
    shortened = 0
    for name, tool in published.items():
        for which in ("input_schema", "output_schema"):
            compact = _descriptions(getattr(tool, which))
            full = _descriptions(getattr(derived[name], which))
            assert compact.keys() == full.keys(), (name, which)
            for path, text in compact.items():
                original = " ".join(full[path].split())
                assert text.strip(), (name, which, path)
                assert original.startswith(text), (name, which, path)
                shortened += len(text) < len(original)
            # Everything else is exactly what the SDK derived.
            expected = _structure(getattr(derived[name], which))
            if which == "input_schema":
                expected["additionalProperties"] = False
            assert _structure(getattr(tool, which)) == expected, (name, which)
    assert shortened > 50


@pytest.mark.parametrize(
    "name", ["validate_optimization_problem", "recommend_backend"]
)
async def test_validate_and_recommend_point_at_the_schema_instead_of_repeating_it(
    name,
):
    schema = (await _published_tools())[name].input_schema

    assert "$defs" not in schema
    assert schema["required"] == ["problem"]
    assert schema["additionalProperties"] is False
    problem = schema["properties"]["problem"]
    assert set(problem) == {"type", "description"}
    assert problem["type"] == "object"
    # Where an agent finds the schema this parameter no longer carries.
    for pointer in (
        "solve_optimization",
        "annealbridge://schema",
        "include_schema: true",
    ):
        assert pointer in problem["description"]


@pytest.mark.parametrize("tool", PROBLEM_TOOLS)
async def test_schema_error_has_the_shape_of_a_semantic_error(tool):
    schema = await _call(tool, _schema_error_document())
    semantic = await _call(tool, _semantic_error_document())

    assert schema.keys() == semantic.keys()
    assert [error["code"] for error in schema["errors"]] == ["UNKNOWN_FIELD"]
    assert [error["code"] for error in semantic["errors"]] == ["UNKNOWN_VARIABLE"]
    # Every error carries the same keys, a catalog action included.
    assert schema["errors"][0].keys() == semantic["errors"][0].keys()
    assert schema["errors"][0]["recommended_action"]
    assert schema["errors"][0]["retryable"] is False

    varying = {"errors", "message", "elapsed_ms"}
    assert {k: v for k, v in schema.items() if k not in varying} == {
        k: v for k, v in semantic.items() if k not in varying
    }
    if tool == "solve_optimization":
        assert schema["status"] == "invalid_problem"
        assert schema["message"] == schema["errors"][0]["message"]
        assert isinstance(schema["elapsed_ms"], float)
    else:
        assert schema["valid"] is False


@pytest.mark.parametrize("tool", PROBLEM_TOOLS)
async def test_a_valid_document_is_answered_as_before(tool):
    """The tool's answer equals the service's for the parsed model; a solve
    asked for in full differs by its ``detail`` field and nothing else."""
    service = build_state_from_policy(ExecutionPolicy()).service
    problem = OptimizationProblem.model_validate(_knapsack())
    rest = {"detail": "full"} if tool == "solve_optimization" else {}
    got = await _call(tool, _knapsack(), **rest)

    if tool == "validate_optimization_problem":
        assert got == service.validate(problem).model_dump(mode="json")
    elif tool == "recommend_backend":
        assert got == service.recommend(problem).model_dump(mode="json")
    else:
        assert got.pop("detail") == "full"
        expected = service.solve(problem).model_dump(mode="json")
        for result in (got, expected):
            # Wall-clock readings differ on every run; nothing else may.
            result.pop("elapsed_ms")
            for attempt in result["attempts"]:
                for key in [key for key in attempt if key.endswith("_ms")]:
                    attempt.pop(key)
        assert got == expected


async def test_semantic_errors_still_come_back_all_at_once():
    document = _knapsack()
    document["constraints"][0]["terms"][0]["variable"] = "not_declared"
    document["variables"].append(copy.deepcopy(document["variables"][0]))
    result = await _call("solve_optimization", document)
    assert result["status"] == "invalid_problem"
    assert sorted(error["code"] for error in result["errors"]) == [
        "DUPLICATE_VARIABLE",
        "UNKNOWN_VARIABLE",
    ]
