"""tools/list over the in-memory MCP client (Phase 2 §26, 3a §26.4)."""

import json

import pytest
from mcp import Client

from annealbridge.interfaces.mcp import mcp

pytestmark = pytest.mark.anyio

EXPECTED_TOOLS = [
    "get_optimization_capabilities",
    "recommend_backend",
    "solve_optimization",
    "validate_optimization_problem",
]


async def _list_tools():
    async with Client(mcp) as client:
        return (await client.list_tools()).tools


async def test_exactly_four_tools():
    tools = await _list_tools()
    assert sorted(tool.name for tool in tools) == EXPECTED_TOOLS


async def test_solve_input_schema_wraps_problem():
    tools = await _list_tools()
    solve = next(tool for tool in tools if tool.name == "solve_optimization")
    schema = solve.input_schema

    assert set(schema["required"]) == {"problem"}
    problem_ref = schema["properties"]["problem"]["$ref"]
    problem_schema = schema["$defs"][problem_ref.rsplit("/", 1)[-1]]
    assert {"variables", "objective", "constraints", "solver"} <= set(
        problem_schema["properties"]
    )


async def test_solve_output_schema_matches_solve_result():
    tools = await _list_tools()
    solve = next(tool for tool in tools if tool.name == "solve_optimization")
    output = solve.output_schema

    assert output["title"] == "SolveResult"
    assert {"status", "backend", "solutions", "attempts", "errors", "warnings"} <= set(
        output["properties"]
    )


async def test_recommend_output_schema_matches_recommendation_result():
    tools = await _list_tools()
    tool = next(tool for tool in tools if tool.name == "recommend_backend")

    assert set(tool.input_schema["required"]) == {"problem"}
    output = tool.output_schema
    assert output["title"] == "BackendRecommendationResult"
    assert {"valid", "errors", "recommendations", "advisory"} <= set(
        output["properties"]
    )
    entry = output["$defs"]["BackendRecommendation"]
    assert {
        "rank",
        "backend",
        "usable",
        "model_type",
        "reasons",
        "blocking",
        "warnings",
        "estimated_compiled_variables",
    } <= set(entry["properties"])


async def test_capabilities_input_schema_offers_only_include_schema():
    tools = await _list_tools()
    tool = next(
        tool for tool in tools if tool.name == "get_optimization_capabilities"
    )
    schema = tool.input_schema

    assert set(schema["properties"]) == {"include_schema"}
    include_schema = schema["properties"]["include_schema"]
    assert include_schema["type"] == "boolean"
    # Optional, and off by default: the plain call must stay the cheap one.
    assert include_schema["default"] is False
    assert include_schema["description"].strip()
    assert "include_schema" not in schema.get("required", [])


async def test_capabilities_output_schema_marks_the_schema_nullable():
    tools = await _list_tools()
    tool = next(
        tool for tool in tools if tool.name == "get_optimization_capabilities"
    )
    properties = tool.output_schema["properties"]

    # The host must be told the field can be absent, otherwise a null looks
    # like a server bug rather than the documented default.
    variants = properties["problem_json_schema"]["anyOf"]
    assert any(variant.get("type") == "null" for variant in variants)
    assert any(variant.get("type") == "object" for variant in variants)
    assert "annealbridge_version" in properties


def _properties_without_description(schema: dict) -> list[str]:
    """``Model.field`` for every schema property missing a description."""
    missing: list[str] = []

    def check(model_name: str, definition: dict) -> None:
        for field, prop in definition.get("properties", {}).items():
            description = prop.get("description")
            if not isinstance(description, str) or not description.strip():
                missing.append(f"{model_name}.{field}")

    check(schema.get("title", "<root>"), schema)
    for name, definition in schema.get("$defs", {}).items():
        check(name, definition)
    return missing


@pytest.mark.parametrize("tool_name", EXPECTED_TOOLS)
async def test_every_output_schema_property_has_a_description(tool_name):
    """An agent reading a result must not have to guess what a field means.

    The outputSchema is derived from the tool's return type, so this is the
    interface-level guard behind the per-model checks in
    tests/unit/test_models.py — and the only one that covers
    ``OptimizationCapabilities``, which lives in ``interfaces``.
    """
    tools = await _list_tools()
    tool = next(tool for tool in tools if tool.name == tool_name)

    missing = _properties_without_description(tool.output_schema)

    assert not missing, f"{tool_name}: properties without a description: " + ", ".join(
        sorted(missing)
    )


async def test_solve_docstring_points_at_recommend_backend():
    tools = await _list_tools()
    solve = next(tool for tool in tools if tool.name == "solve_optimization")
    assert "recommend_backend" in solve.description
    recommend = next(tool for tool in tools if tool.name == "recommend_backend")
    assert "Advisory only" in recommend.description


# What a host receives before the first call: every tool definition in
# tools/list plus the instructions from initialize. Most hosts place the
# descriptions and input schemas in the model's context for the whole
# session, so this is a cost every conversation pays. Measured at 66,569
# characters when the budget was set, after the long modeling guidance moved
# from the instructions to a resource (0.7.0 published 74,747, and 0.5.0
# 168,000, the problem schema three times over), at 67,962 with the detail
# argument, and at 68,150 with the reason code R_EXACT_COUNT_STRENGTH and the
# reworded rule against changing a solution by hand; the ceiling leaves room
# for a new field or two, not for a second copy of the schema or of the guide.
CONTEXT_BUDGET_CHARS = 68_500
# validate / recommend point at the problem schema instead of repeating it.
POINTER_SCHEMA_BUDGET_CHARS = 1_000


def _wire_chars(tool) -> int:
    """Characters of one tool definition as tools/list serializes it."""
    wire = tool.model_dump(mode="json", by_alias=True, exclude_none=True)
    return len(json.dumps(wire, ensure_ascii=False))


async def test_tools_list_and_instructions_stay_within_the_context_budget():
    async with Client(mcp) as client:
        tools = (await client.list_tools()).tools
        instructions = client.instructions

    sizes = {tool.name: _wire_chars(tool) for tool in tools}
    total = sum(sizes.values()) + len(instructions)

    assert total <= CONTEXT_BUDGET_CHARS, (
        f"tools/list + instructions is {total} characters "
        f"(budget {CONTEXT_BUDGET_CHARS}): {sizes}, instructions "
        f"{len(instructions)}. Shorten what was added - the first sentence of "
        "a field description is what tools/list publishes - or raise the "
        "budget deliberately and update the context cost in docs/mcp.md."
    )


@pytest.mark.parametrize(
    "tool_name", ["validate_optimization_problem", "recommend_backend"]
)
async def test_only_solve_publishes_the_problem_schema(tool_name):
    tools = await _list_tools()
    tool = next(tool for tool in tools if tool.name == tool_name)

    size = len(json.dumps(tool.input_schema, ensure_ascii=False))
    assert size <= POINTER_SCHEMA_BUDGET_CHARS, size


async def test_descriptions_carry_no_source_indentation():
    for tool in await _list_tools():
        assert "\n    " not in tool.description, tool.name
        assert tool.description == tool.description.strip(), tool.name
