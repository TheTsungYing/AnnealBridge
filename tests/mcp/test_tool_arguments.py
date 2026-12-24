"""An argument a tool does not declare is refused, never ignored.

The SDK builds each tool's argument model with pydantic's default handling
of extra keys, which is to drop them: a call such as
``solve_optimization(problem=..., backend="exact")`` used to run on the
document's own backend and report ``success``, leaving the agent convinced
it had chosen one. ``AnnealBridgeServer.call_tool`` refuses such a call
before any tool code runs, for every tool alike, and the published input
schemas say so with ``additionalProperties: false``.

Two leniencies are deliberate and stay, because neither drops anything the
caller sent: a ``problem`` sent as a JSON string is parsed into the same
document (the SDK does this for hosts that stringify nested objects), and a
boolean written as an unambiguous string or number is read as that boolean.
"""

import json

import pytest
from mcp import Client

from annealbridge.interfaces.mcp import mcp, server
from annealbridge.interfaces.mcp.tool_surface import unknown_argument_message

pytestmark = pytest.mark.anyio

PROBLEM_TOOLS = (
    "validate_optimization_problem",
    "recommend_backend",
    "solve_optimization",
)
ALL_TOOLS = ("get_optimization_capabilities", *PROBLEM_TOOLS)


def _problem() -> dict:
    return json.loads(json.dumps(server.EXAMPLE_PROBLEM))


# The arguments each tool names when it refuses another.
DECLARED = {
    "get_optimization_capabilities": "include_schema",
    "validate_optimization_problem": "problem",
    "recommend_backend": "problem",
    "solve_optimization": "detail, problem",
}


def _valid_arguments(tool: str) -> dict:
    return {} if tool == "get_optimization_capabilities" else {"problem": _problem()}


async def _call(tool: str, arguments: dict):
    async with Client(mcp) as client:
        return await client.call_tool(tool, arguments)


def _error_text(result) -> str:
    assert result.is_error is True, result.structured_content
    assert result.structured_content is None
    return result.content[0].text


@pytest.mark.parametrize("tool", ALL_TOOLS)
async def test_every_tool_publishes_that_it_takes_no_other_argument(tool):
    async with Client(mcp) as client:
        tools = {entry.name: entry for entry in (await client.list_tools()).tools}
    assert tools[tool].input_schema["additionalProperties"] is False


@pytest.mark.parametrize("tool", ALL_TOOLS)
async def test_an_undeclared_argument_is_refused_by_name(tool):
    arguments = {**_valid_arguments(tool), "not_an_argument": "SECRET-VALUE"}

    text = _error_text(await _call(tool, arguments))

    assert text.startswith(f"Error executing tool {tool}: unknown argument")
    assert '"not_an_argument"' in text
    assert f"{tool} takes only: {DECLARED[tool]}." in text
    assert "refused, never ignored" in text
    # The name is reported, the value never is.
    assert "SECRET-VALUE" not in text


@pytest.mark.parametrize("tool", ALL_TOOLS)
async def test_the_same_call_without_the_extra_argument_succeeds(tool):
    result = await _call(tool, _valid_arguments(tool))
    assert result.is_error is False


async def test_a_backend_argument_does_not_solve_on_another_backend(monkeypatch):
    """The reported case: nothing runs, and the message says where it goes."""
    solved = []
    service = server.get_state().service
    monkeypatch.setattr(
        service, "solve", lambda *args, **kwargs: solved.append(args) or None
    )

    text = _error_text(
        await _call("solve_optimization", {"problem": _problem(), "backend": "exact"})
    )

    assert solved == []
    assert 'unknown argument "backend"' in text
    assert "write problem.solver.backend." in text


@pytest.mark.parametrize("tool", PROBLEM_TOOLS)
async def test_solver_settings_and_document_fields_are_pointed_at_the_document(tool):
    arguments = {
        "problem": _problem(),
        "seed": 1,
        "top_k": 3,
        "variables": [],
        "zzz": True,
    }

    text = _error_text(await _call(tool, arguments))

    assert 'unknown arguments "seed", "top_k", "variables", "zzz"' in text
    assert "write problem.solver.seed, problem.solver.top_k." in text
    assert "put problem.variables inside it." in text
    assert "problem.zzz" not in text and "problem.solver.zzz" not in text


async def test_capabilities_gets_no_document_hint():
    text = _error_text(
        await _call("get_optimization_capabilities", {"backend": "exact"})
    )
    assert "takes only: include_schema." in text
    assert "problem.solver" not in text


async def test_an_extra_argument_is_refused_even_when_problem_is_missing():
    text = _error_text(await _call("solve_optimization", {"backend": "exact"}))
    assert 'unknown argument "backend"' in text


async def test_an_unknown_tool_is_still_the_sdks_own_error():
    result = await _call("no_such_tool", {"anything": 1})
    assert result.is_error is True
    assert "Unknown tool" in result.content[0].text


def test_argument_names_are_quoted_bounded_and_listed_in_order():
    hostile = "a\nb\x1b[31m"
    long_name = "x" * 500
    message = unknown_argument_message(
        "solve_optimization", {hostile, long_name}, {"problem"}
    )
    # JSON spelling: no raw control character can reach a log or console.
    assert "\n" not in message and "\x1b" not in message
    assert json.dumps(hostile) in message
    assert "x" * 64 + '..."' in message and "x" * 65 not in message

    many = unknown_argument_message("t", {f"k{i}" for i in range(9)}, {"problem"})
    assert many.count('"k') == 5
    assert "and 4 more" in many
    assert unknown_argument_message("t", {"a"}, set()).startswith(
        'unknown argument "a"; t takes no arguments.'
    )


@pytest.mark.parametrize("tool", PROBLEM_TOOLS)
async def test_a_problem_sent_as_a_json_string_is_the_same_document(tool):
    # A solve in full, so that the two results are compared on everything.
    rest = {"detail": "full"} if tool == "solve_optimization" else {}
    as_object = await _call(tool, {"problem": _problem(), **rest})
    as_string = await _call(tool, {"problem": json.dumps(_problem()), **rest})

    assert as_string.is_error is False
    got, expected = as_string.structured_content, as_object.structured_content
    for result in (got, expected):
        result.pop("elapsed_ms", None)
        for attempt in result.get("attempts", []):
            for key in [key for key in attempt if key.endswith("_ms")]:
                attempt.pop(key)
    assert got == expected


@pytest.mark.parametrize(("value", "included"), [("true", True), ("no", False), (1, True)])
async def test_an_unambiguous_boolean_spelling_is_read_as_that_boolean(value, included):
    result = await _call("get_optimization_capabilities", {"include_schema": value})
    assert result.is_error is False
    schema = result.structured_content["problem_json_schema"]
    assert (schema is not None) is included


async def test_an_ambiguous_boolean_is_refused():
    result = await _call("get_optimization_capabilities", {"include_schema": "maybe"})
    assert result.is_error is True
    assert "include_schema" in result.content[0].text


@pytest.mark.parametrize("tool", PROBLEM_TOOLS)
async def test_the_server_still_validates_the_whole_document(tool):
    """The pointer schema lets a host send anything; the server lets nothing by."""
    document = _problem()
    document["solver"]["not_a_setting"] = 1
    document["constraints"][0]["terms"][0]["coefficient"] = "six"
    del document["objective"]["direction"]

    result = await _call(tool, {"problem": document})

    assert result.is_error is False
    errors = result.structured_content["errors"]
    assert {(error["code"], error["path"]) for error in errors} == {
        ("UNKNOWN_FIELD", "solver.not_a_setting"),
        ("INVALID_FIELD_VALUE", "constraints[0].terms[0].coefficient"),
        ("MISSING_FIELD", "objective.direction"),
    }
    assert all(error["recommended_action"] for error in errors)
