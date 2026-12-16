"""The instructions' rule for ``solver.postprocess`` matches what the server does.

The rule tells an agent to write ``"postprocess": "repair_local_search"``
when the backend that runs is not exhaustive and the problem has a hard
constraint, and to leave it off on an exhaustive backend. A rule like that
must never teach an agent to write a document the server warns about or
refuses, so each clause is checked here against the real behaviour, through
a real MCP client:

* followed on a heuristic backend, it produces no warning;
* ignored on an exhaustive backend, it produces exactly the warning the rule
  names — and the way the rule tells the two kinds apart (an ``R_EXACT_``
  reason code from ``recommend_backend``) is true of every backend;
* the one refusal it can lead to, ``POSTPROCESS_LIMIT`` on a problem too
  large for post-processing, is the one the rule gives a way out of;
* the example documents an agent copies from all run on an exhaustive
  backend, and so carry no ``postprocess``.
"""

import json

import pytest
from mcp import Client

from annealbridge.interfaces.bundled_examples import example_names
from annealbridge.interfaces.mcp import mcp, prompts, server
from annealbridge.orchestration import ExecutionPolicy

pytestmark = pytest.mark.anyio


def _problem(backend: str, **solver: object) -> dict:
    """The instructions' own example (one hard constraint) on ``backend``."""
    document = json.loads(json.dumps(server.EXAMPLE_PROBLEM))
    document["solver"] = {"backend": backend, **solver}
    return document


async def _call(tool: str, arguments: dict) -> dict:
    async with Client(mcp) as client:
        result = await client.call_tool(tool, arguments)
    assert result.is_error is False, result.content
    return result.structured_content


async def _local_backends() -> dict[str, dict]:
    """Usable local backends by name, from the capabilities tool."""
    capabilities = await _call("get_optimization_capabilities", {})
    return {
        backend["name"]: backend
        for backend in capabilities["backends"]
        if backend["available"] and backend["enabled"] and not backend["remote"]
    }


def _rule() -> str:
    """The postprocess bullet of the instructions, whitespace collapsed."""
    text = server.SERVER_INSTRUCTIONS
    start = text.index("- solver.postprocess is off")
    return " ".join(text[start : text.index("Templates (", start)].split())


def test_the_rule_says_when_to_turn_it_on_and_when_not():
    rule = _rule()

    assert 'off ("none") by default' in rule
    assert 'Set it to "repair_local_search" when' in rule
    assert "not exhaustive" in rule
    assert "hard constraint" in rule
    assert "Leave it off on an exhaustive backend" in rule
    assert "R_EXACT_" in rule
    assert "PARAMETER_IGNORED" in rule
    # The one refusal the rule can lead to, and the way out of it.
    assert "POSTPROCESS_LIMIT" in rule
    assert 'set it back to "none"' in rule
    # The same rule where an agent meets it without the instructions.
    prompt_tail = " ".join(prompts._COMMON_TAIL.split())
    assert 'set solver.postprocess to "repair_local_search"' in prompt_tail


async def test_the_solve_description_carries_the_rule():
    async with Client(mcp) as client:
        tools = {tool.name: tool for tool in (await client.list_tools()).tools}
    description = " ".join(tools["solve_optimization"].description.split())
    assert 'solver.postprocess to "repair_local_search"' in description
    assert "not exhaustive" in description


async def test_following_the_rule_on_a_heuristic_backend_raises_no_warning():
    heuristics = [
        name
        for name, backend in (await _local_backends()).items()
        if not backend["exhaustive"]
    ]
    assert heuristics
    for name in heuristics:
        document = _problem(name, postprocess="repair_local_search")

        validation = await _call("validate_optimization_problem", {"problem": document})
        result = await _call("solve_optimization", {"problem": document})

        assert validation["valid"] is True, name
        assert validation["warnings"] == [], name
        assert result["status"] == "success", name
        assert result["warnings"] == [], name
        assert result["attempts"][0]["postprocess"] is not None, name


async def test_on_an_exhaustive_backend_it_is_ignored_with_the_named_warning():
    exhaustive = [
        name
        for name, backend in (await _local_backends()).items()
        if backend["exhaustive"]
    ]
    assert exhaustive
    for name in exhaustive:
        on = await _call(
            "solve_optimization",
            {"problem": _problem(name, postprocess="repair_local_search")},
        )
        off = await _call("solve_optimization", {"problem": _problem(name)})

        assert on["status"] == "success", name
        assert [(w["code"], w["path"]) for w in on["warnings"]] == [
            ("PARAMETER_IGNORED", "solver.postprocess")
        ], name
        # Left off, as the rule says: no warning at all.
        assert off["warnings"] == [], name


async def test_an_r_exact_reason_code_marks_exactly_the_exhaustive_backends():
    capabilities = await _call("get_optimization_capabilities", {})
    exhaustive = {
        backend["name"]: backend["exhaustive"] for backend in capabilities["backends"]
    }
    ranking = await _call(
        "recommend_backend", {"problem": _problem(next(iter(exhaustive)))}
    )

    assert {entry["backend"] for entry in ranking["recommendations"]} == set(exhaustive)
    for entry in ranking["recommendations"]:
        marked = any(reason.startswith("R_EXACT_") for reason in entry["reasons"])
        assert marked is exhaustive[entry["backend"]], entry["backend"]


async def test_a_problem_too_large_for_it_is_refused_and_solves_with_it_off():
    # A ceiling small enough that the three-variable example cannot afford
    # one scan, so the refusal is reached without a large problem.
    server.reset_state(
        server.build_state_from_policy(ExecutionPolicy(max_postprocess_evaluations=1))
    )
    heuristic = next(
        name
        for name, backend in (await _local_backends()).items()
        if not backend["exhaustive"]
    )

    refused = await _call(
        "solve_optimization",
        {"problem": _problem(heuristic, postprocess="repair_local_search")},
    )
    retried = await _call("solve_optimization", {"problem": _problem(heuristic)})

    assert refused["status"] == "resource_limit_exceeded"
    assert [error["code"] for error in refused["errors"]] == ["POSTPROCESS_LIMIT"]
    assert retried["status"] == "success"


async def test_every_example_document_runs_on_an_exhaustive_backend_without_it():
    exhaustive = {
        name
        for name, backend in (await _local_backends()).items()
        if backend["exhaustive"]
    }
    documents = {"instructions": server.EXAMPLE_PROBLEM, **prompts.EXAMPLES}
    async with Client(mcp) as client:
        for name in example_names():
            resource = await client.read_resource(f"annealbridge://examples/{name}")
            documents[name] = json.loads(resource.contents[0].text)

    for name, document in documents.items():
        assert document["solver"]["backend"] in exhaustive, name
        assert "postprocess" not in document["solver"], name
