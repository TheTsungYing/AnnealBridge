"""The guide's rule for ``solver.postprocess`` matches what the server does.

The rule tells an agent to leave the field at its default, ``"auto"``. A
rule like that must never teach an agent to write a document the server
warns about or refuses, so each clause is checked here against the real
behaviour, through a real MCP client:

* left alone on a heuristic backend, post-processing runs without a warning;
* left alone on an exhaustive backend, nothing runs and nothing is said,
  while asking for it by name there is ignored with ``PARAMETER_IGNORED``;
* on a problem too large for it, the default solves and says
  ``POSTPROCESS_SKIPPED``, while asking for it by name is refused;
* the example documents an agent copies from never carry ``postprocess``:
  each runs on an exhaustive backend, or, when it is too large for every one
  of them, on a heuristic where the default runs without a warning.
"""

import json

import pytest
from mcp import Client

from annealbridge.interfaces.bundled_examples import example_names
from annealbridge.interfaces.mcp import mcp, prompts, server
from annealbridge.models import SolverPreferences
from annealbridge.orchestration import ExecutionPolicy

pytestmark = pytest.mark.anyio


def _problem(backend: str, **solver: object) -> dict:
    """The guide's own example (one hard constraint) on ``backend``."""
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
    """The postprocess bullet of the modeling guide, whitespace collapsed."""
    text = server.MODELING_GUIDE
    start = text.index("- Leave solver.postprocess at its default")
    return " ".join(text[start : text.index("\n- ", start)].split())


def test_the_rule_says_to_leave_it_alone():
    rule = _rule()

    assert SolverPreferences().postprocess == "auto"
    assert 'at its default, "auto"' in rule
    assert "not exhaustive" in rule
    assert "hard constraint" in rule
    assert "POSTPROCESS_SKIPPED" in rule
    assert '"none" switches it off' in rule
    # The same rule where an agent meets it without the guide.
    assert (
        "Leave solver.penalty_multiplier and solver.postprocess at their defaults"
        in server.SERVER_INSTRUCTIONS
    )
    prompt_tail = " ".join(prompts._COMMON_TAIL.split())
    assert 'Leave solver.postprocess at its default, "auto"' in prompt_tail


async def test_the_solve_description_carries_the_rule():
    async with Client(mcp) as client:
        tools = {tool.name: tool for tool in (await client.list_tools()).tools}
    description = " ".join(tools["solve_optimization"].description.split())
    assert 'Leave solver.postprocess at its default, "auto"' in description
    assert "not exhaustive" in description


def test_the_guidance_teaches_precedence_without_comparing_start_times():
    guide = " ".join(server.MODELING_GUIDE.split())
    assert "B starts only after A has finished" in guide
    assert "Never compare weighted sums of start times" in guide
    assert "annealbridge://examples/factory_scheduling" in guide
    # No error message catches it, so the instructions carry it in short.
    instructions = " ".join(server.SERVER_INSTRUCTIONS.split())
    assert 'Order and timing ("B only after A"' in instructions
    assert "Never compare weighted sums of start times" in instructions


async def test_following_the_rule_on_a_heuristic_backend_raises_no_warning():
    heuristics = [
        name
        for name, backend in (await _local_backends()).items()
        if not backend["exhaustive"]
    ]
    assert heuristics
    for name in heuristics:
        document = _problem(name)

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
        # Left alone, as the rule says: no warning at all.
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


async def test_a_problem_too_large_for_it_solves_by_default_and_is_refused_by_name():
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
    default = await _call("solve_optimization", {"problem": _problem(heuristic)})
    off = await _call(
        "solve_optimization", {"problem": _problem(heuristic, postprocess="none")}
    )

    assert refused["status"] == "resource_limit_exceeded"
    assert [error["code"] for error in refused["errors"]] == ["POSTPROCESS_LIMIT"]
    assert default["status"] == off["status"] == "success"
    assert [w["code"] for w in default["warnings"]] == ["POSTPROCESS_SKIPPED"]
    assert "POSTPROCESS_SKIPPED" not in [w["code"] for w in off["warnings"]]


async def test_every_example_document_is_right_without_it():
    exhaustive = {
        name
        for name, backend in (await _local_backends()).items()
        if backend["exhaustive"]
    }
    documents = {"guide": server.EXAMPLE_PROBLEM, **prompts.EXAMPLES}
    async with Client(mcp) as client:
        for name in example_names():
            resource = await client.read_resource(f"annealbridge://examples/{name}")
            documents[name] = json.loads(resource.contents[0].text)

    too_large = []
    for name, document in documents.items():
        assert "postprocess" not in document["solver"], name
        if document["solver"]["backend"] in exhaustive:
            continue
        # A heuristic is only for an example no exhaustive backend can take.
        ranking = await _call("recommend_backend", {"problem": document})
        usable = {
            entry["backend"] for entry in ranking["recommendations"] if entry["usable"]
        }
        assert document["solver"]["backend"] in usable, name
        assert not usable & exhaustive, name
        result = await _call("solve_optimization", {"problem": document})
        assert result["status"] == "success", name
        assert result["warnings"] == [], name
        assert result["attempts"][0]["postprocess"] is not None, name
        too_large.append(name)
    assert too_large == ["shift_scheduling_week"]
