"""What the server tells an agent: instructions, modeling guide and version.

The instructions reach the agent at initialize, but a host may cut them (see
``test_host_limits.py``), so they carry only what an agent needs every time:
how to answer, which tool to call, what an infeasible result allows it to say.
The rest is in the ``annealbridge://guide`` resource they point at — when each
tool is worth a call, how to turn a recommendation into the one backend the
request carries, the rules a first document most often breaks, and one
complete example problem — so an agent can learn the document shape before its
first call instead of from its first error.

A rule checked here is checked where it is delivered. One that moves between
the two moves its assertion with it; none may end up in neither.
"""

import json
from importlib.metadata import version

import pytest
from mcp import Client

from annealbridge.interfaces.bundled_examples import example_names
from annealbridge.interfaces.mcp import mcp, server
from annealbridge.models import OptimizationProblem

pytestmark = pytest.mark.anyio


def _guide_section(start: str, end: str) -> str:
    """The guide from heading ``start`` up to ``end``, whitespace collapsed."""
    return " ".join(server.MODELING_GUIDE.split(start)[1].split(end)[0].split())


async def test_instructions_and_guide_reach_the_client():
    async with Client(mcp) as client:
        instructions = client.instructions
        contents = (await client.read_resource("annealbridge://guide")).contents

    assert instructions == server.SERVER_INSTRUCTIONS
    assert [content.text for content in contents] == [server.MODELING_GUIDE]
    guide = contents[0].text
    # The instructions send an agent to the guide before a first document.
    assert "Before a first document read the resource annealbridge://guide" in (
        instructions
    )
    for tool in (
        "get_optimization_capabilities",
        "validate_optimization_problem",
        "recommend_backend",
        "solve_optimization",
    ):
        assert tool in instructions
        # When each is worth a call.
        assert f"\n- {tool} - " in guide
    # The three rules that cost a round trip when learned from an error.
    assert '"version": "1.1"' in guide
    assert "integer coefficients" in guide
    assert "never ignored" in instructions
    assert "never ignored" in guide
    # The same holds one level up: a tool argument that is not declared is
    # refused, and a solver setting belongs in the document.
    assert "An undeclared argument or field is refused" in instructions
    assert "A tool takes only the arguments it declares" in guide
    for text in (instructions, guide):
        assert "solver.backend" in text
        assert "annealbridge://examples/" in text
        assert "annealbridge://schema" in text
    # How a recommendation becomes the one backend the request carries.
    assert "Choosing solver.backend" in guide
    assert "R_DENSE_STRENGTH" in guide
    assert "R_EXACT_COUNT_STRENGTH" in guide
    # The prompts and examples the host also lists, so an agent that only
    # reads the guide still learns they exist.
    for prompt in ("pick_subset", "assign", "schedule_shifts", "schedule_jobs"):
        assert prompt in guide
    for name in example_names():
        assert name in guide


def test_the_guide_keeps_the_rules_that_left_the_instructions():
    """No host cuts the guide, so what was moved there is there in full."""
    guide = " ".join(server.MODELING_GUIDE.split())

    for rule in (
        # Counting rules, and the two fields that are required even when empty.
        "belongs in cardinality_constraints, not in constraints",
        'any cardinality_constraints entry needs "version": "1.2" or later',
        'write "constraints": [] when every rule is a cardinality one',
        "The objective is still required when there are rules but nothing to "
        'score: write {"direction": "minimize", "linear_terms": []}',
        "Soft constraints need a positive weight in objective-value units",
        # The exception the instructions leave out.
        "Leave solver.penalty_multiplier at its default",
        "a previous result that was infeasible on a remote backend",
        "set solver.wall_clock_limit_seconds on a local heuristic backend",
        # Templates.
        'any *_templates field needs "version": "1.3"',
        "A template cannot name a literal element such as x[a,0]",
        "Read the tsp_template resource before writing a first template",
        # What a result leaves out, and how to get it or make it shorter.
        'its detail argument is "compact" unless you say otherwise',
        "(a variable not listed is 0)",
        "the satisfied ones are left out",
        "hard_violation_rates list only the hard constraints some candidate broke",
        "one that is not listed was broken by none",
        'Pass detail: "full" to get every variable and every constraint',
        "for a large problem set solver.top_k low",
    ):
        assert rule in guide, rule


def test_backend_choice_runs_the_first_usable_local_entry_without_asking():
    """Asking which backend to run before every solve was a round trip the
    user never asked for: a small knapsack alone has four usable local
    backends. The agent now runs the first usable local one and reports it;
    a question is kept for the cases where the choice costs the user
    something or the user wanted a say."""
    section = _guide_section(
        "Choosing solver.backend:", 'Reading an "infeasible" result:'
    )

    assert "If the user named a backend, use it; it is never substituted." in section
    assert (
        "when its first usable entry is a local backend, run that one without asking"
        in section
    )
    assert "which backend ran and why" in section
    assert "optimality_proven" in section
    asking = section.split("Ask the user first only when")[1]
    assert "remote one, which spends vendor quota" in asking
    assert "asked to compare backends or to be consulted" in asking
    # The old rule, which asked whenever several local backends were usable.
    assert "more than one local backend" not in section

    # The instructions say the same in short, for an agent that never opens
    # the guide.
    instructions = " ".join(server.SERVER_INSTRUCTIONS.split())
    assert (
        "If the user named no backend, call recommend_backend and run its first "
        "usable entry without asking when that is a local backend."
    ) in instructions
    assert (
        "Ask first only before a remote backend, which spends vendor quota, or "
        "when the user wants to compare."
    ) in instructions
    assert "A named backend is never substituted." in instructions


def test_the_backend_is_reported_in_plain_words():
    """Two rules on one sentence of the answer: "Choosing solver.backend" in
    the guide says what it reports, the answer rules in the instructions say
    how it is worded, and neither may invite the identifiers back in."""
    choosing = _guide_section(
        "Choosing solver.backend:", 'Reading an "infeasible" result:'
    )
    answering = " ".join(
        server.SERVER_INSTRUCTIONS.split("Answering a user who knows the problem")[1]
        .split("How to use it:")[0]
        .split()
    )

    assert "Say in the answer which backend ran and why" in choosing
    assert (
        "in one plain sentence, without backend identifiers, field names or reason codes"
    ) in choosing
    assert "Say which method ran and whether the result is proven" in answering
    assert (
        "in one plain sentence: no backend identifiers, field names or reason codes"
    ) in answering


async def test_instructions_say_how_to_read_an_infeasible_result():
    """A heuristic backend's "infeasible" is "not found", not "none exists".

    The field that tells the two apart has always been in the result; the
    instructions, the solve description and the guide are what make an agent
    read it before telling the user there is no solution.
    """
    async with Client(mcp) as client:
        instructions = client.instructions
        tools = {tool.name: tool for tool in (await client.list_tools()).tools}

    section = _guide_section(
        'Reading an "infeasible" result:', "Rules a first document most often breaks:"
    )
    assert "infeasibility_proven" in section
    assert "exhaustive backend" in section
    assert 'never "there is no solution"' in section
    assert "recommend_backend" in section
    for text in (instructions, tools["solve_optimization"].description):
        rule = " ".join(text.split('When status is "infeasible":')[1].split())
        claim = (
            "Only when infeasibility_proven is true may you say that no solution exists"
        )
        assert claim in rule
        # What to offer next comes after what may be claimed, and the
        # violation counts are not presented as the reason there is no
        # solution.
        advice = rule.split(claim)[1]
        assert "none was found this time, which proves nothing" in advice
        assert "a lead, not a proven cause" in advice
        assert "offer concrete ways out" in advice
        assert "When the rates are equal, say so" in advice
        assert "closest_candidate" in advice
        assert "a diagnosis, never an answer" in advice
    # The field the rule points at is in the result schema an agent is shown.
    properties = tools["solve_optimization"].output_schema["properties"]
    assert properties["infeasibility_proven"]["type"] == "boolean"


async def test_version_is_the_installed_distribution_version():
    async with Client(mcp) as client:
        info = client.server_info

    assert info is not None
    assert info.name == "AnnealBridge"
    assert info.version == version("annealbridge")


def test_example_problem_is_a_valid_problem_and_is_embedded_verbatim():
    problem = OptimizationProblem.model_validate(server.EXAMPLE_PROBLEM)

    assert problem.solver.backend == "exact"
    assert [variable.name for variable in problem.variables] == [
        "item_a",
        "item_b",
        "item_c",
    ]
    # The guide ends on the example, so the document the agent reads is the
    # one the test validated.
    example = server.MODELING_GUIDE.split("A minimal complete problem")[1].split(
        "\n", 1
    )[1]
    assert example == json.dumps(server.EXAMPLE_PROBLEM, indent=2) + "\n"
    for key in ("linear_terms", "constraints", "operator", "rhs", "solver"):
        assert f'"{key}"' in example


@pytest.mark.parametrize("name", ["SERVER_INSTRUCTIONS", "MODELING_GUIDE"])
def test_the_guidance_carries_no_configuration_values(name):
    # Same rule as recommended_action: categorical guidance only; limits
    # and settings come from get_optimization_capabilities.
    text = getattr(server, name).split("A minimal complete problem")[0]
    assert "ANNEALBRIDGE_" not in text
    assert "max_" not in text
    assert "limit of" not in text


def test_package_version_falls_back_outside_a_distribution(monkeypatch):
    from importlib.metadata import PackageNotFoundError

    def missing(_name: str) -> str:
        raise PackageNotFoundError("annealbridge")

    from annealbridge import version as version_module

    monkeypatch.setattr(version_module, "version", missing)
    assert version_module.package_version() == "unknown"
    assert server._package_version() == "unknown"
