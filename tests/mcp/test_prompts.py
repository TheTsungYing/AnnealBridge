"""The four MCP prompts, through a real client.

A host lists prompts in its input menu, so these are the one place a user
sees what the server can do without reading a tool description. What the
tests below hold is that each prompt is listed with the metadata a menu
needs, that it carries the user's own words through when they gave any, that
the guidance it returns names the same tools the server instructions do and
no configuration value, that it tells the agent how to answer a user who does
not know optimization in the words the server instructions use, and that the
example document it ends on is a valid, feasible problem rather than prose
that only looks like one.
"""

import json

import pytest
from mcp import Client

from annealbridge.interfaces.mcp import mcp, prompts, server
from annealbridge.models import OptimizationProblem

pytestmark = pytest.mark.anyio

PROMPT_NAMES = ("pick_subset", "assign", "schedule_shifts", "schedule_jobs")

# The marker the example document follows; the prompt text is split on it.
EXAMPLE_HEADING = "The smallest complete document of this shape:\n"

# Every tool the guidance points at. Each must also be in the server
# instructions, so a prompt never sends an agent at a tool the server does
# not describe.
NAMED_TOOLS = (
    "solve_optimization",
    "validate_optimization_problem",
    "recommend_backend",
    "get_optimization_capabilities",
)

# The optimum each embedded example is proven to reach, worked by hand:
# pick_subset takes A and C (value 17, weight 10; A and B weigh 11); assign
# gives ann cook and bo drive (2 + 5, the other matching costs 15);
# schedule_shifts puts ann on the morning and bo on the evening (1 + 1, the
# other roster costs 6 plus the soft weight 2 for bo's morning); schedule_jobs
# cuts the table first (done at 1), then the chair in hours 1 and 2, painted in
# hour 3 (done at 4): 1 + 4. Cutting the chair first holds the saw in hours 0
# and 1, so the table is done at 3 at best and so is the chair, 6 or more.
# Without the order rule, or without the one-saw rule, 4 would be reachable, so
# the optimum depends on both.
PROVEN_OPTIMA = {
    "pick_subset": 17.0,
    "assign": 7.0,
    "schedule_shifts": 2.0,
    "schedule_jobs": 5.0,
}

# The schema version each example declares: the three whose rules only count
# chosen variables are written in cardinality_constraints (schema 1.2); the
# knapsack's weight limit is a weighted sum and stays a 1.0 linear constraint.
EXAMPLE_VERSIONS = {
    "pick_subset": "1.0",
    "assign": "1.2",
    "schedule_shifts": "1.2",
    "schedule_jobs": "1.2",
}

# The rules for answering a user who does not know optimization, one phrase
# each, whitespace collapsed. Written out here rather than read from the
# module, so dropping or reversing a rule there fails.
ANSWER_RULE_PHRASES = (
    'What "must" hold is a hard rule',
    '"ideally" or "if possible" is a soft one with a weight',
    "Ask only when you cannot tell which is meant",
    "Do not ask the user to confirm the rules before a local solve",
    "list the rules as you understood them and any assumption you made, for the "
    "user to correct",
    "Show the result as a table in the user's own terms",
    "never as variable names",
    "Say for each of the user's rules whether it is kept",
    "Every hard rule holds in a returned solution",
    "constraint_evaluations lists the soft ones",
    "a wish written as several constraints is kept only if all of them are satisfied",
    "Never change a returned solution by hand",
    "To meet one more wish, raise its weight or num_reads and solve again",
    "never turn a wish into a hard rule or drop a variable",
    "name in the user's words the rule that infeasibility shows was broken "
    "most often - a lead, not a proven cause",
    "offer concrete ways out",
    "When the rates are equal, say so and tell which rule its "
    "closest_candidate still breaks",
    "a diagnosis, never an answer",
    'With rules but nothing to score, write the objective as {"direction": '
    '"minimize", "linear_terms": []}',
    "only the relative size of the weights then matters: 1 for an ordinary "
    "wish, more for a stressed one",
    "Say which method ran and whether the result is proven the best in one "
    "plain sentence",
    "no backend identifiers, field names or reason codes unless the user asks",
    "Answer in the user's language",
)


async def _prompt_text(name: str, arguments: dict | None = None) -> str:
    """The single user message of ``name``, rendered with ``arguments``."""
    async with Client(mcp) as client:
        if arguments is None:
            result = await client.get_prompt(name)
        else:
            result = await client.get_prompt(name, arguments)

    assert len(result.messages) == 1
    message = result.messages[0]
    assert message.role == "user"
    return message.content.text


def _example_json(text: str) -> dict:
    """The document the prompt ends on, parsed."""
    return json.loads(text.split(EXAMPLE_HEADING, 1)[1])


async def test_the_four_prompts_are_listed_with_menu_metadata():
    async with Client(mcp) as client:
        listed = (await client.list_prompts()).prompts

    assert {prompt.name for prompt in listed} == set(PROMPT_NAMES)
    for prompt in listed:
        # A host shows the title in its menu and the description under it.
        assert prompt.title
        assert prompt.description
        # One optional argument, so the host can offer the prompt before the
        # user has typed anything.
        assert len(prompt.arguments) == 1
        argument = prompt.arguments[0]
        assert argument.name == "request"
        assert argument.required is False
        assert argument.description


@pytest.mark.parametrize("name", PROMPT_NAMES)
async def test_the_request_is_carried_through_verbatim(name):
    request = "Ann and Bo, two jobs, keep the total cost down"

    with_request = await _prompt_text(name, {"request": request})
    without_request = await _prompt_text(name)

    assert request in with_request
    assert "Translate it into a problem document" in with_request
    # Nothing is invented when the user gave no words of their own.
    assert "The user's request" not in without_request
    assert EXAMPLE_HEADING in with_request
    assert EXAMPLE_HEADING in without_request


@pytest.mark.parametrize("name", PROMPT_NAMES)
async def test_the_embedded_example_is_the_one_the_module_holds(name):
    text = await _prompt_text(name)

    assert _example_json(text) == prompts.EXAMPLES[name]


@pytest.mark.parametrize("name", PROMPT_NAMES)
async def test_the_embedded_example_solves_to_a_proven_optimum(name):
    # The example an agent copies must parse against the schema and actually
    # solve, not merely look like a document.
    text = await _prompt_text(name)
    problem = OptimizationProblem.model_validate(_example_json(text))

    assert problem.solver.backend == "exact"

    result = server.get_state().service.solve(problem)

    assert result.status == "success"
    assert result.optimality_proven is True
    assert result.solutions
    assert result.solutions[0].hard_constraints_satisfied is True
    assert result.solutions[0].objective_value == PROVEN_OPTIMA[name]
    assert result.solutions[0].soft_violation_score == 0.0


@pytest.mark.parametrize("name", PROMPT_NAMES)
def test_counting_rules_are_written_as_cardinality_constraints(name):
    example = prompts.EXAMPLES[name]

    assert example["version"] == EXAMPLE_VERSIONS[name]
    if example["version"] == "1.2":
        # Every rule only counts chosen variables, so none is a linear one;
        # constraints is still present because the schema requires it.
        assert example["constraints"] == []
        assert example["cardinality_constraints"]
    else:
        assert "cardinality_constraints" not in example


@pytest.mark.parametrize("name", PROMPT_NAMES)
async def test_the_guidance_names_the_tools_and_no_configuration_value(name):
    text = await _prompt_text(name)

    for tool in NAMED_TOOLS:
        assert tool in text
        # The server instructions describe every tool a prompt points at.
        assert tool in server.SERVER_INSTRUCTIONS
    assert "annealbridge://schema" in text
    # The one rule that costs a round trip when learned from an error.
    assert '"version": "1.1"' in text
    # Same rule as the server instructions and recommended_action: no
    # setting, no limit, nothing that goes stale when a value changes.
    assert "ANNEALBRIDGE_" not in text


@pytest.mark.parametrize("name", PROMPT_NAMES)
async def test_the_guidance_runs_the_recommended_local_backend_without_asking(name):
    """Same rule as the modeling guide's "Choosing solver.backend"."""
    text = " ".join((await _prompt_text(name)).split())

    assert (
        "call recommend_backend and run its first usable entry without asking "
        "when that is a local backend"
    ) in text
    assert "Ask first only before a remote backend" in text
    assert "ask which to run" not in text
    assert "that optimality was proven" in text


@pytest.mark.parametrize("name", PROMPT_NAMES)
async def test_the_answer_rules_are_in_the_prompt_and_in_the_instructions(name):
    """Hosts differ in whether they offer prompts, so the rules live in the
    instructions; an agent that starts from a prompt gets the same ones, and
    so does one whose host shows it only the solve_optimization tool."""
    async with Client(mcp) as client:
        tools = {tool.name: tool for tool in (await client.list_tools()).tools}
    text = " ".join((await _prompt_text(name)).split())
    instructions = " ".join(server.SERVER_INSTRUCTIONS.split())
    description = " ".join(tools["solve_optimization"].description.split())

    for phrase in ANSWER_RULE_PHRASES:
        assert phrase in text, phrase
        assert phrase in instructions, phrase
        assert phrase in description, phrase


@pytest.mark.parametrize("name", PROMPT_NAMES)
async def test_the_prompt_does_not_overstate_an_infeasible_result(name):
    """The advice on what to relax never comes without the rule on what may be
    claimed: only a proven infeasibility is "no solution"."""
    text = " ".join((await _prompt_text(name)).split())

    claim = "Only when infeasibility_proven is true may you say that no solution exists"
    assert claim in text
    assert "none was found this time, which proves nothing" in text
    assert text.index(claim) < text.index("a lead, not a proven cause")


async def test_schedule_jobs_teaches_order_without_comparing_start_times():
    text = " ".join((await _prompt_text("schedule_jobs")).split())

    assert '"A starts at t or later" and "B starts before t + d"' in text
    assert "Never compare weighted sums of start times" in text
    assert "annealbridge://examples/factory_scheduling" in text


async def test_the_schedule_jobs_example_solves_through_the_tool():
    """What an agent does with the prompt: read it, send the document on."""
    async with Client(mcp) as client:
        prompt = await client.get_prompt("schedule_jobs")
        document = _example_json(prompt.messages[0].content.text)
        # In full: the document has hard rules only, and each is checked below.
        call = await client.call_tool(
            "solve_optimization", {"problem": document, "detail": "full"}
        )

    assert not call.is_error
    result = call.structured_content
    assert result["status"] == "success"
    assert result["optimality_proven"] is True
    assert result["warnings"] == []
    best, runner_up = result["solutions"][:2]
    assert best["objective_value"] == PROVEN_OPTIMA["schedule_jobs"]
    # The optimum is unique, so the schedule itself is known too.
    assert runner_up["objective_value"] > best["objective_value"]
    assert {name for name, value in best["variables"].items() if value} == {
        "table_cut_0",
        "chair_cut_1",
        "chair_paint_3",
    }
    assert len(best["constraint_evaluations"]) == len(
        document["cardinality_constraints"]
    )
    assert all(entry["satisfied"] for entry in best["constraint_evaluations"])


@pytest.mark.parametrize("scale", [1, 10])
async def test_rules_without_a_score_solve_the_way_the_answer_rules_say(scale):
    """The empty objective is accepted, and only the ratio of the weights
    decides: bo's stressed wish (2) wins over ann's ordinary one (1)."""

    def rule(id, variables, operator, rhs, weight=None):
        entry = {"id": id, "type": "hard", "variables": variables}
        entry |= {"operator": operator, "rhs": rhs}
        return entry if weight is None else entry | {"type": "soft", "weight": weight}

    names = ("ann_monday", "ann_tuesday", "bo_monday", "bo_tuesday")
    document = {
        "version": "1.2",
        "name": "rules_only",
        "variables": [{"name": name, "type": "binary"} for name in names],
        "objective": {"direction": "minimize", "linear_terms": []},
        "constraints": [],
        "cardinality_constraints": [
            rule("monday_covered", ["ann_monday", "bo_monday"], "==", 1),
            rule("tuesday_covered", ["ann_tuesday", "bo_tuesday"], "==", 1),
            rule("ann_at_most_one", ["ann_monday", "ann_tuesday"], "<=", 1),
            rule("bo_at_most_one", ["bo_monday", "bo_tuesday"], "<=", 1),
            rule("ann_rather_not_monday", ["ann_monday"], "<=", 0, 1 * scale),
            rule("bo_rather_not_monday", ["bo_monday"], "<=", 0, 2 * scale),
        ],
        "solver": {"backend": "exact"},
    }
    async with Client(mcp) as client:
        call = await client.call_tool("solve_optimization", {"problem": document})

    result = call.structured_content
    assert result["status"] == "success"
    assert result["optimality_proven"] is True
    best = result["solutions"][0]
    assert {name for name, value in best["variables"].items() if value} == {
        "ann_monday",
        "bo_tuesday",
    }


async def test_equal_violation_rates_leave_the_closest_candidate_to_explain():
    """Why the infeasible rule has a second half: two people working one shift
    each cannot cover three, and no constraint stands out in the rates."""
    days = ("monday", "tuesday", "wednesday")
    people = ("ann", "bo")
    rules = [
        {
            "id": f"{day}_covered",
            "type": "hard",
            "variables": [f"{person}_{day}" for person in people],
            "operator": "==",
            "rhs": 1,
        }
        for day in days
    ] + [
        {
            "id": f"{person}_at_most_one",
            "type": "hard",
            "variables": [f"{person}_{day}" for day in days],
            "operator": "<=",
            "rhs": 1,
        }
        for person in people
    ]
    document = {
        "version": "1.2",
        "name": "too_few_people",
        "variables": [
            {"name": f"{person}_{day}", "type": "binary"}
            for person in people
            for day in days
        ],
        "objective": {"direction": "minimize", "linear_terms": []},
        "constraints": [],
        "cardinality_constraints": rules,
        "solver": {"backend": "exact"},
    }
    # In full: a constraint no candidate broke would break the tie, and the
    # compact view leaves its rate out.
    async with Client(mcp) as client:
        call = await client.call_tool(
            "solve_optimization", {"problem": document, "detail": "full"}
        )

    result = call.structured_content
    assert result["status"] == "infeasible"
    assert result["infeasibility_proven"] is True
    diagnostics = result["infeasibility"]
    rates = {entry["violated_fraction"] for entry in diagnostics["hard_violation_rates"]}
    assert len(diagnostics["hard_violation_rates"]) == len(rules)
    assert len(rates) == 1
    broken = [
        entry["constraint_id"]
        for entry in diagnostics["closest_candidate"]["constraint_evaluations"]
        if not entry["satisfied"]
    ]
    assert len(broken) == 1
