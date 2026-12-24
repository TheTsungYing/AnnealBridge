"""What ``solve_optimization`` reports of a result, and how long that gets.

The core lists every constraint and every variable of every returned
solution. Over MCP the default is the compact view, which leaves out the
satisfied hard constraints, the variables that are 0 and, for an infeasible
result, the violation rates that are 0; ``detail: "full"``
returns the core's result as it is. The first half checks the view itself,
the second what reaches a real client: the default, the refusal of any other
value, the published schemas, and the size of the answer for a small and a
large roster, because a host that finds an answer too long does not show it
to the model (Claude Code saved the two-week roster below to a file and the
model never saw the roster it had asked for).
"""

import copy
import json

import pytest
from mcp import Client

from annealbridge.interfaces.mcp import mcp, server
from annealbridge.interfaces.mcp.result_view import view_result
from annealbridge.models import OptimizationProblem, SolveResult
from annealbridge.models.solution import (
    ClosestCandidate,
    ConstraintEvaluation,
    HardViolationRate,
    InfeasibilityDiagnostics,
    Solution,
    SolveAttempt,
    SolveError,
)
from annealbridge.validation import expand_problem, validate_solution

pytestmark = pytest.mark.anyio


# ---------------------------------------------------------------------------
# The view itself
# ---------------------------------------------------------------------------


def _evaluation(id: str, type: str, satisfied: bool) -> ConstraintEvaluation:
    return ConstraintEvaluation(
        constraint_id=id,
        constraint_type=type,
        satisfied=satisfied,
        actual_value=1.0,
        operator="<=",
        expected_value=1.0 if satisfied else 0.0,
        violation_amount=0.0 if satisfied else 1.0,
        weighted_penalty=None if type == "hard" else float(not satisfied),
    )


# Interleaved, so that keeping the order is not the same as sorting by type.
VARIABLES = {"zero": 0, "chosen": 1, "count": 3, "below": -2, "also_zero": 0}
FEASIBLE_EVALUATIONS = [
    _evaluation("soft_broken", "soft", False),
    _evaluation("hard_first", "hard", True),
    _evaluation("soft_met", "soft", True),
    _evaluation("hard_second", "hard", True),
]
INFEASIBLE_EVALUATIONS = [
    _evaluation("hard_met", "hard", True),
    _evaluation("hard_broken", "hard", False),
    _evaluation("soft_met", "soft", True),
    _evaluation("hard_broken_too", "hard", False),
]


# (constraint id, candidates that broke it), out of three; again interleaved.
RATES = [
    ("hard_met", 0),
    ("hard_broken", 1),
    ("hard_met_too", 0),
    ("hard_broken_too", 3),
]


def _solution(rank: int) -> Solution:
    return Solution(
        rank=rank,
        variables=dict(VARIABLES),
        objective_value=4.0,
        soft_violation_score=1.0,
        ranking_score=5.0,
        energy=-3.5,
        sample_count=2,
        source="solver",
        hard_constraints_satisfied=True,
        constraint_evaluations=list(FEASIBLE_EVALUATIONS),
    )


def _attempt() -> SolveAttempt:
    return SolveAttempt(
        attempt=1,
        penalty=2.0,
        samples_received=4,
        unique_samples=3,
        feasible_samples=2,
        compile_ms=0.5,
    )


def _success() -> SolveResult:
    return SolveResult(
        status="success",
        backend="exact",
        objective_direction="minimize",
        solutions=[_solution(1), _solution(2)],
        attempts=[_attempt()],
        optimality_proven=True,
        warnings=[SolveError(code="SEED_IGNORED", message="ignored")],
        message="done",
        elapsed_ms=1.5,
        annealbridge_version="1",
    )


def _infeasible() -> SolveResult:
    return SolveResult(
        status="infeasible",
        backend="exact",
        objective_direction="minimize",
        solutions=[],
        attempts=[_attempt()],
        infeasibility_proven=True,
        infeasibility=InfeasibilityDiagnostics(
            closest_candidate=ClosestCandidate(
                variables=dict(VARIABLES),
                hard_violation_total=2.0,
                constraint_evaluations=list(INFEASIBLE_EVALUATIONS),
            ),
            hard_violation_rates=[
                HardViolationRate(
                    constraint_id=id,
                    violated_candidates=count,
                    candidates=3,
                    violated_fraction=count / 3,
                )
                for id, count in RATES
            ],
        ),
    )


def _invalid() -> SolveResult:
    return SolveResult(
        status="invalid_problem",
        backend=None,
        objective_direction=None,
        solutions=[],
        attempts=[],
        errors=[SolveError(code="UNKNOWN_FIELD", message="no such field", path="x")],
    )


RESULTS = {"success": _success, "infeasible": _infeasible, "invalid": _invalid}


def _ids(evaluations) -> list[str]:
    return [evaluation.constraint_id for evaluation in evaluations]


def test_compact_keeps_the_soft_constraints_in_order():
    for solution in view_result(_success(), "compact").solutions:
        # The kept entries are the core's own, met and broken wishes alike.
        assert solution.constraint_evaluations == [
            FEASIBLE_EVALUATIONS[0],
            FEASIBLE_EVALUATIONS[2],
        ]


def test_compact_keeps_the_nonzero_variables_in_order():
    for solution in view_result(_success(), "compact").solutions:
        assert list(solution.variables.items()) == [
            ("chosen", 1),
            ("count", 3),
            # Not 0, so listed: an integer variable may go below it.
            ("below", -2),
        ]


def test_compact_shortens_the_closest_candidate_and_keeps_what_it_breaks():
    closest = view_result(_infeasible(), "compact").infeasibility.closest_candidate

    assert _ids(closest.constraint_evaluations) == [
        "hard_broken",
        "soft_met",
        "hard_broken_too",
    ]
    assert list(closest.variables) == ["chosen", "count", "below"]


def test_compact_keeps_the_rates_above_zero_in_order():
    core = _infeasible().infeasibility.hard_violation_rates

    rates = view_result(_infeasible(), "compact").infeasibility.hard_violation_rates

    # One broken by a single candidate stays, and the kept entries are the
    # core's own.
    assert [(r.constraint_id, r.violated_candidates) for r in rates] == [
        ("hard_broken", 1),
        ("hard_broken_too", 3),
    ]
    assert rates == [core[1], core[3]]


def test_full_keeps_the_rates_that_are_zero():
    rates = view_result(_infeasible(), "full").infeasibility.hard_violation_rates

    assert [(r.constraint_id, r.violated_candidates) for r in rates] == RATES


@pytest.mark.parametrize("make", RESULTS.values(), ids=RESULTS)
def test_compact_changes_nothing_but_the_shortened_lists(make):
    """Every other field is the core's."""

    def without_the_lists(content: dict) -> dict:
        assignments = list(content["solutions"])
        if content["infeasibility"] is not None:
            del content["infeasibility"]["hard_violation_rates"]
            assignments.append(content["infeasibility"]["closest_candidate"])
        for assignment in assignments:
            del assignment["variables"], assignment["constraint_evaluations"]
        return content

    viewed = view_result(make(), "compact").model_dump(mode="json")

    assert viewed.pop("detail") == "compact"
    assert without_the_lists(viewed) == without_the_lists(
        make().model_dump(mode="json")
    )


@pytest.mark.parametrize("make", RESULTS.values(), ids=RESULTS)
def test_full_is_the_core_result_field_by_field(make):
    viewed = view_result(make(), "full")
    expected = make().model_dump_json()

    assert isinstance(viewed, SolveResult)
    # As text, so the order of fields and entries is compared as well.
    assert viewed.model_dump_json(exclude={"detail"}) == expected
    assert viewed.detail == "full"


@pytest.mark.parametrize("detail", ["compact", "full"])
@pytest.mark.parametrize("make", RESULTS.values(), ids=RESULTS)
def test_the_core_result_is_not_modified(make, detail):
    result = make()

    viewed = view_result(result, detail)

    assert result == make()
    assert type(result) is SolveResult
    assert not hasattr(result, "detail")
    assert viewed is not result


# ---------------------------------------------------------------------------
# What a client gets
# ---------------------------------------------------------------------------


# One soft constraint, two hard ones; the optimum takes b and leaves a.
SMALL_PROBLEM = {
    "version": "1.2",
    "name": "small",
    "variables": [{"name": name, "type": "binary"} for name in ("a", "b")],
    "objective": {
        "direction": "maximize",
        "linear_terms": [
            {"variable": "a", "coefficient": 1},
            {"variable": "b", "coefficient": 5},
        ],
    },
    "constraints": [],
    "cardinality_constraints": [
        {"id": "one", "type": "hard", "variables": ["a", "b"], "operator": "==", "rhs": 1},
        {"id": "a_wish", "type": "soft", "weight": 1, "variables": ["a"], "operator": "==", "rhs": 1},
        {"id": "not_both", "type": "hard", "variables": ["a", "b"], "operator": "<=", "rhs": 1},
    ],
    "solver": {"backend": "exact"},
}


async def _solve(problem: dict, **arguments: object):
    async with Client(mcp) as client:
        return await client.call_tool(
            "solve_optimization", {"problem": problem, **arguments}
        )


def _content(call) -> dict:
    """The structured content, once the text is known to say the same."""
    assert call.is_error is False, call.content
    (text,) = call.content
    assert json.loads(text.text) == call.structured_content
    return call.structured_content


async def test_a_call_that_names_no_detail_is_compact():
    default = _content(await _solve(SMALL_PROBLEM))
    compact = _content(await _solve(SMALL_PROBLEM, detail="compact"))

    for content in (default, compact):
        assert content["detail"] == "compact"
        best = content["solutions"][0]
        assert best["variables"] == {"b": 1}
        assert [e["constraint_id"] for e in best["constraint_evaluations"]] == [
            "a_wish"
        ]
        assert best["hard_constraints_satisfied"] is True


async def test_full_brings_back_every_constraint_and_every_variable():
    content = _content(await _solve(SMALL_PROBLEM, detail="full"))

    assert content["detail"] == "full"
    best = content["solutions"][0]
    assert best["variables"] == {"a": 0, "b": 1}
    assert [e["constraint_id"] for e in best["constraint_evaluations"]] == [
        "one",
        "a_wish",
        "not_both",
    ]


@pytest.mark.parametrize("value", ["summary", "", "FULL", None, True, 1, ["full"]])
async def test_any_other_detail_is_refused_and_the_message_names_both(
    monkeypatch, value
):
    solved = []
    monkeypatch.setattr(
        server.get_state().service, "solve", lambda *args, **kwargs: solved.append(1)
    )

    call = await _solve(SMALL_PROBLEM, detail=value)

    assert call.is_error is True
    assert call.structured_content is None
    text = call.content[0].text
    assert "detail" in text
    assert "'compact'" in text and "'full'" in text
    assert solved == []


@pytest.mark.parametrize("arguments", [{}, {"detail": "full"}])
async def test_every_status_carries_the_detail_it_used(arguments):
    unknown_field = {**SMALL_PROBLEM, "not_a_field": 1}
    unknown_variable = copy.deepcopy(SMALL_PROBLEM)
    unknown_variable["objective"]["linear_terms"][0]["variable"] = "ghost"
    infeasible = copy.deepcopy(SMALL_PROBLEM)
    infeasible["cardinality_constraints"][2]["rhs"] = 0
    remote = {**SMALL_PROBLEM, "solver": {"backend": "dwave_qpu"}}

    for problem, status in (
        (unknown_field, "invalid_problem"),
        (unknown_variable, "invalid_problem"),
        (infeasible, "infeasible"),
        (remote, "backend_unavailable"),
    ):
        content = _content(await _solve(problem, **arguments))
        assert content["status"] == status
        assert content["detail"] == arguments.get("detail", "compact")
        assert content["solutions"] == []


async def test_an_infeasible_result_still_names_every_rule_that_was_broken():
    problem = copy.deepcopy(SMALL_PROBLEM)
    problem["cardinality_constraints"][2]["rhs"] = 0
    # A rule no assignment can break, so one rate is 0.
    problem["cardinality_constraints"].append(
        {"id": "never", "type": "hard", "variables": ["a", "b"], "operator": "<=", "rhs": 2}
    )

    compact = _content(await _solve(problem))["infeasibility"]
    full = _content(await _solve(problem, detail="full"))["infeasibility"]

    every_rate = full["hard_violation_rates"]
    assert [rate["constraint_id"] for rate in every_rate] == ["one", "not_both", "never"]
    assert every_rate[2]["violated_candidates"] == 0
    assert compact["hard_violation_rates"] == every_rate[:2]
    # The rule broken most often is found in the compact view as in the full.
    assert all(rate["violated_candidates"] > 0 for rate in every_rate[:2])
    evaluations = full["closest_candidate"]["constraint_evaluations"]
    assert len(evaluations) == 4
    kept = compact["closest_candidate"]["constraint_evaluations"]
    assert kept == [
        e for e in evaluations if e["constraint_type"] == "soft" or not e["satisfied"]
    ]
    assert [e["constraint_type"] for e in kept if not e["satisfied"]].count("hard") == 1


async def test_the_published_schemas_describe_detail_and_the_compact_lists():
    async with Client(mcp) as client:
        tools = {tool.name: tool for tool in (await client.list_tools()).tools}
    solve = tools["solve_optimization"]

    argument = solve.input_schema["properties"]["detail"]
    assert argument["enum"] == ["compact", "full"]
    assert argument["default"] == "compact"
    assert "detail" not in solve.input_schema["required"]
    for part in ("satisfied hard constraints", "whose value is 0", "every variable"):
        assert part in argument["description"]

    output = solve.output_schema
    assert output["properties"]["detail"]["enum"] == ["compact", "full"]
    assert "detail" in output["required"]
    described = output["properties"]["detail"]["description"]
    assert "leaves out the hard constraints that are satisfied" in described
    assert "a variable not listed is 0" in described
    # No field may still promise an entry per constraint without saying that
    # the default view has fewer.
    models = {model["title"]: model for model in output["$defs"].values()}
    for title in ("Solution", "ClosestCandidate"):
        for field in ("variables", "constraint_evaluations"):
            description = models[title]["properties"][field]["description"]
            assert "in the compact view" in description, (title, field)
    rates = models["InfeasibilityDiagnostics"]["properties"]["hard_violation_rates"]
    assert "in the compact view only those at least one candidate broke" in (
        rates["description"]
    )
    # Only this tool has the argument, and only its result the field.
    for name, tool in tools.items():
        if name != "solve_optimization":
            assert "detail" not in tool.input_schema["properties"], name
            assert "detail" not in tool.output_schema["properties"], name


# ---------------------------------------------------------------------------
# How long the answer is
# ---------------------------------------------------------------------------


# Claude Code saves a text result longer than this to a file and shows the
# model only the beginning of it. https://code.claude.com/docs/en/mcp, read on
# 2026-12-24.
CLAUDE_CODE_RESULT_CHARS = 50_000

# Budgets for an answer, held against the longer of its two forms. Up to mcp
# 2.2 that is the text, which the SDK indents; from 2.4 the text is compact
# JSON and about a third shorter, so these hold there with more room. Measured
# as indented text: 12,200 characters for the week; 7,000 and 28,100 for the
# two weeks with one and with five solutions; 26,300 for the two weeks when
# nobody may work more than one shift, which no roster satisfies.
WEEK_CHARS = 15_000
TWO_WEEKS_ONE_SOLUTION_CHARS = 15_000
TWO_WEEKS_DEFAULT_CHARS = 32_000
TWO_WEEKS_INFEASIBLE_CHARS = 30_000

PEOPLE = [f"p{number:02d}" for number in range(1, 13)]
DAYS = list(range(1, 15))
NEED = {"day": 3, "night": 2}


def _planted_roster() -> dict[tuple[str, int], str]:
    """``(person, day) -> shift``: five places a day, handed round the twelve
    people in turn. Everybody then rests at least one day between two shifts
    and works five or six of them."""
    shifts = [shift for shift, need in NEED.items() for _ in range(need)]
    return {
        (PEOPLE[(len(shifts) * index + place) % len(PEOPLE)], day): shift
        for index, day in enumerate(DAYS)
        for place, shift in enumerate(shifts)
    }


def _two_week_roster(**solver: object) -> dict:
    """Twelve people, fourteen days, two shifts, written with templates.

    The days people cannot work and those they would like off are picked from
    the days the planted roster leaves them free, so it satisfies all of it.
    """
    planted = _planted_roster()
    free = [(p, d) for p in PEOPLE for d in DAYS if (p, d) not in planted]
    away = free[3::7][:13]
    wishes = [pair for pair in free[5::8] if pair not in away][:10]
    any_shift = [{"for_each": ["s in shift"], "variable": "x[p,d,s]"}]

    def pairs(name: str, chosen: list[tuple[str, int]]) -> dict:
        rows = [{"key": list(pair), "value": 1} for pair in chosen]
        return {"name": name, "indices": ["person", "day"], "default": 0, "values": rows}

    def rule(id, for_each, variables, operator, rhs, **rest) -> dict:
        entry = {"id": id, "type": "hard", "for_each": for_each, "variables": variables}
        return entry | {"operator": operator, "rhs": rhs} | rest

    person_day = ["p in person", "d in day"]
    return {
        "version": "1.3",
        "name": "two_week_roster",
        "index_sets": [
            {"name": "person", "elements": PEOPLE},
            {"name": "day", "elements": DAYS, "order": "linear"},
            {"name": "shift", "elements": list(NEED)},
        ],
        "parameters": [
            {
                "name": "need",
                "indices": ["shift"],
                "values": [{"key": [s], "value": n} for s, n in NEED.items()],
            },
            {
                "name": "is_night",
                "indices": ["shift"],
                "values": [{"key": [s], "value": int(s == "night")} for s in NEED],
            },
            {
                "name": "has_next_day",
                "indices": ["day"],
                "default": 1,
                "values": [{"key": [DAYS[-1]], "value": 0}],
            },
            pairs("away", away),
            pairs("wants_off", wishes),
        ],
        "variable_families": [
            {"name": "x", "indices": ["person", "day", "shift"], "type": "binary"}
        ],
        "variables": [],
        "objective": {"direction": "minimize", "linear_terms": []},
        "constraints": [],
        "cardinality_constraint_templates": [
            rule(
                "covered",
                ["d in day", "s in shift"],
                [{"for_each": ["p in person"], "variable": "x[p,d,s]"}],
                "==",
                "need[s]",
            ),
            rule("one_shift_a_day", person_day, any_shift, "<=", 1),
            rule(
                "rest_after_night",
                person_day,
                [
                    {
                        "for_each": ["s in shift"],
                        "where": ["is_night[s] == 1"],
                        "variable": "x[p,d,s]",
                    },
                    {
                        "for_each": ["s in shift"],
                        "where": ["is_night[s] == 0"],
                        "variable": "x[p,d+1,s]",
                    },
                ],
                "<=",
                1,
                where=["has_next_day[d] == 1"],
            ),
            rule(
                "at_most_six_shifts",
                ["p in person"],
                [{"for_each": ["d in day", "s in shift"], "variable": "x[p,d,s]"}],
                "<=",
                6,
            ),
            rule(
                "not_when_away",
                person_day,
                any_shift,
                "==",
                0,
                where=["away[p,d] == 1"],
            ),
            rule(
                "day_off_wish",
                person_day,
                any_shift,
                "<=",
                0,
                where=["wants_off[p,d] == 1"],
                type="soft",
                weight=1,
            ),
        ],
        "solver": {
            "backend": "simulated_annealing",
            "num_reads": 10,
            "seed": 1,
            **solver,
        },
    }


def _chars(call) -> dict[str, int]:
    """Characters of the two forms a result travels in."""
    return {
        "text": len(call.content[0].text),
        "structured": len(json.dumps(call.structured_content, ensure_ascii=False)),
    }


def test_the_two_week_roster_is_feasible_by_construction():
    expansion = expand_problem(OptimizationProblem.model_validate(_two_week_roster()))
    assert expansion.errors == ()
    problem = expansion.problem
    planted = _planted_roster()
    sample = {
        f"x[{person},{day},{shift}]": int(planted.get((person, day)) == shift)
        for person in PEOPLE
        for day in DAYS
        for shift in NEED
    }

    judged = validate_solution(problem, sample)

    assert len(sample) == len(problem.variables) == 336
    assert len(judged.evaluations) == 387
    assert sum(e.constraint_type == "soft" for e in judged.evaluations) == 10
    assert judged.feasible is True
    assert judged.soft_violation_score == 0.0


async def test_the_week_roster_answer_stays_short(load_example):
    call = await _solve(load_example("shift_scheduling_week.json"))

    content = _content(call)
    assert content["status"] == "success"
    assert len(content["solutions"]) == 5
    sizes = _chars(call)
    assert max(sizes.values()) <= WEEK_CHARS, sizes


@pytest.mark.parametrize(
    ("solver", "solutions", "budget"),
    [
        ({"top_k": 1}, 1, TWO_WEEKS_ONE_SOLUTION_CHARS),
        ({}, 5, TWO_WEEKS_DEFAULT_CHARS),
    ],
    ids=["one-solution", "default-top-k"],
)
async def test_the_two_week_roster_answer_reaches_the_model(solver, solutions, budget):
    problem = _two_week_roster(**solver)

    call = await _solve(problem)

    content = _content(call)
    assert content["status"] == "success"
    assert len(content["solutions"]) == solutions
    for solution in content["solutions"]:
        # The whole roster is there, 70 places, and every wish.
        assert sum(solution["variables"].values()) == 14 * sum(NEED.values())
        assert len(solution["constraint_evaluations"]) == 10
    sizes = _chars(call)
    assert max(sizes.values()) <= budget < CLAUDE_CODE_RESULT_CHARS, sizes


async def test_the_infeasible_two_week_roster_answer_reaches_the_model():
    problem = _two_week_roster()
    (limit,) = [
        template
        for template in problem["cardinality_constraint_templates"]
        if template["id"] == "at_most_six_shifts"
    ]
    # Twelve people for 70 places: nobody can fill them with one shift each.
    limit["rhs"] = 1

    call = await _solve(problem)

    content = _content(call)
    assert content["status"] == "infeasible"
    diagnostics = content["infeasibility"]
    # The rates name the limit for all twelve people, and only broken rules.
    rates = diagnostics["hard_violation_rates"]
    assert {f"at_most_six_shifts[{person}]" for person in PEOPLE} <= {
        rate["constraint_id"] for rate in rates
    }
    assert all(rate["violated_candidates"] > 0 for rate in rates)
    assert diagnostics["closest_candidate"]["variables"]
    sizes = _chars(call)
    assert max(sizes.values()) <= TWO_WEEKS_INFEASIBLE_CHARS, sizes


async def test_the_full_two_week_roster_is_what_the_default_avoids():
    """One solution in full is already over the limit, which is why compact
    is the default and why the document need not be rewritten to get it."""
    call = await _solve(_two_week_roster(top_k=1), detail="full")

    (solution,) = _content(call)["solutions"]
    assert len(solution["constraint_evaluations"]) == 387
    assert len(solution["variables"]) == 336
    assert _chars(call)["text"] > CLAUDE_CODE_RESULT_CHARS
