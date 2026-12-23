"""Every shipped example through the full service pipeline.

The examples ``annealbridge example`` prints and the MCP server serves are
what a new user runs first, so each must solve on the backend its own
``solver`` block names, reach the optimum its description states, and
satisfy every hard constraint. Read from the packaged copies (the ones an
installed wheel has); ``tests/mcp/test_resources.py`` holds them equal to
the repository's ``examples/``.
"""

import itertools

import pytest

from annealbridge.interfaces.bundled_examples import example_names, example_text
from annealbridge.models import OptimizationProblem
from annealbridge.orchestration import OptimizationService
from annealbridge.validation import expand_problem
from annealbridge.validation.solution_validator import validate

# The optimum each example's description states.
OPTIMA = {
    "knapsack": 17.0,
    "integer_knapsack": 34.0,
    "assignment": 8.0,
    "tsp": 8.0,
    "shift_scheduling": 7.0,
    "exam_timetabling": 6.0,
    "factory_scheduling": 23.0,
    "tsp_template": 8.0,
    "shift_scheduling_week": 21.0,
}

# shift_scheduling, worked by hand over all 81 ways to give each of the four
# shifts to one of three people. Dislike (mon_day, mon_night, tue_day,
# tue_night): ann 2 5 2 5; ben 3 1 3 1; cal 5 2 1 3.
#   ann, cal, ann, ben: 2 + 2 + 2 + 1 = 7, no rule broken      <-- optimum
#   ann, cal, cal, ben: 6, but cal works mon_night then tue_day (hard rule)
#   ben, cal, cal, ben: 7, the same hard rule broken
#   ann, ben, cal, ben: 5, but ben works mon_night: soft weight 3 -> score 8
#   ann, cal, ben, ben / ben, cal, ann, ben: 8, no rule broken
# Every other feasible roster scores at least 8, so the optimum is unique.
SHIFT_SCHEDULING_OPTIMUM = {
    "ann_mon_day": 1,
    "ann_mon_night": 0,
    "ann_tue_day": 1,
    "ann_tue_night": 0,
    "ben_mon_day": 0,
    "ben_mon_night": 0,
    "ben_tue_day": 0,
    "ben_tue_night": 1,
    "cal_mon_day": 0,
    "cal_mon_night": 1,
    "cal_tue_day": 0,
    "cal_tue_night": 0,
}
# exam_timetabling, checked by brute force over all 4096 assignments of its
# twelve binaries through the solution validator: 12 of them are feasible.
# Inconvenience (mon_am, mon_pm, tue_am): math 1 3 2; physics 2 1 3;
# chemistry 3 2 1; biology 1 3 2. Math, physics and chemistry take three
# different slots; biology avoids chemistry's slot.
#   math mon_am, physics mon_pm, chemistry tue_am, biology mon_pm: 6    <-- optimum
#   the same with biology mon_am: 4, but two exams on mon_am: soft 3 -> 7
#   biology tue_am beside chemistry would score 5 (hard rule broken)
# Every other feasible timetable scores at least 8, so the optimum is unique.
EXAM_TIMETABLING_OPTIMUM = {
    "math_mon_am": 1,
    "math_mon_pm": 0,
    "math_tue_am": 0,
    "physics_mon_am": 0,
    "physics_mon_pm": 1,
    "physics_tue_am": 0,
    "chemistry_mon_am": 0,
    "chemistry_mon_pm": 0,
    "chemistry_tue_am": 1,
    "biology_mon_am": 0,
    "biology_mon_pm": 1,
    "biology_tue_am": 0,
}
# shift_scheduling_week has 84 binaries, too many to enumerate, so its optimum
# is proven by a lower bound that a roster written by hand attains:
# * coverage is a hard rule, so every roster fills 7 * (2 + 1) = 21 places;
# * the least dislike of any person for any shift is 1, so the total dislike is
#   at least 21, and a soft violation can only add to the ranking score;
# * this roster keeps every hard rule, honours every wish and totals 21.
# dan has to work both shifts in any such roster: ann, ben and cal fill at most
# 12 of the 14 day places, eve and fay at most 4 + 2 of the 7 nights.
# (day, day shift, night shift)
SHIFT_SCHEDULING_WEEK_ROSTER = [
    ("mon", ("ann", "ben"), "eve"),
    ("tue", ("ann", "cal"), "eve"),
    ("wed", ("ann", "cal"), "dan"),
    ("thu", ("ann", "cal"), "eve"),
    ("fri", ("ben", "dan"), "eve"),
    ("sat", ("ben", "cal"), "fay"),
    ("sun", ("ben", "dan"), "fay"),
]
# The exhaustive backend's variable limit, which the estimate (slack bits
# included) must stay within.
EXACT_MAX_VARIABLES = 24


def _problem(name: str) -> OptimizationProblem:
    return OptimizationProblem.model_validate_json(example_text(name))


def test_every_shipped_example_has_a_recorded_optimum():
    assert set(OPTIMA) == set(example_names())


@pytest.mark.parametrize("name", example_names())
def test_example_solves_to_its_stated_optimum(name):
    problem = _problem(name)

    result = OptimizationService().solve(problem)

    assert result.status == "success"
    assert result.backend == problem.solver.backend
    best = result.solutions[0]
    assert best.rank == 1
    assert best.hard_constraints_satisfied is True
    assert all(
        evaluation.satisfied
        for evaluation in best.constraint_evaluations
        if evaluation.constraint_type == "hard"
    )
    assert best.objective_value == pytest.approx(OPTIMA[name])


class TestShiftScheduling:
    def test_is_a_binary_version_1_0_document_for_the_exact_backend(self):
        problem = _problem("shift_scheduling")

        assert problem.version == "1.0"
        assert problem.solver.backend == "exact"
        assert len(problem.variables) == 12
        assert {variable.type for variable in problem.variables} == {"binary"}
        hard = [c for c in problem.constraints if c.type == "hard"]
        soft = [c for c in problem.constraints if c.type == "soft"]
        assert len(hard) == 10
        assert len(soft) == 1

    def test_compiled_estimate_fits_the_exact_backend(self):
        result = OptimizationService().validate(_problem("shift_scheduling"))

        assert result.valid is True
        # 12 binaries + 2 slack bits for each "<= 2 shifts" + 1 for each rest
        # rule; the "== 1" coverage constraints need none.
        assert result.estimated_compiled_variables == 21
        assert result.estimated_compiled_variables <= EXACT_MAX_VARIABLES

    def test_optimum_is_proven_and_honours_the_preference(self):
        result = OptimizationService().solve(_problem("shift_scheduling"))

        assert result.status == "success"
        assert result.optimality_proven is True
        best = result.solutions[0]
        assert best.variables == SHIFT_SCHEDULING_OPTIMUM
        assert best.objective_value == pytest.approx(7.0)
        assert best.soft_violation_score == pytest.approx(0.0)
        assert best.ranking_score == pytest.approx(7.0)
        # The unique optimum: the runner-up scores strictly worse.
        assert result.solutions[1].ranking_score > best.ranking_score


class TestExamTimetabling:
    def test_is_a_version_1_2_document_written_in_cardinality_constraints(self):
        problem = _problem("exam_timetabling")

        assert problem.version == "1.2"
        assert problem.solver.backend == "exact"
        assert len(problem.variables) == 12
        assert {variable.type for variable in problem.variables} == {"binary"}
        assert problem.constraints == []
        shapes = [
            (c.type, c.operator, c.rhs) for c in problem.cardinality_constraints
        ]
        assert shapes.count(("hard", "==", 1)) == 4
        assert shapes.count(("hard", "<=", 1)) == 6
        assert shapes.count(("soft", "<=", 1)) == 1

    def test_compiled_estimate_counts_no_slack_for_the_hard_at_most_ones(self):
        result = OptimizationService().validate(_problem("exam_timetabling"))

        assert result.valid is True
        assert result.warnings == []
        # 12 binaries + 1 slack bit for the soft "<= 1" over four variables;
        # the "== 1" constraints need none and each hard "<= 1" is a pairwise
        # penalty with none either.
        assert result.estimated_compiled_variables == 13
        assert result.estimated_compiled_variables <= EXACT_MAX_VARIABLES

    def test_optimum_is_proven_and_every_cardinality_constraint_is_reported(self):
        problem = _problem("exam_timetabling")

        result = OptimizationService().solve(problem)

        assert result.status == "success"
        assert result.optimality_proven is True
        best = result.solutions[0]
        assert best.variables == EXAM_TIMETABLING_OPTIMUM
        assert best.objective_value == pytest.approx(6.0)
        assert best.soft_violation_score == pytest.approx(0.0)
        assert best.ranking_score == pytest.approx(6.0)
        # The unique optimum: the runner-up (biology on mon_am) scores 7.
        assert result.solutions[1].ranking_score > best.ranking_score
        # One evaluation per cardinality constraint, in declaration order,
        # its actual_value the number of chosen variables.
        assert [e.constraint_id for e in best.constraint_evaluations] == [
            c.id for c in problem.cardinality_constraints
        ]
        by_id = {e.constraint_id: e for e in best.constraint_evaluations}
        assert by_id["math_once"].actual_value == pytest.approx(1.0)
        assert by_id["math_physics_chemistry_apart_mon_pm"].actual_value == (
            pytest.approx(1.0)
        )
        assert by_id["small_hall_mon_am"].actual_value == pytest.approx(1.0)
        assert by_id["small_hall_mon_am"].satisfied is True


class TestTspTemplate:
    def test_is_a_version_1_3_document_written_in_templates(self):
        problem = _problem("tsp_template")

        assert problem.version == "1.3"
        assert problem.solver.backend == "exact"
        assert problem.variables == []
        assert problem.constraints == []
        assert problem.template_fields() == [
            "index_sets",
            "parameters",
            "variable_families",
            "objective.quadratic_term_templates",
            "cardinality_constraint_templates",
        ]

    def test_expands_to_the_shape_of_the_tsp_example(self):
        # What the description promises: the tsp example's 16 variables, 48
        # distance terms and 8 constraints (cardinality ones here, linear
        # ones there), with no expansion warning.
        expansion = expand_problem(_problem("tsp_template"))
        tsp = _problem("tsp")

        assert expansion.errors == ()
        assert expansion.warnings == ()
        expanded = expansion.problem
        assert len(expanded.variables) == len(tsp.variables) == 16
        assert (
            len(expanded.objective.quadratic_terms)
            == len(tsp.objective.quadratic_terms)
            == 48
        )
        assert len(expanded.cardinality_constraints) == len(tsp.constraints) == 8


class TestFactoryScheduling:
    """Three jobs, each cut then painted, on one machine per operation."""

    HOURS = 5
    CUT = {"a": 2, "b": 1, "c": 1}
    PAINT = {"a": 1, "b": 2, "c": 1}
    WEIGHT = {"a": 3, "b": 1, "c": 2}

    def schedules(self) -> list[tuple[int, dict[str, int]]]:
        """Every schedule that keeps the rules, judged on the start times
        themselves and not through the document's constraints."""

        def overlap(start: dict, length: dict) -> bool:
            return any(
                start[x] < start[y] + length[y] and start[y] < start[x] + length[x]
                for x, y in itertools.combinations(start, 2)
            )

        found = []
        for times in itertools.product(range(self.HOURS), repeat=6):
            cut = dict(zip("abc", times[:3], strict=True))
            paint = dict(zip("abc", times[3:], strict=True))
            if any(
                paint[j] < cut[j] + self.CUT[j] or paint[j] + self.PAINT[j] > self.HOURS
                for j in "abc"
            ):
                continue
            if overlap(cut, self.CUT) or overlap(paint, self.PAINT):
                continue
            cost = sum(self.WEIGHT[j] * (paint[j] + self.PAINT[j]) for j in "abc")
            chosen = {f"{j}_cut_{cut[j]}" for j in "abc"} | {
                f"{j}_paint_{paint[j]}" for j in "abc"
            }
            found.append((cost, frozenset(chosen)))
        return sorted(found, key=lambda entry: entry[0])

    def test_the_document_accepts_exactly_the_valid_schedules(self):
        problem = _problem("factory_scheduling")
        solver = problem.solver.model_copy(update={"top_k": 100})
        result = OptimizationService().solve(problem.model_copy(update={"solver": solver}))

        assert result.optimality_proven is True
        assert [
            (s.objective_value, frozenset(k for k, v in s.variables.items() if v))
            for s in result.solutions
        ] == self.schedules()
        # The stated optimum is unique.
        costs = [cost for cost, _ in self.schedules()]
        assert costs[0] == OPTIMA["factory_scheduling"] < costs[1]

    def test_precedence_needs_no_slack_and_fits_the_exact_backend(self):
        problem = _problem("factory_scheduling")
        result = OptimizationService().validate(problem)

        assert problem.version == "1.2"
        assert problem.constraints == []
        assert result.valid is True
        assert result.estimated_compiled_variables == len(problem.variables) == 20

    @pytest.mark.parametrize(
        "backend", ["simulated_annealing", "tabu", "simulated_bifurcation"]
    )
    def test_every_local_heuristic_finds_a_schedule(self, backend):
        problem = _problem("factory_scheduling")
        solver = problem.solver.model_copy(update={"backend": backend, "seed": 1})
        result = OptimizationService().solve(problem.model_copy(update={"solver": solver}))

        assert result.status == "success"
        assert result.solutions[0].hard_constraints_satisfied is True


class TestShiftSchedulingWeek:
    """Six people, seven days, two shifts: solved by a heuristic, proven by hand."""

    def solve(self, **preferences):
        problem = _problem("shift_scheduling_week")
        solver = problem.solver.model_copy(update=preferences)
        return OptimizationService().solve(problem.model_copy(update={"solver": solver}))

    def test_is_a_template_document_too_large_for_the_exact_backend(self):
        problem = _problem("shift_scheduling_week")
        expansion = expand_problem(problem)
        validated = OptimizationService().validate(problem)

        assert problem.version == "1.3"
        assert problem.variables == []
        assert problem.constraints == []
        assert expansion.errors == ()
        assert expansion.warnings == ()
        assert len(expansion.problem.variables) == 84
        assert validated.valid is True
        assert validated.warnings == []
        # 84 binaries + 3 slack bits for each "at most 4 shifts"; no other
        # rule needs one.
        assert validated.estimated_compiled_variables == 102
        assert validated.estimated_compiled_variables > EXACT_MAX_VARIABLES
        # A heuristic, so the document pins what makes its answer repeatable.
        assert problem.solver.backend == "tabu"
        assert problem.solver.seed is not None

    def test_no_roster_can_cost_less_than_the_places_to_fill(self):
        """The lower bound, read from the expanded document."""
        problem = expand_problem(_problem("shift_scheduling_week")).problem
        terms = problem.objective.linear_terms
        covered = [
            c for c in problem.cardinality_constraints if c.id.startswith("covered[")
        ]
        counted = [name for c in covered for name in c.variables]

        assert problem.objective.direction == "minimize"
        assert problem.objective.quadratic_terms == []
        # Every variable is in exactly one coverage rule and one cost term.
        assert sorted(counted) == sorted(v.name for v in problem.variables)
        assert sorted(t.variable for t in terms) == sorted(counted)
        assert {(c.type, c.operator) for c in covered} == {("hard", "==")}
        places = sum(c.rhs for c in covered)
        assert places == 21
        cheapest = min(term.coefficient for term in terms)
        assert places * cheapest == OPTIMA["shift_scheduling_week"]

    def test_the_roster_written_by_hand_attains_the_bound(self):
        problem = expand_problem(_problem("shift_scheduling_week")).problem
        sample = {variable.name: 0 for variable in problem.variables}
        for day, day_shift, night_shift in SHIFT_SCHEDULING_WEEK_ROSTER:
            for person in day_shift:
                sample[f"x[{person},{day},day]"] = 1
            sample[f"x[{night_shift},{day},night]"] = 1
        assert len(sample) == 84

        judged = validate(problem, sample)

        assert judged.feasible is True
        assert judged.soft_violation_score == 0.0
        cost = sum(
            term.coefficient * sample[term.variable]
            for term in problem.objective.linear_terms
        )
        assert cost == OPTIMA["shift_scheduling_week"]

    @pytest.mark.parametrize("seed", [2, 3, 4])
    def test_the_optimum_does_not_hang_on_the_shipped_seed(self, seed):
        result = self.solve(seed=seed)

        best = result.solutions[0]
        assert best.hard_constraints_satisfied is True
        assert best.objective_value == pytest.approx(OPTIMA["shift_scheduling_week"])
        assert best.soft_violation_score == pytest.approx(0.0)
        # Proven above by the bound, never claimed by a heuristic.
        assert result.optimality_proven is False

    @pytest.mark.parametrize(
        "backend", ["simulated_annealing", "tabu", "simulated_bifurcation"]
    )
    def test_every_local_heuristic_finds_a_roster(self, backend):
        result = self.solve(backend=backend)

        assert result.status == "success"
        assert result.solutions[0].hard_constraints_satisfied is True
