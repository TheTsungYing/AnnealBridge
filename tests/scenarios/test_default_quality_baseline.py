"""Scenario: the solution quality of the default parameters (regression baseline).

Three mid-size problems with hard constraints, solved the way a caller who
sets nothing but a seed solves them: dict -> ``OptimizationProblem`` ->
``OptimizationService().solve`` with the default backend and every other
solver parameter left at its default.

* ``k60``: a 60-item 0/1 knapsack, one hard ``<=`` (schema 1.1), maximize;
* ``roster140``: 10 people x 14 shifts, 140 binaries, 14 hard cardinality
  ``== 2`` (two people per shift) and 10 hard cardinality ``<= 4`` (at most
  four shifts per person), minimize the assignment cost (schema 1.2);
* ``tsp8``: an 8-city tour, 64 binaries ``x_{city}_{position}``, 16 hard
  ``== 1``, minimize the distance between consecutive positions including
  the way back to the first (schema 1.1).

The optimum of each instance is recomputed here independently of the
solver (dynamic programming, a minimum-cost flow and an enumeration of the
tours), so the constants below cannot drift from the data.

What is pinned:

* the default (``postprocess`` ``"auto"``) gives exactly what
  ``repair_local_search`` gives;
* with post-processing off (``"none"``) the result is ``success`` but
  carries the advisory ``POSTPROCESS_RECOMMENDED``;
* with the default and the same seed the warning is gone, rank 1
  is never worse than without it, and it reaches the quality thresholds
  below;
* every returned solution satisfies the hard constraints;
* on ``simulated_bifurcation`` the knapsack comes back ``infeasible`` with
  the warning while post-processing is off, and ``success`` once it is on.

The instance data are written out as literals: the tests must not depend on
a random number generator's sequence.
"""

import collections
import copy
import itertools

import pytest

from annealbridge.models import OptimizationProblem
from annealbridge.orchestration import OptimizationService

RECOMMENDED = "POSTPROCESS_RECOMMENDED"
ON = "repair_local_search"
OFF = "none"
SEED = 3

# --------------------------------------------------------------------------
# Instance data
# --------------------------------------------------------------------------

K60_WEIGHTS = [
    15, 9, 17, 25, 6, 7, 22, 8, 16, 23, 6, 21, 11, 6, 7, 18, 18, 7, 12, 7,
    22, 18, 6, 23, 8, 12, 25, 25, 23, 6, 23, 23, 17, 6, 12, 6, 22, 9, 14, 18,
    9, 22, 8, 23, 14, 22, 26, 10, 8, 23, 23, 25, 11, 16, 8, 22, 27, 7, 23, 6,
]  # fmt: skip
K60_VALUES = [
    18, 36, 39, 32, 25, 34, 34, 28, 24, 20, 16, 20, 10, 24, 38, 36, 26, 33, 23, 9,
    12, 37, 31, 15, 26, 14, 36, 31, 7, 9, 40, 25, 26, 27, 36, 34, 9, 10, 22, 35,
    9, 8, 24, 33, 23, 29, 27, 6, 34, 27, 15, 12, 36, 8, 18, 23, 13, 20, 30, 30,
]  # fmt: skip
K60_CAPACITY = 200

# ROSTER_COST[person][shift]
ROSTER_COST = [
    [6, 3, 7, 1, 2, 9, 2, 6, 1, 9, 4, 1, 2, 7],
    [7, 2, 4, 2, 9, 7, 1, 2, 4, 1, 7, 1, 4, 1],
    [9, 3, 5, 7, 3, 9, 2, 5, 9, 3, 2, 4, 6, 2],
    [9, 2, 1, 4, 8, 9, 7, 6, 8, 8, 6, 5, 4, 3],
    [4, 2, 5, 9, 8, 6, 8, 5, 2, 2, 9, 7, 3, 6],
    [3, 8, 7, 1, 2, 9, 6, 6, 6, 8, 8, 2, 2, 5],
    [8, 2, 1, 5, 8, 5, 7, 6, 1, 8, 6, 3, 2, 8],
    [1, 4, 5, 3, 4, 7, 7, 8, 2, 3, 8, 7, 9, 5],
    [3, 7, 9, 5, 7, 6, 7, 4, 3, 2, 3, 3, 4, 4],
    [1, 8, 3, 5, 5, 1, 3, 7, 9, 6, 6, 3, 9, 1],
]
ROSTER_PEOPLE = 10
ROSTER_SHIFTS = 14
ROSTER_PER_SHIFT = 2
ROSTER_MAX_PER_PERSON = 4

# TSP8_DISTANCE[a][b], symmetric, zero diagonal.
TSP8_DISTANCE = [
    [0, 65, 36, 28, 55, 56, 21, 47],
    [65, 0, 86, 73, 10, 47, 82, 48],
    [36, 86, 0, 62, 76, 55, 22, 46],
    [28, 73, 62, 0, 66, 80, 42, 71],
    [55, 10, 76, 66, 0, 40, 73, 40],
    [56, 47, 55, 80, 40, 0, 63, 10],
    [21, 82, 22, 42, 73, 63, 0, 53],
    [47, 48, 46, 71, 40, 10, 53, 0],
]
TSP8_CITIES = 8

# Known optima, each recomputed by a test below.
K60_OPTIMUM = 667  # maximize
ROSTER_OPTIMUM = 48  # minimize
TSP8_OPTIMUM = 250  # minimize

# --------------------------------------------------------------------------
# Quality thresholds for rank 1 with post-processing on.
#
# Measured on Windows / Python 3.12 over 20 seeds (0-19), default
# parameters plus solver.postprocess = repair_local_search:
#   simulated_annealing:   k60 648-666, roster140 48-49, tsp8 250-303;
#   simulated_bifurcation: k60 always 565.
# Each threshold sits below the worst observed value so that a regression
# in the default path fails here while ordinary seed-to-seed variation does
# not.
# --------------------------------------------------------------------------
K60_SA_MIN = 0.90 * K60_OPTIMUM  # 600.3; observed minimum 648
ROSTER_SA_MAX = 1.15 * ROSTER_OPTIMUM  # 55.2; observed maximum 49
TSP8_SA_MAX = 1.30 * TSP8_OPTIMUM  # 325.0; observed maximum 303
K60_SB_MIN = 0.80 * K60_OPTIMUM  # 533.6; observed 565 on every seed


# --------------------------------------------------------------------------
# Problem documents
# --------------------------------------------------------------------------


def k60_document() -> dict:
    return {
        "version": "1.1",
        "name": "k60",
        "variables": [{"name": f"x{i}", "type": "binary"} for i in range(60)],
        "objective": {
            "direction": "maximize",
            "linear_terms": [
                {"variable": f"x{i}", "coefficient": value}
                for i, value in enumerate(K60_VALUES)
            ],
        },
        "constraints": [
            {
                "id": "cap",
                "type": "hard",
                "terms": [
                    {"variable": f"x{i}", "coefficient": weight}
                    for i, weight in enumerate(K60_WEIGHTS)
                ],
                "operator": "<=",
                "rhs": K60_CAPACITY,
            }
        ],
        "solver": {},
    }


def roster_document() -> dict:
    people, shifts = range(ROSTER_PEOPLE), range(ROSTER_SHIFTS)
    return {
        "version": "1.2",
        "name": "roster140",
        "variables": [
            {"name": f"a_{p}_{s}", "type": "binary"} for p in people for s in shifts
        ],
        "objective": {
            "direction": "minimize",
            "linear_terms": [
                {"variable": f"a_{p}_{s}", "coefficient": ROSTER_COST[p][s]}
                for p in people
                for s in shifts
            ],
        },
        "constraints": [],
        "cardinality_constraints": [
            {
                "id": f"shift_{s}",
                "type": "hard",
                "variables": [f"a_{p}_{s}" for p in people],
                "operator": "==",
                "rhs": ROSTER_PER_SHIFT,
            }
            for s in shifts
        ]
        + [
            {
                "id": f"person_{p}",
                "type": "hard",
                "variables": [f"a_{p}_{s}" for s in shifts],
                "operator": "<=",
                "rhs": ROSTER_MAX_PER_PERSON,
            }
            for p in people
        ],
        "solver": {},
    }


def tsp8_document() -> dict:
    n = TSP8_CITIES
    quadratic = [
        {
            "variable1": f"x_{a}_{t}",
            "variable2": f"x_{b}_{(t + 1) % n}",
            "coefficient": TSP8_DISTANCE[a][b],
        }
        for t in range(n)
        for a in range(n)
        for b in range(n)
        if a != b
    ]
    one_hot = [
        {
            "id": f"city_{c}",
            "type": "hard",
            "terms": [{"variable": f"x_{c}_{t}", "coefficient": 1} for t in range(n)],
            "operator": "==",
            "rhs": 1,
        }
        for c in range(n)
    ] + [
        {
            "id": f"pos_{t}",
            "type": "hard",
            "terms": [{"variable": f"x_{c}_{t}", "coefficient": 1} for c in range(n)],
            "operator": "==",
            "rhs": 1,
        }
        for t in range(n)
    ]
    return {
        "version": "1.1",
        "name": "tsp8",
        "variables": [
            {"name": f"x_{c}_{t}", "type": "binary"} for c in range(n) for t in range(n)
        ],
        "objective": {
            "direction": "minimize",
            "linear_terms": [],
            "quadratic_terms": quadratic,
        },
        "constraints": one_hot,
        "solver": {},
    }


def solve(document: dict, **solver):
    payload = copy.deepcopy(document)
    payload["solver"] = {"seed": SEED, **solver}
    return OptimizationService().solve(OptimizationProblem.model_validate(payload))


def codes(errors) -> list[str]:
    return [error.code for error in errors]


# --------------------------------------------------------------------------
# The optima, recomputed without the solver
# --------------------------------------------------------------------------


class TestKnownOptima:
    def test_k60_optimum_by_dynamic_programming(self):
        best = [0] * (K60_CAPACITY + 1)
        for weight, value in zip(K60_WEIGHTS, K60_VALUES, strict=True):
            for capacity in range(K60_CAPACITY, weight - 1, -1):
                best[capacity] = max(best[capacity], best[capacity - weight] + value)
        assert best[K60_CAPACITY] == K60_OPTIMUM

    def test_roster_optimum_by_minimum_cost_flow(self):
        """source -> person (capacity 4) -> shift (capacity 1, cost c) -> sink
        (capacity 2); every shift full means a flow of 28. Successive
        shortest paths (Bellman-Ford queue) on integral capacities give an
        integral optimal flow, i.e. an optimal roster."""
        people, shifts = ROSTER_PEOPLE, ROSTER_SHIFTS
        source, sink = people + shifts, people + shifts + 1
        nodes = people + shifts + 2
        # edge: [to, residual capacity, cost, index of the reverse edge]
        graph: list[list[list[int]]] = [[] for _ in range(nodes)]

        def add_edge(u: int, v: int, capacity: int, cost: int) -> None:
            graph[u].append([v, capacity, cost, len(graph[v])])
            graph[v].append([u, 0, -cost, len(graph[u]) - 1])

        for p in range(people):
            add_edge(source, p, ROSTER_MAX_PER_PERSON, 0)
            for s in range(shifts):
                add_edge(p, people + s, 1, ROSTER_COST[p][s])
        for s in range(shifts):
            add_edge(people + s, sink, ROSTER_PER_SHIFT, 0)

        flow = total = 0
        while True:
            distance = [float("inf")] * nodes
            distance[source] = 0
            previous: list[tuple[int, int] | None] = [None] * nodes
            queued = [False] * nodes
            queue = collections.deque([source])
            while queue:
                u = queue.popleft()
                queued[u] = False
                for i, (v, capacity, cost, _) in enumerate(graph[u]):
                    if capacity > 0 and distance[u] + cost < distance[v]:
                        distance[v] = distance[u] + cost
                        previous[v] = (u, i)
                        if not queued[v]:
                            queued[v] = True
                            queue.append(v)
            if previous[sink] is None:
                break
            v = sink
            while v != source:
                u, i = previous[v]
                graph[u][i][1] -= 1
                graph[v][graph[u][i][3]][1] += 1
                v = u
            flow += 1
            total += distance[sink]

        assert flow == shifts * ROSTER_PER_SHIFT == 28
        assert total == ROSTER_OPTIMUM

    def test_tsp8_optimum_by_enumeration(self):
        """City 0 fixed first: the 7! orders of the others cover every tour."""
        n = TSP8_CITIES
        best = min(
            sum(TSP8_DISTANCE[tour[i]][tour[(i + 1) % n]] for i in range(n))
            for tour in ((0, *rest) for rest in itertools.permutations(range(1, n)))
        )
        assert best == TSP8_OPTIMUM


# --------------------------------------------------------------------------
# Default backend, post-processing off and on
# --------------------------------------------------------------------------

DOCUMENTS = {"k60": k60_document, "roster140": roster_document, "tsp8": tsp8_document}

# (direction, threshold check) per instance, for rank 1 with post-processing on.
SA_THRESHOLDS = {
    "k60": ("maximize", K60_SA_MIN),
    "roster140": ("minimize", ROSTER_SA_MAX),
    "tsp8": ("minimize", TSP8_SA_MAX),
}


@pytest.fixture(scope="module", params=sorted(DOCUMENTS))
def default_pair(request):
    """``(name, off, on)``: the same instance and seed, post-processing off
    and at its default."""
    document = DOCUMENTS[request.param]()
    return request.param, solve(document, postprocess=OFF), solve(document)


def no_worse(direction: str, candidate: float, reference: float) -> bool:
    return candidate >= reference if direction == "maximize" else candidate <= reference


class TestDefaultBackend:
    def test_the_default_backend_is_simulated_annealing(self, default_pair):
        _, off, on = default_pair
        assert off.backend == on.backend == "simulated_annealing"

    def test_the_default_is_repair_and_local_search(self, default_pair):
        name, _, default = default_pair
        explicit = solve(DOCUMENTS[name](), postprocess=ON)
        assert default.solutions == explicit.solutions
        assert default.attempts[-1].postprocess == explicit.attempts[-1].postprocess
        assert default.attempts[-1].postprocess is not None

    def test_off_succeeds_with_the_recommendation(self, default_pair):
        _, off, _ = default_pair
        assert off.status == "success"
        assert RECOMMENDED in codes(off.warnings)

    def test_on_succeeds_without_the_recommendation(self, default_pair):
        _, _, on = default_pair
        assert on.status == "success"
        assert RECOMMENDED not in codes(on.warnings)

    def test_on_is_never_worse_than_off(self, default_pair):
        """Post-processing only adds candidates, so rank 1 cannot get worse."""
        name, off, on = default_pair
        direction, _ = SA_THRESHOLDS[name]
        assert no_worse(
            direction,
            on.solutions[0].objective_value,
            off.solutions[0].objective_value,
        )

    def test_on_reaches_the_quality_threshold(self, default_pair):
        name, _, on = default_pair
        direction, threshold = SA_THRESHOLDS[name]
        assert no_worse(direction, on.solutions[0].objective_value, threshold), (
            name,
            on.solutions[0].objective_value,
        )

    def test_every_returned_solution_is_feasible(self, default_pair):
        _, off, on = default_pair
        for result in (off, on):
            assert result.solutions
            assert all(s.hard_constraints_satisfied for s in result.solutions)


# --------------------------------------------------------------------------
# simulated_bifurcation on the knapsack
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def bifurcation_pair():
    document = k60_document()
    backend = "simulated_bifurcation"
    return (
        solve(document, backend=backend, postprocess=OFF),
        solve(document, backend=backend),
    )


class TestSimulatedBifurcationKnapsack:
    def test_off_is_infeasible_with_the_recommendation(self, bifurcation_pair):
        off, _ = bifurcation_pair
        assert off.backend == "simulated_bifurcation"
        assert off.status == "infeasible"
        assert RECOMMENDED in codes(off.warnings)
        assert off.infeasibility_proven is False

    def test_on_succeeds_without_the_recommendation(self, bifurcation_pair):
        _, on = bifurcation_pair
        assert on.backend == "simulated_bifurcation"
        assert on.status == "success"
        assert RECOMMENDED not in codes(on.warnings)
        assert on.solutions[0].objective_value >= K60_SB_MIN
        assert all(s.hard_constraints_satisfied for s in on.solutions)
