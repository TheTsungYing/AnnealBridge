"""The one intended difference from the recorded recommendations (2026-12-24).

``compat_a377f35.json`` and ``schema_1_2_compile.json`` were recorded before
``strong_on_exact_counts`` existed. On a problem where every variable is under
a hard "exactly N" rule, ``recommend`` now ranks ``tabu`` ahead of
``simulated_annealing`` and gives the reason R_EXACT_COUNT_STRENGTH. The
recordings are not re-recorded for that: the replay tests name the affected
problems one by one and compare against the recording with exactly this change
applied, so everything else in those sections, and every other problem, is
still held bit for bit.
"""

import copy

_RECORDED_ORDER = ["exact", "simulated_annealing", "tabu", "simulated_bifurcation"]


def with_exact_count_ranking(recorded: dict) -> dict:
    """The recorded ``recommend`` section with ``tabu`` moved up one place.

    Refuses a section that is not in the order every affected problem was
    recorded with, so it cannot paper over any other difference.
    """
    entries = copy.deepcopy(recorded["recommendations"])
    assert [entry["backend"] for entry in entries] == _RECORDED_ORDER
    assert [entry["rank"] for entry in entries] == [1, 2, 3, 4]
    exact, annealer, tabu, bifurcation = entries
    assert tabu["reasons"] == ["R_LOCAL_HEURISTIC"]
    tabu["reasons"].append("R_EXACT_COUNT_STRENGTH")
    tabu["rank"], annealer["rank"] = 2, 3
    return {**recorded, "recommendations": [exact, tabu, annealer, bifurcation]}
