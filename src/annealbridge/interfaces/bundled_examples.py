"""The example problems shipped inside the package, shared by CLI and MCP.

The repository's ``examples/*.json`` never reach an installed wheel, so the
same files are shipped as package data (``pyproject.toml`` ``package-data``)
in the ``examples`` directory next to this module; a test holds the two
copies byte-for-byte equal. This registry is the one source of each
example's name, title and description: the MCP server lists them as
resources and the CLI ``example`` command prints them.
Lives outside the ``mcp`` subpackage so the CLI can use it without the
``[mcp]`` extra installed. Pure data access; no optimization logic lives here.
"""

from dataclasses import dataclass
from importlib.resources import files


@dataclass(frozen=True)
class BundledExample:
    """One shipped example problem: its file stem and how it is described."""

    name: str
    title: str
    description: str


class UnknownExampleError(KeyError):
    """Raised for a name that is not one of the shipped examples."""


# Package-relative directory the example files live in. ``annealbridge.
# interfaces`` imports nothing optional, so reading from it is safe on a
# core-only install.
_EXAMPLES = files("annealbridge.interfaces") / "examples"

EXAMPLES: tuple[BundledExample, ...] = (
    BundledExample(
        name="knapsack",
        title="Example: 0/1 knapsack",
        description=(
            "A complete problem document: four binary variables, a maximized "
            "linear objective and one hard <= constraint (capacity 10). Schema "
            "version 1.0. The optimum is items A and C with value 17."
        ),
    ),
    BundledExample(
        name="integer_knapsack",
        title="Example: bounded integer knapsack with a soft constraint",
        description=(
            "A complete problem document with four bounded integer variables "
            "(0..3 copies each), a hard capacity constraint and one soft "
            "constraint with a weight. Schema version 1.1, the first that "
            "allows integer variables. The optimum has value 34."
        ),
    ),
    BundledExample(
        name="assignment",
        title="Example: assignment (workers to tasks)",
        description=(
            "A complete problem document assigning three workers to three tasks: "
            "one binary variable per worker/task pair, a minimized cost objective "
            "and six hard == 1 constraints (each worker one task, each task one "
            "worker). The optimum has total cost 8."
        ),
    ),
    BundledExample(
        name="tsp",
        title="Example: travelling salesman over four cities",
        description=(
            "A complete problem document with a quadratic objective: one binary "
            "variable per city/position pair, quadratic distance terms between "
            "consecutive positions, and hard == 1 constraints per city and per "
            "position. The optimal tour has length 8."
        ),
    ),
    BundledExample(
        name="shift_scheduling",
        title="Example: shift scheduling (people to shifts)",
        description=(
            "A complete problem document rostering three people onto four "
            "shifts: one binary variable per person/shift pair, a minimized "
            "dislike objective, hard == 1 coverage per shift, hard <= 2 shifts "
            "per person, a hard <= 1 rest rule (no Monday night followed by "
            "Tuesday day) and one soft preference with a weight. Schema "
            "version 1.0. The optimum has total dislike 7 with the preference "
            "honoured."
        ),
    ),
    BundledExample(
        name="exam_timetabling",
        title="Example: exam timetabling with cardinality constraints",
        description=(
            "A complete problem document placing four exams into three slots, "
            "every rule written as a cardinality constraint: one binary "
            "variable per exam/slot pair, a minimized inconvenience objective, "
            "hard == 1 per exam (exactly one slot), hard <= 1 per slot for "
            "exams that share students (at most one, which a BQM backend "
            "encodes without a slack variable) and one soft <= 1 preference "
            "with a weight. Schema version 1.2, which cardinality_constraints "
            "require. The optimum has total inconvenience 6 with the "
            "preference honoured."
        ),
    ),
    BundledExample(
        name="factory_scheduling",
        title="Example: factory scheduling with precedence",
        description=(
            "A complete problem document scheduling three jobs, each cut and "
            "then painted, on one cutting and one painting machine within "
            "five hours: one binary variable per operation and start hour, a "
            "minimized weighted completion time, hard == 1 per operation, "
            "hard <= 1 per machine and hour, and 'paint only after cut' "
            "written as hard <= 1 cardinality constraints, one per hour, "
            "instead of an inequality over start times. Schema version 1.2. "
            "The optimum has weighted completion time 23."
        ),
    ),
    BundledExample(
        name="tsp_template",
        title="Example: travelling salesman written with templates",
        description=(
            "The four-city tour of the tsp example written once over index "
            "sets instead of entry by entry: index sets of cities and of "
            "cyclic tour positions, a distance parameter table, one variable "
            "family x[city,pos], a quadratic term template and two "
            "cardinality constraint templates (each city at one position, "
            "each position one city). Schema version 1.3, which templates "
            "require; the server expands it into the same 16 variables, 48 "
            "terms and 8 constraints. The optimal tour has length 8."
        ),
    ),
    BundledExample(
        name="shift_scheduling_week",
        title="Example: a week of shifts for six people, written with templates",
        description=(
            "A roster of everyday size: six people, seven days, a day and a "
            "night shift, one variable family x[person,day,shift] and every "
            "rule a cardinality constraint template. Hard: two people per day "
            "shift and one per night shift, one shift a day, no day shift "
            "right after a night shift, at most 4 shifts each, one person "
            "away on weekdays; soft: four wishes for a day off, with a "
            "weight. Schema version 1.3; it expands into 84 variables, too "
            "many for exact, so its solver block names tabu. The optimum has "
            "total dislike 21 with every wish honoured."
        ),
    ),
)

_BY_NAME = {example.name: example for example in EXAMPLES}


def example_names() -> tuple[str, ...]:
    """The shipped example names, in registry order."""
    return tuple(_BY_NAME)


def get_example(name: str) -> BundledExample:
    """The registry entry for ``name``; :class:`UnknownExampleError` if none."""
    try:
        return _BY_NAME[name]
    except KeyError:
        raise UnknownExampleError(name) from None


def example_text(name: str) -> str:
    """The shipped ``examples/<name>.json`` exactly as the file holds it.

    Decoded from the file's bytes rather than read in text mode, so no
    newline translation can make the text differ from the file.
    """
    get_example(name)
    return (_EXAMPLES / f"{name}.json").read_bytes().decode("utf-8")
