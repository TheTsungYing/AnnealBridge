"""Command-line interface (spec §29).

Presentation layer only: parses arguments, loads the problem JSON, calls
:class:`OptimizationService`, and formats the result for the console.
No optimization logic lives here (spec §45).
"""

import json
import re
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Optional, TypeVar, get_args

import typer

# Only lightweight modules are imported at module level, so ``--version``,
# ``--help`` and ``example`` load none of the models, solvers, numpy or dimod;
# tests/unit/test_cli_startup.py guards this. Each heavy import lives inside
# the function that uses it, and names needed only for annotations are
# imported under TYPE_CHECKING and written as strings.
from annealbridge.interfaces.bundled_examples import (
    EXAMPLES,
    UnknownExampleError,
    example_names,
    example_text,
)
from annealbridge.version import package_version

if TYPE_CHECKING:
    from pydantic import BaseModel

    from annealbridge.interfaces.capabilities import BackendCapability
    from annealbridge.interfaces.composition import AppState
    from annealbridge.models import OptimizationProblem, SolveError, SolveResult
    from annealbridge.orchestration import OptimizationService
    from annealbridge.validation import (
        BackendRecommendationResult,
        ProblemValidationResult,
    )

app = typer.Typer(
    help="Optimization Tool Middleware CLI",
    add_completion=False,
    pretty_exceptions_enable=False,
)


def _print_version(value: bool) -> None:
    """Eager ``--version``: print the installed version and exit 0.

    Runs while the options are parsed, before any command body, so it reads
    no ``ANNEALBRIDGE_*`` setting and answers even when they are invalid.
    """
    if value:
        typer.echo(f"annealbridge {package_version()}")
        raise typer.Exit()


@app.callback()
def _global_options(
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            callback=_print_version,
            is_eager=True,
            help="Show the version and exit.",
        ),
    ] = False,
) -> None:
    # Deliberately no docstring: the top-level help text stays the one given
    # to typer.Typer(help=...). The eager callback does all the work.
    pass


def _echo_json(text: str) -> None:
    """Print machine-readable output as UTF-8 bytes and a ``\\n``.

    Bytes bypass the text layer, whose encoding follows the console code page
    on Windows when stdout is redirected and which turns ``\\n`` into
    ``\\r\\n``: the output is the same UTF-8 with LF newlines on every
    platform. Human-readable output stays plain ``typer.echo``.
    """
    typer.echo(text.encode("utf-8"))


def _format_number(value: float) -> str:
    """Render integral floats without a trailing ``.0`` (e.g. ``17``, not ``17.0``)."""
    if float(value).is_integer():
        return str(int(value))
    return f"{value:g}"


# The problem-file argument that means "read the document from stdin".
STDIN_ARGUMENT = "-"


# Byte-order marks of UTF-16 (little- and big-endian). Windows PowerShell 5.1
# writes UTF-16LE with a BOM through ``>`` and ``Out-File`` by default.
_UTF16_BOMS = (b"\xff\xfe", b"\xfe\xff")


def _decode_utf8(data: bytes, source: str) -> str:
    """``data`` decoded as UTF-8, a leading BOM dropped, or one stderr line
    and exit code 2.

    The message gives only the offset of the first undecodable byte, never
    the bytes themselves, and adds a hint when the input carries a UTF-16
    byte-order mark.
    """
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        message = (
            f"Error: '{source}' is not valid UTF-8 "
            f"(undecodable byte at offset {exc.start})"
        )
        if data.startswith(_UTF16_BOMS):
            message += (
                "; it looks like UTF-16, so save it as UTF-8 (Windows PowerShell "
                "5.1 '>' and Out-File write UTF-16 by default; use "
                "'Out-File -Encoding utf8' or 'Set-Content -Encoding utf8')"
            )
        typer.echo(message, err=True)
        raise typer.Exit(code=2)


def _read_stdin() -> str:
    """The whole of stdin as UTF-8 text, a leading BOM dropped.

    Read as bytes and decoded here rather than through ``sys.stdin``'s text
    layer, whose encoding follows the Windows console code page.
    """
    try:
        data = sys.stdin.buffer.read()
    except OSError as exc:
        typer.echo(f"Error: cannot read '<stdin>': {exc}", err=True)
        raise typer.Exit(code=2)
    return _decode_utf8(data, "<stdin>")


def _source_name(path: Path) -> str:
    """What a message about the problem file names: the path, or ``<stdin>``."""
    source = str(path)
    return "<stdin>" if source == STDIN_ARGUMENT else source


def _read_document(path: Path) -> Any:
    """The JSON document a problem file holds (``-`` for stdin), not yet
    checked against the problem schema.

    A file that cannot be read, is not UTF-8 or is not JSON ends the process
    with one stderr line and exit code 2, with or without ``--json``: there
    is no document to report on, so there is no result to print.
    """
    source = _source_name(path)
    if str(path) == STDIN_ARGUMENT:
        text = _read_stdin()
    else:
        try:
            data = path.read_bytes()
        except OSError as exc:
            typer.echo(f"Error: cannot read '{source}': {exc}", err=True)
            raise typer.Exit(code=2)
        text = _decode_utf8(data, source)
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        typer.echo(f"Error: '{source}' is not valid JSON: {exc}", err=True)
        raise typer.Exit(code=2)
    # Two inputs the decoder refuses with other exceptions: nesting deeper
    # than the interpreter's recursion limit, and an integer literal longer
    # than its integer-string conversion limit (the only ValueError that is
    # not a JSONDecodeError). Fixed messages, so nothing of the document is
    # echoed and no traceback is printed.
    except RecursionError:
        typer.echo(
            f"Error: '{source}' is not valid JSON: it is nested too deeply to read",
            err=True,
        )
        raise typer.Exit(code=2)
    except ValueError:
        typer.echo(
            f"Error: '{source}' is not valid JSON: it holds a number with too "
            "many digits to read",
            err=True,
        )
        raise typer.Exit(code=2)


def _report_schema_errors(path: Path, errors: Sequence["SolveError"]) -> None:
    """Print the human-readable schema error report to stderr.

    Schema errors (unknown field, missing field, wrong type) in the same
    catalog vocabulary the MCP tools return them in, all at once.
    """
    lines = [f"Error: '{_source_name(path)}' is not a valid optimization problem."]
    _render_errors(errors, lines, "Schema errors")
    typer.echo("\n".join(lines), err=True)


def _load_problem(path: Path) -> "OptimizationProblem":
    """Load and parse a problem JSON file (``-`` for stdin), exiting with a
    friendly error on failure."""
    from annealbridge.interfaces.problem_input import parse_problem
    from annealbridge.models import OptimizationProblem

    parsed = parse_problem(_read_document(path))
    if isinstance(parsed, OptimizationProblem):
        return parsed
    _report_schema_errors(path, parsed)
    raise typer.Exit(code=2)


def _build_state() -> "AppState":
    """Wire the service from the environment, exiting cleanly on bad settings."""
    from annealbridge.config import SettingsError
    from annealbridge.interfaces.composition import build_state, exit_on_settings_error

    try:
        return build_state()
    except SettingsError as exc:
        exit_on_settings_error(exc)


def _override_backend(
    problem: "OptimizationProblem", backend: str
) -> "OptimizationProblem":
    """Return a copy of ``problem`` with ``solver.backend`` replaced by ``backend``."""
    from pydantic import ValidationError

    from annealbridge.models import SolverPreferences

    try:
        preferences = SolverPreferences.model_validate(
            {**problem.solver.model_dump(), "backend": backend}
        )
    except ValidationError:
        known = get_args(SolverPreferences.model_fields["backend"].annotation)
        expected = ", ".join(f"'{name}'" for name in known)
        typer.echo(
            f"Error: unknown backend '{backend}' (expected one of {expected})",
            err=True,
        )
        raise typer.Exit(code=2)
    return problem.model_copy(update={"solver": preferences})


def _override_wall_clock_limit(
    problem: "OptimizationProblem", seconds: float
) -> "OptimizationProblem":
    """Return a copy of ``problem`` with ``solver.wall_clock_limit_seconds``
    replaced by ``seconds``.

    Only the schema runs here, and it refuses just ``nan`` and ``inf``: a
    zero or negative limit, or one on a backend that cannot be interrupted,
    passes through to the validator, which reports it in the command's own
    result like the same value written in the JSON.
    """
    from pydantic import ValidationError

    from annealbridge.models import SolverPreferences

    try:
        preferences = SolverPreferences.model_validate(
            {**problem.solver.model_dump(), "wall_clock_limit_seconds": seconds}
        )
    except ValidationError:
        typer.echo(
            f"Error: invalid --wall-clock-limit '{seconds}' "
            "(expected a finite number of seconds)",
            err=True,
        )
        raise typer.Exit(code=2)
    return problem.model_copy(update={"solver": preferences})


def _render_errors(items: Sequence["SolveError"], lines: list[str], title: str) -> None:
    """Append an ``[CODE] path: message`` block with recommended actions.

    The single renderer for structured errors and warnings shared by every
    command that reports them: ``solve`` (:func:`_render_human`),
    ``validate`` (:func:`_render_validation`), ``recommend``
    (:func:`_render_recommendation`) and ``expand`` (on stderr).

    A recommended action several items of the block share word for word is
    printed once, under the first item that carries it: the action belongs
    to the code, so three ``MISSING_FIELD`` errors would otherwise repeat
    one long paragraph three times. Every item keeps its own line, in the
    order given.
    """
    lines.append("")
    lines.append(f"{title} ({len(items)}):")
    shown: set[str] = set()
    for item in items:
        location = f" {item.path}" if item.path else ""
        lines.append(f"  [{item.code}]{location}: {item.message}")
        action = item.recommended_action
        if action and action not in shown:
            shown.add(action)
            lines.append(f"    recommended action: {action}")


def _natural_key(name: str) -> tuple[tuple[str | int, ...], str]:
    """Sort key that orders variable names naturally.

    The name is split into runs of ASCII digits and the text between them.
    Digit runs compare by numeric value, so ``p0_s2`` sorts before
    ``p0_s10``; text runs compare as strings, case-sensitively, exactly as
    the plain ``sorted`` did. Names whose runs are equal (``x01`` and
    ``x1``) fall back to the name itself, so the order is always the same.
    """
    parts = re.split(r"([0-9]+)", name)
    return (
        tuple(int(part) if index % 2 else part for index, part in enumerate(parts)),
        name,
    )


def _variable_lines(variables: dict[str, int], nonzero: bool) -> list[str]:
    """One ``  name = value`` line per variable, in natural name order.

    With ``nonzero`` the variables whose value is 0 are left out and one
    closing line counts them; without it every variable is listed.
    """
    lines: list[str] = []
    hidden = 0
    for name in sorted(variables, key=_natural_key):
        value = variables[name]
        if nonzero and value == 0:
            hidden += 1
            continue
        lines.append(f"  {name} = {value}")
    if hidden == 1:
        lines.append("  (1 variable with value 0 not shown)")
    elif hidden > 1:
        lines.append(f"  ({hidden} variables with value 0 not shown)")
    return lines


def _render_human(
    problem: "OptimizationProblem", result: "SolveResult", *, nonzero: bool = False
) -> str:
    """Format a SolveResult as the human-readable report from spec §29.

    With ``nonzero`` the variable listings (the best solution's, and an
    infeasible result's closest candidate) leave out the variables whose
    value is 0 and say how many were left out.
    """
    lines = [
        f"Problem:   {problem.name}",
        f"Backend:   {result.backend or '-'}",
        f"Status:    {result.status}",
        f"Attempts:  {len(result.attempts)}",
    ]
    if result.elapsed_ms is not None:
        lines.append(f"Elapsed:   {_format_number(round(result.elapsed_ms, 1))} ms")

    if result.status == "success":
        best = result.solutions[0]
        lines.append("")
        lines.append(f"Best solution (rank {best.rank})")
        lines.append(
            f"  objective ({result.objective_direction}):  "
            f"{_format_number(best.objective_value)}"
        )
        lines.append(
            f"  soft violation score:  {_format_number(best.soft_violation_score)}"
        )
        # Only a post-processing product is called out: "solver" is the
        # value every solve without solver.postprocess returns, so the
        # default report stays exactly as it was.
        if best.source != "solver":
            lines.append(f"  source:  {best.source} (post-processing)")
        lines.extend(_variable_lines(best.variables, nonzero))

        hard = [e for e in best.constraint_evaluations if e.constraint_type == "hard"]
        soft = [e for e in best.constraint_evaluations if e.constraint_type == "soft"]
        hard_satisfied = sum(1 for e in hard if e.satisfied)
        soft_violated = sum(1 for e in soft if not e.satisfied)
        lines.append("")
        lines.append(f"Hard constraints: {hard_satisfied} / {len(hard)} satisfied")
        lines.append(f"Soft constraints: {soft_violated} violations")
        lines.append(
            f"Optimality proven: {'yes' if result.optimality_proven else 'no'}"
        )

    elif result.status in ("invalid_problem", "resource_limit_exceeded"):
        title = (
            "Validation errors"
            if result.status == "invalid_problem"
            else "Resource limit errors"
        )
        _render_errors(result.errors, lines, title)

    elif result.status == "infeasible":
        lines.append("")
        for attempt in result.attempts:
            lines.append(
                f"  attempt {attempt.attempt}: "
                f"penalty="
                f"{'-' if attempt.penalty is None else _format_number(attempt.penalty)}, "
                f"samples={attempt.samples_received}, "
                f"unique={attempt.unique_samples}, "
                f"feasible={attempt.feasible_samples}"
            )
            stats = attempt.postprocess
            if stats is not None:
                stopped = (
                    f", stopped at: {', '.join(stats.limit_reached)}"
                    if stats.limit_reached
                    else ""
                )
                lines.append(
                    f"    post-processing: selected={stats.candidates_selected}, "
                    f"repaired={stats.repair_succeeded}/{stats.repair_attempted}, "
                    f"improved={stats.local_search_improved}/"
                    f"{stats.local_search_started}{stopped}"
                )
        proven = "yes" if result.infeasibility_proven else "no"
        lines.append(f"Infeasibility proven: {proven}")
        if result.infeasibility is not None:
            closest = result.infeasibility.closest_candidate
            lines.append(
                "Closest candidate (hard violation total "
                f"{_format_number(closest.hard_violation_total)}):"
            )
            # Listed by _variable_lines, like the success block's variables:
            # natural name order, and only the non-zero ones with --nonzero.
            lines.extend(_variable_lines(closest.variables, nonzero))
            lines.append("Hard constraint violation rates:")
            for rate in result.infeasibility.hard_violation_rates:
                lines.append(
                    f"  {rate.constraint_id}: "
                    f"{rate.violated_candidates} / {rate.candidates} "
                    f"({_format_number(rate.violated_fraction * 100)}%)"
                )
        if result.message:
            lines.append(result.message)

    elif result.status in ("backend_unavailable", "configuration_error"):
        title = (
            "Backend unavailable"
            if result.status == "backend_unavailable"
            else "Configuration error"
        )
        _render_errors(result.errors, lines, title)

    elif result.status == "solver_error":
        if result.errors:
            _render_errors(result.errors, lines, "Solver error")
        else:
            lines.append("")
            lines.append(f"Solver error: {result.message or 'unknown error'}")

    if result.warnings:
        _render_errors(result.warnings, lines, "Warnings")

    return "\n".join(lines)


# The arguments ``solve``, ``validate`` and ``recommend`` share (``expand``
# takes the problem file too), declared once. Each ``--json`` option keeps
# its own declaration: its help names the result model that command prints.
ProblemFileArgument = Annotated[
    Path,
    typer.Argument(
        help="Path to an OptimizationProblem JSON file, or - to read it from stdin"
    ),
]
BackendOption = Annotated[
    Optional[str],
    typer.Option("--backend", help="Override solver.backend from the JSON"),
]
WallClockLimitOption = Annotated[
    Optional[float],
    typer.Option(
        "--wall-clock-limit",
        metavar="SECONDS",
        help="Override solver.wall_clock_limit_seconds from the JSON",
    ),
]

ResultT = TypeVar("ResultT", bound="BaseModel")


def _problem_input():
    """The module that builds the result for a document failing the schema,
    shared with the MCP tools; imported on first use (see the import note
    at the top of this file)."""
    from annealbridge.interfaces import problem_input

    return problem_input


def _run(
    problem_file: Path,
    backend: Optional[str],
    wall_clock_limit: Optional[float],
    json_output: bool,
    call: Callable[["OptimizationService", "OptimizationProblem"], ResultT],
    render: Callable[["OptimizationProblem", ResultT], str],
    failed: Callable[[ResultT], bool],
    invalid: Callable[[list["SolveError"]], ResultT],
) -> None:
    """The shared body of ``solve``, ``validate`` and ``recommend``.

    Loads the problem, applies ``--backend`` and ``--wall-clock-limit`` when
    given, wires the service from the environment — the same composition
    root as the MCP server (spec §30) — and makes the command's one
    delegating ``call``.
    The result is printed as JSON or through the command's ``render``, and
    the process exits 1 when ``failed`` says so. No optimization logic
    lives here.

    A document that does not fit the problem schema never reaches the
    service and exits 2 either way. Without ``--json`` the schema errors are
    reported on stderr; with it, stdout carries the command's own result
    model built by ``invalid`` — the result the MCP tool returns for the
    same document — and stderr stays empty. Every other exit 2 (unreadable
    input, a bad option, invalid settings) has no result to print: it is one
    stderr message and an empty stdout in both modes.
    """
    from annealbridge.interfaces.problem_input import parse_problem
    from annealbridge.models import OptimizationProblem

    parsed = parse_problem(_read_document(problem_file))
    if not isinstance(parsed, OptimizationProblem):
        if json_output:
            _echo_json(invalid(parsed).model_dump_json(indent=2))
        else:
            _report_schema_errors(problem_file, parsed)
        raise typer.Exit(code=2)
    problem = parsed
    if backend is not None:
        problem = _override_backend(problem, backend)
    if wall_clock_limit is not None:
        problem = _override_wall_clock_limit(problem, wall_clock_limit)

    result = call(_build_state().service, problem)

    if json_output:
        _echo_json(result.model_dump_json(indent=2))
    else:
        typer.echo(render(problem, result))

    if failed(result):
        raise typer.Exit(code=1)


@app.command()
def solve(
    problem_file: ProblemFileArgument,
    backend: BackendOption = None,
    wall_clock_limit: WallClockLimitOption = None,
    nonzero: Annotated[
        bool,
        typer.Option(
            "--nonzero",
            help=(
                "List only the variables with a non-zero value in the report "
                "(no effect with --json)"
            ),
        ),
    ] = False,
    json_output: Annotated[
        bool, typer.Option("--json", help="Print the full SolveResult as JSON")
    ] = False,
) -> None:
    """Solve an optimization problem loaded from a JSON file."""
    # Read before anything else, like the MCP tool: a schema-error result
    # reports the wall clock since the command started.
    started = time.perf_counter()
    _run(
        problem_file,
        backend,
        wall_clock_limit,
        json_output,
        call=lambda service, problem: service.solve(problem),
        render=lambda problem, result: _render_human(problem, result, nonzero=nonzero),
        failed=lambda result: result.status != "success",
        invalid=lambda errors: _problem_input().invalid_solve_result(errors, started),
    )


def _render_validation(
    problem: "OptimizationProblem", result: "ProblemValidationResult"
) -> str:
    """Format a ProblemValidationResult as the human-readable report (3a §10)."""
    model_type = result.model_type or "unknown"
    lines = [
        f"Problem:   {problem.name}",
        f"Backend:   {problem.solver.backend}  (model type: {model_type})",
        f"Valid:     {'yes' if result.valid else 'no'}",
    ]
    if result.valid:
        lines.append(
            f"Estimated compiled variables: {result.estimated_compiled_variables}"
        )
        lines.append(f"Objective scale: {_format_number(result.objective_scale)}")

    for title, items in (("Errors", result.errors), ("Warnings", result.warnings)):
        if items:
            _render_errors(items, lines, title)
    return "\n".join(lines)


@app.command()
def validate(
    problem_file: ProblemFileArgument,
    backend: BackendOption = None,
    wall_clock_limit: WallClockLimitOption = None,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Print the full ProblemValidationResult as JSON"),
    ] = False,
) -> None:
    """Validate an optimization problem without solving it."""
    # The same one-line delegation as MCP.
    _run(
        problem_file,
        backend,
        wall_clock_limit,
        json_output,
        call=lambda service, problem: service.validate(problem),
        render=_render_validation,
        failed=lambda result: not result.valid,
        invalid=lambda errors: _problem_input().invalid_validation_result(errors),
    )


def _render_recommendation(
    problem: "OptimizationProblem", result: "BackendRecommendationResult"
) -> str:
    """Format a BackendRecommendationResult as the table from 3a §25.

    Pure presentation: the order and every reason come from the service.
    """
    lines = [f"Problem:   {problem.name}"]
    if not result.valid:
        lines.append("Valid:     no")
        _render_errors(result.errors, lines, "Errors")
        return "\n".join(lines)

    lines.append(
        "Advisory:  recommendations only; `solve` uses solver.backend as given"
    )
    lines.append("")
    entries = result.recommendations
    name_width = max(len("Backend"), *(len(e.backend) for e in entries)) + 2
    lines.append(
        f"{'Rank':<6}{'Backend':<{name_width}}{'Usable':<8}{'Model':<7}Reasons"
    )
    for entry in entries:
        row = (
            f"{entry.rank:<6}"
            f"{entry.backend:<{name_width}}"
            f"{'yes' if entry.usable else 'no':<8}"
            f"{entry.model_type or '-':<7}"
            f"{', '.join(entry.reasons)}"
        )
        if entry.blocking:
            codes = ", ".join(error.code for error in entry.blocking)
            row = f"{row}   [{codes}]"
        lines.append(row.rstrip())
    return "\n".join(lines)


@app.command()
def recommend(
    problem_file: ProblemFileArgument,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Print the full BackendRecommendationResult as JSON"),
    ] = False,
) -> None:
    """Rank the backends for a problem without solving it.

    Advisory only: ``solve`` still uses solver.backend exactly as given.
    """
    # The same one-line delegation as MCP; no ranking logic lives here, and
    # there is no --backend (every backend is ranked) and so no
    # --wall-clock-limit either.
    _run(
        problem_file,
        None,
        None,
        json_output,
        call=lambda service, problem: service.recommend(problem),
        render=_render_recommendation,
        failed=lambda result: not result.valid,
        invalid=lambda errors: _problem_input().invalid_recommendation_result(errors),
    )


@app.command()
def expand(problem_file: ProblemFileArgument) -> None:
    """Print the explicit problem a schema 1.3 document's templates expand to.

    Only expands, under the server's max_template_bindings; run validate for
    every other check. The expanded problem goes to stdout as JSON, labelled
    version 1.2 when the input was 1.3; warnings and errors go to stderr.
    """
    from annealbridge.validation import expand_problem

    problem = _load_problem(problem_file)
    # The same ceiling the service expands under; a one-shot CLI process
    # has no concurrent expansions, so it takes no gate.
    policy = _build_state().policy
    expansion = expand_problem(
        problem,
        max_template_bindings=int(policy.required_limit("template_bindings")),
    )
    if expansion.errors:
        # stdout carries only the expanded JSON, so the report goes to
        # stderr; exit 1 is the CLI's "the answer is no" code.
        report = [f"Error: '{_source_name(problem_file)}' could not be expanded."]
        _render_errors(expansion.errors, report, "Expansion errors")
        typer.echo("\n".join(report), err=True)
        raise typer.Exit(code=1)

    expanded = expansion.problem
    if expanded.version == "1.3":
        # Expansion leaves no template field behind (the empty ones are not
        # serialized), so the document is one every server accepting "1.2"
        # reads the same way. Other versions are kept as they are.
        expanded = expanded.model_copy(update={"version": "1.2"})
    _echo_json(expanded.model_dump_json(indent=2))
    if expansion.warnings:
        notes: list[str] = []
        _render_errors(expansion.warnings, notes, "Warnings")
        # Without the blank line that separates the block inside a report.
        typer.echo("\n".join(notes[1:]), err=True)


def _format_limits(limits: dict[str, float | int]) -> str:
    """Render policy limits as ``key=value`` pairs (spec §30 table style)."""
    parts = []
    for key, value in limits.items():
        if key == "max_time_seconds":
            parts.append(f"max_time={_format_number(value)}s")
        else:
            parts.append(f"{key}={_format_number(value)}")
    return ", ".join(parts)


def _render_capabilities_table(backends: list["BackendCapability"]) -> str:
    """Format the backend capability rows as the table from spec §30."""
    name_width = max(len("Backend"), *(len(b.name) for b in backends)) + 2
    header = (
        f"{'Backend':<{name_width}}{'Available':<11}{'Enabled':<9}"
        f"{'Remote':<8}Limits"
    )
    lines = [header]
    for b in backends:
        row = (
            f"{b.name:<{name_width}}"
            f"{'yes' if b.available else 'no':<11}"
            f"{'yes' if b.enabled else 'no':<9}"
            f"{'yes' if b.remote else 'no':<8}"
            f"{_format_limits(b.limits)}"
        )
        if b.unavailable_reason:
            row = f"{row}  ({b.unavailable_reason})"
        lines.append(row.rstrip())
    return "\n".join(lines)


@app.command()
def capabilities(
    json_output: Annotated[
        bool,
        typer.Option(
            "--json",
            help=(
                "Print the capabilities as JSON: the structure the MCP tool "
                "get_optimization_capabilities returns, without the schema"
            ),
        ),
    ] = False,
) -> None:
    """List backends with availability, policy status and limits."""
    from annealbridge.interfaces.capabilities import build_capabilities

    state = _build_state()
    if json_output:
        # The MCP tool's default view: problem_json_schema stays null, as
        # ``export-schema`` already prints the schema on its own.
        caps = build_capabilities(state.registry, state.policy, include_schema=False)
        _echo_json(caps.model_dump_json(indent=2))
        return
    caps = build_capabilities(state.registry, state.policy)
    typer.echo(_render_capabilities_table(caps.backends))


@app.command()
def example(
    name: Annotated[
        Optional[str],
        typer.Argument(help="The example to print; omit to list them all"),
    ] = None,
) -> None:
    """List the shipped example problems, or print one as JSON."""
    if name is None:
        width = max(len(entry.name) for entry in EXAMPLES)
        for entry in EXAMPLES:
            summary = entry.title.removeprefix("Example: ")
            typer.echo(f"{entry.name:<{width}}  {summary}")
        return
    try:
        text = example_text(name)
    except UnknownExampleError:
        typer.echo(
            f"Error: unknown example '{name}'. "
            f"Available: {', '.join(example_names())}",
            err=True,
        )
        raise typer.Exit(code=2)
    # The file verbatim: written as bytes, so neither a trailing newline nor
    # Windows newline translation is added, and it already ends in one.
    typer.echo(text.encode("utf-8"), nl=False)


@app.command("export-schema")
def export_schema() -> None:
    """Print the OptimizationProblem JSON schema."""
    from annealbridge.models import OptimizationProblem

    _echo_json(json.dumps(OptimizationProblem.model_json_schema(), indent=2))


@app.command(
    "mcp",
    context_settings={
        "allow_extra_args": True,
        "ignore_unknown_options": True,
        "help_option_names": [],
    },
    add_help_option=False,
)
def mcp(ctx: typer.Context) -> None:
    """Run the MCP server (needs the "mcp" extra; same options as annealbridge-mcp)."""
    # Every argument is handed to the server's own parser, ``--help`` and
    # ``--version`` included, so this subcommand and ``annealbridge-mcp``
    # answer identically. The import is deferred and goes through
    # ``mcp_entrypoint``: a core-only install must still run every other CLI
    # command, and a missing extra must be one stderr line and exit 2 here too.
    from annealbridge.interfaces.mcp_entrypoint import run

    run(ctx.args, prog="annealbridge mcp")


def main() -> None:
    app()


if __name__ == "__main__":
    main()
