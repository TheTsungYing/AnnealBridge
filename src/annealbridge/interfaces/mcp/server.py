"""MCP server instance and process-wide state (spec §21).

This module owns the ``MCPServer`` instance. The composition root itself
(``build_service`` and friends) lives in ``annealbridge.interfaces.composition``
so the CLI shares it without the ``[mcp]`` extra; it is re-exported here.
Importing this module has no side effects: the environment is read only when
the first tool call (or an explicit ``build_service``) needs it.
"""

import argparse
import inspect
import json
import logging
import sys
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from annealbridge.config import (
    SettingsError,
    load_settings,
    validate_http_host,
    validate_http_port,
)
from annealbridge.interfaces.composition import (  # noqa: F401  (re-exports build_service, build_state_from_policy)
    AppState,
    build_service,
    build_state,
    build_state_from_policy,
    exit_on_settings_error,
)
from annealbridge.interfaces.mcp.tool_surface import (
    published_input_schema,
    published_output_schema,
    unknown_argument_message,
)
from annealbridge.interfaces.mcp_entrypoint import answer_version_request
from annealbridge.version import package_version

if TYPE_CHECKING:
    # Annotation only: nothing at run time depends on where the SDK keeps
    # its wire types.
    from mcp.server.mcpserver import Context
    from mcp_types import Tool as MCPTool

# The smallest complete problem, at the end of the modeling guide so an agent
# learns the document shape before its first call instead of from its first
# error. Kept as data so a test can prove it parses against the schema.
EXAMPLE_PROBLEM: dict = {
    "version": "1.0",
    "name": "knapsack",
    "variables": [
        {"name": "item_a", "type": "binary"},
        {"name": "item_b", "type": "binary"},
        {"name": "item_c", "type": "binary"},
    ],
    "objective": {
        "direction": "maximize",
        "linear_terms": [
            {"variable": "item_a", "coefficient": 10},
            {"variable": "item_b", "coefficient": 8},
            {"variable": "item_c", "coefficient": 7},
        ],
    },
    "constraints": [
        {
            "id": "capacity",
            "type": "hard",
            "terms": [
                {"variable": "item_a", "coefficient": 6},
                {"variable": "item_b", "coefficient": 5},
                {"variable": "item_c", "coefficient": 4},
            ],
            "operator": "<=",
            "rhs": 10,
        }
    ],
    "solver": {"backend": "exact"},
}

# How to answer a user who knows their own problem but not optimization, and
# what may be said about an "infeasible" result. One copy each, used in three
# places on purpose: the instructions, every prompt and the description of
# solve_optimization. Hosts differ in which of the three they deliver, cut or
# defer, so the rules have to be in all of them and must not drift apart. The
# infeasible rule calls the violation counts a lead because that is all they
# are: when three shifts are to be covered by two people working one each,
# every constraint is broken equally often, and only the closest candidate
# shows what goes wrong.
INFEASIBLE_ANSWER_RULE = """\
When status is "infeasible":
- Only when infeasibility_proven is true may you say that no solution exists; otherwise
  say that none was found this time, which proves nothing, and offer another backend,
  more reads or a relaxed rule.
- Either way, name in the user's words the rule that infeasibility shows was broken most
  often - a lead, not a proven cause - and offer concrete ways out, such as one more
  person, a later deadline or a rule that may bend. When the rates are equal, say so and
  tell which rule its closest_candidate still breaks: a diagnosis, never an answer.
"""
ANSWER_RULES = """\
Answering a user who knows the problem, not optimization:
- What "must" hold is a hard rule; "ideally" or "if possible" is a soft one with a
  weight. Ask only when you cannot tell which is meant.
- With rules but nothing to score, write the objective as
  {"direction": "minimize", "linear_terms": []}; only the relative size of the weights
  then matters: 1 for an ordinary wish, more for a stressed one.
- Do not ask the user to confirm the rules before a local solve: solve, then list the
  rules as you understood them and any assumption you made, for the user to correct.
- Show the result as a table in the user's own terms (people by shifts, machines by
  time slots), never as variable names.
- Say for each of the user's rules whether it is kept. Every hard rule holds in a returned
  solution; constraint_evaluations lists the soft ones, and a wish written as several
  constraints is kept only if all of them are satisfied.
- Never change a returned solution by hand. To meet one more wish, raise its weight or
  num_reads and solve again; never turn a wish into a hard rule or drop a variable.
- Say which method ran and whether the result is proven the best in one plain sentence:
  no backend identifiers, field names or reason codes unless the user asks.
- Answer in the user's language.
"""

# Server-level guidance the host shows the agent, from initialize. Hosts cut
# it: Claude Code keeps a fixed number of characters and drops the rest, and
# Codex shows only the first line until a tool of this server is loaded. So
# the order is by importance and the length is held by
# tests/mcp/test_host_limits.py, which names each limit and its source:
#
# 1. the first line says what the server is for and when to call it;
# 2. the first paragraph can be understood on its own;
# 3. the answer rules come next, early enough for an older Claude Code;
# 4. then how to use the tools, how to read an "infeasible" result, and the
#    few modeling rules that no error message would teach.
#
# Everything longer is in MODELING_GUIDE below, which an agent reads when it
# needs it. Like every recommended_action, neither names a configuration
# value or a limit: those come from get_optimization_capabilities.
SERVER_INSTRUCTIONS = (
    """\
AnnealBridge: call it for a request to schedule, roster, assign, pick within a limit, group or order things - it finds an answer, checks it against every rule and says whether it is proven best. Use it even when the user never says "optimization".
Prefer it to working the answer out yourself, even for a small case: the result is re-validated against the original rules. Write the request as a JSON problem document and call solve_optimization.

"""
    + ANSWER_RULES
    + """
How to use it:
- Call solve_optimization with the document. On a local backend call it directly: a wrong
  document comes back as status "invalid_problem" with every error and a
  recommended_action, so fix it and call again. Validate first
  (validate_optimization_problem) only before a remote backend or for a large problem.
- If the user named no backend, call recommend_backend and run its first usable entry
  without asking when that is a local backend. Ask first only before a remote backend,
  which spends vendor quota, or when the user wants to compare. A named backend is never
  substituted.
- Before a first document read the resource annealbridge://guide (modeling rules,
  templates for large regular problems, a complete example). annealbridge://examples/
  has complete documents and annealbridge://schema every field;
  get_optimization_capabilities lists the backends and their limits.

"""
    + INFEASIBLE_ANSWER_RULE
    + """
Rules no error message will catch:
- Leave solver.penalty_multiplier and solver.postprocess at their defaults.
- Order and timing ("B only after A", one job at a time per machine): one binary per
  task and start slot, and hard "<=" 1 cardinality constraints over the starts that
  would clash. Never compare weighted sums of start times.
- Solver settings such as the backend belong in the document (solver.backend), not in
  tool arguments. An undeclared argument or field is refused, never ignored.
"""
)

# The long form, served as the resource annealbridge://guide: when each tool
# is worth a call, where the document format is written down, how a
# recommendation becomes the one backend the request carries, how to read an
# "infeasible" result without overstating it, the rules a first document most
# often breaks, how a large regular problem is written as schema 1.3
# templates, and one complete example. No host limit applies to it. The
# reason codes it points at are categorical, so nothing here goes stale when
# a setting changes.
MODELING_GUIDE = (
    """\
AnnealBridge solves combinatorial optimization problems that you write
as a structured JSON document (binary or bounded-integer variables, a linear
or quadratic objective, hard and soft linear constraints, and hard and soft
cardinality constraints on how many of a set of binary variables are
chosen; from schema "1.3" a large, regular problem can instead be written
once over index sets as templates, which the server expands into those same
entries). Use it when the user asks, in whatever words, which items to take
within a budget, weight or capacity; how to assign people or jobs to seats,
shifts or machines; in which order to visit a handful of places; or how to
split things into groups or pick a subset that meets several requirements
at once - anything that can be written as yes/no or bounded-count
decisions with a linear or quadratic score and linear rules, even when the
user never says "optimization". Every result is re-validated against the
original document; nothing is ever silently substituted, clamped or
dropped.

When to call each tool:
- get_optimization_capabilities - when you need to know which backends are
  available and enabled and which limits apply, or the accepted schema
  versions. For a small binary problem on a local backend the example below
  already shows the whole document shape.
- validate_optimization_problem - before solving on a remote backend, or
  when the problem is large (many variables, wide integer ranges): it
  returns every semantic error at once, each with a recommended_action,
  plus advisory warnings and the compiled size estimate, before anything
  is spent. On a local backend you may solve directly: an invalid document
  comes back as status "invalid_problem" carrying the same errors and
  recommended_action, so fix the document and solve again.
- recommend_backend - whenever the user did not name a backend. Advisory
  only; you still write the backend into solver.backend.
- solve_optimization - last. Its warnings are the same ones validate gives
  for that backend, followed by any raised during the run: read them before
  trusting an answer that looks weaker than expected.
Local backends are free and make no network request; remote ones spend
vendor quota and need credentials, which is why they get the extra call.
A tool takes only the arguments it declares: any other is refused with an
error naming it, never ignored. Solver settings such as the backend are part
of the document (solver.backend), not tool arguments.

What solve_optimization returns: its detail argument is "compact" unless you
say otherwise. Each solution then lists the variables whose value is not 0 (a
variable not listed is 0) and, in constraint_evaluations, the soft
constraints only: every hard constraint holds in a returned solution, so the
satisfied ones are left out. The closest_candidate of an infeasible result is
shortened the same way and keeps the hard constraints it breaks, and its
hard_violation_rates list only the hard constraints some candidate broke: one
that is not listed was broken by none. Pass detail:
"full" to get every variable and every constraint. Either way the result
repeats all of this for each solution, so for a large problem set
solver.top_k low - 1 when the user needs one answer.

Where the document format is written down: the problem parameter of
solve_optimization publishes the problem JSON schema with one line per
field, and validate_optimization_problem and recommend_backend take that
same document. The annealbridge://schema resource is the same schema with
every field's full description (get_optimization_capabilities returns it
too, as problem_json_schema, when you pass include_schema: true); read it
when the document needs more than the example below shows.
Four prompts (pick_subset, assign, schedule_shifts, schedule_jobs) walk
through turning a request of one of those shapes into a document, each ending
in a complete example.
The resources under annealbridge://examples/ (knapsack, integer_knapsack,
assignment, tsp, shift_scheduling, exam_timetabling, factory_scheduling,
tsp_template, shift_scheduling_week) are complete example documents.

Choosing solver.backend:
- If the user named a backend, use it; it is never substituted.
- Otherwise call recommend_backend and, when its first usable entry is a
  local backend, run that one without asking: local backends are free. The
  reasons say why it leads: an exhaustive backend that fits proves
  optimality; among local heuristics, R_DENSE_STRENGTH marks one that
  reaches the same energy faster on this problem's shape,
  R_EXACT_COUNT_STRENGTH one that finds better answers on it but takes
  longer and cannot be stopped at once, and R_PENALTY_WEAKNESS one with a
  lower hit rate on it. Say in the answer
  which backend ran and why, and whether the result is the proven optimum
  (optimality_proven) - in one plain sentence, without backend identifiers,
  field names or reason codes unless the user asks.
- Ask the user first only when the backend to run is a remote one, which
  spends vendor quota and needs credentials, or when the user asked to
  compare backends or to be consulted: then present the top entries with
  one-line reasons and ask which to run.

Reading an "infeasible" result:
- status "infeasible" alone does not mean the problem has no solution. Read
  infeasibility_proven first. Only when it is true (an exhaustive backend
  enumerated every assignment and none was feasible) may you tell the user
  that no solution exists.
- When it is false, a heuristic or remote backend found no feasible solution
  this time, which proves nothing: say exactly that, never "there is no
  solution", and offer a next step - an exhaustive backend if
  recommend_backend lists one as usable (it settles the question), another
  backend or more reads, or relaxing the requirement that infeasibility
  shows was rejected most often.

Rules a first document most often breaks:
- Only the fields the problem JSON schema declares exist. A field the schema
  does not declare (at any level) is rejected as UNKNOWN_FIELD naming its
  path, in an invalid_problem (valid: false) result like any other error;
  it is never ignored, so an invented field can never silently change the
  problem.
- An integer variable needs "type": "integer" with both lower_bound and
  upper_bound.
- Schema version: "version": "1.0" covers binary variables and linear
  constraints. Integer variables need "version": "1.1" or later, any
  cardinality_constraints entry needs "version": "1.2" or later, and a
  document that uses index_sets, parameters, variable_families or any
  *_templates field needs "version": "1.3". Each version accepts everything
  the ones before it may contain, with the same meaning.
- A rule that exactly, at most or at least k of a set of binary variables
  are chosen (each exam in exactly one slot, at most one of two clashing
  picks, at least two of these) belongs in cardinality_constraints, not in
  constraints: an entry names the counted binary variables in "variables"
  and takes "operator" ("==", "<=" or ">=") and "rhs" k, plus a weight when
  soft. It means the same as a linear constraint with every coefficient 1,
  but a hard at-most-one ("<=" with rhs 1) is then compiled on a bqm backend
  without a slack variable. A weighted sum, or a sum over integer
  variables, stays a linear constraint. constraints itself is still
  required: write "constraints": [] when every rule is a cardinality one.
- The objective is still required when there are rules but nothing to score:
  write {"direction": "minimize", "linear_terms": []}.
- Inequality constraints (<=, >=) need integer coefficients and an integer
  rhs. Soft constraints need a positive weight in objective-value units;
  hard constraints must not carry one.
- Leave solver.penalty_multiplier at its default: hard-constraint penalties
  are managed by the server. The one reason to change it is a previous
  result that was infeasible on a remote backend.
- Leave solver.postprocess at its default, "auto": on a backend that is not
  exhaustive it repairs and locally improves the best few samples whenever
  the problem has a hard constraint, on this server's CPU and for no vendor
  quota; every such solution is re-validated and marked by its source field.
  A problem too large for it is solved without it and carries a
  POSTPROCESS_SKIPPED warning. "none" switches it off.
- Order and timing ("B starts only after A has finished", one job at a time
  per machine): one binary per task and start slot, "==" 1 over each task's
  slots. Never compare weighted sums of start times: heuristics rarely
  satisfy that. For A of length d before B, write for every slot t one hard
  "<=" 1 cardinality constraint over the variables "A starts at t or later"
  and "B starts before t + d"; for a machine, one per slot over the starts
  that would occupy it. Read annealbridge://examples/factory_scheduling
  first.
- When the user is waiting on a large problem, set
  solver.wall_clock_limit_seconds on a local heuristic backend: the solve
  stops there and returns what it has, with wall_clock_limit_reached.

Templates ("version": "1.3"), for a problem too large or too regular to list
entry by entry (every city at every tour position, every person on every
shift): declare index_sets (named lists of elements), parameters (numbers
keyed by elements, one {"key": [...], "value": n} row each) and
variable_families (one variable per combination of index sets), then write
objective.linear_term_templates, objective.quadratic_term_templates,
constraint_templates or cardinality_constraint_templates. A template binds
indexes with for_each items such as "i in city", keeps the bindings whose
where conditions all hold ("i != j", "i < j", "dist[i,j] > 0"), and refers
to a variable as x[i,p+1] and to a parameter as dist[i,j]; a shift such as
p+1 needs an index set with "order": "linear" or "cyclic". A template cannot
name a literal element such as x[a,0]: bind an index and filter it with
where or a 0/1 parameter. Templates are expanded before anything else, into
generated names such as x[a,0] and ids such as city_once[a] that solutions
and constraint_evaluations use; a generated variable no term or constraint
uses is left out, with a warning, and an error names the template's own
path. Read the tsp_template resource before writing a first template
document.

A minimal complete problem (maximize value under a weight limit):
"""
    + json.dumps(EXAMPLE_PROBLEM, indent=2)
    + "\n"
)


def _package_version() -> str:
    """The installed distribution's version, or ``"unknown"`` outside one."""
    return package_version()


class AnnealBridgeServer(MCPServer):
    """``MCPServer`` with this server's rules for what a host is shown.

    ``tools/list`` is answered through :meth:`list_tools`, a public method of
    the SDK, so overriding it is the one place where the published schemas
    can differ from the ones the SDK derives — without touching the argument
    models the SDK validates a call against or the models it validates a
    result against. See ``tool_surface`` for what the transform does and why.

    ``tools/call`` reaches :meth:`call_tool`, equally public, where a call
    carrying an argument its tool does not declare is refused before the SDK
    sees it: the SDK's argument models would drop the argument silently and
    run the tool as if it had never been sent.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # Tool name -> the argument names it declares, filled on first use
        # (the tools register at import time, after this object is built).
        self._declared_arguments: dict[str, frozenset[str]] = {}

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any],
        context: "Context[Any, Any] | None" = None,
    ) -> Any:
        """Call a tool, refusing any argument the tool does not declare.

        Raises :class:`ToolError` naming the undeclared arguments, which the
        SDK returns to the host as an ``isError`` result and logs at INFO
        without a traceback. Everything else, an unknown tool name included,
        is the SDK's own behaviour.
        """
        declared = await self._arguments_of(name)
        if declared is not None:
            unknown = arguments.keys() - declared
            if unknown:
                raise ToolError(
                    f"Error executing tool {name}: "
                    + unknown_argument_message(name, unknown, declared)
                )
        return await super().call_tool(name, arguments, context)

    async def _arguments_of(self, name: str) -> frozenset[str] | None:
        """The argument names tool ``name`` declares, or None for no such tool."""
        if name not in self._declared_arguments:
            self._declared_arguments = {
                tool.name: frozenset(tool.input_schema.get("properties", {}))
                for tool in await super().list_tools()
            }
        return self._declared_arguments.get(name)

    async def list_tools(self) -> "list[MCPTool]":
        """The registered tools, their schemas in the compact published form."""
        return [
            tool.model_copy(
                update={
                    # A docstring keeps the indentation of its source lines.
                    "description": inspect.cleandoc(tool.description or ""),
                    "input_schema": published_input_schema(tool.input_schema),
                    "output_schema": (
                        None
                        if tool.output_schema is None
                        else published_output_schema(tool.output_schema)
                    ),
                }
            )
            for tool in await super().list_tools()
        ]


mcp = AnnealBridgeServer(
    "AnnealBridge",
    instructions=SERVER_INSTRUCTIONS,
    version=_package_version(),
)


_state: AppState | None = None


def get_state() -> AppState:
    """The process-wide state, built from the environment on first use.

    ``main()`` builds it before serving, so this lazy path is only taken
    when the server is used without ``main()`` (``mcp dev``, an embedding
    host, a test). It runs inside a tool call, where ending the process is
    not an option: invalid settings are raised as a ``ToolError`` carrying
    the same operator-formatted message ``main()`` prints (it never echoes a
    value), so the client reads the reason instead of a generic crash and
    the server logs one line instead of a traceback. The state stays unset,
    so the next call tries again.
    """
    global _state
    if _state is None:
        try:
            _state = build_state()
        except SettingsError as exc:
            raise ToolError(str(exc)) from None
    return _state


def reset_state(state: AppState | None = None) -> None:
    """Replace (or clear) the process-wide state; used by tests to inject policy."""
    global _state
    _state = state


def _host_argument(value: str) -> str:
    """argparse ``type`` for ``--host``: the environment's rule, verbatim.

    Raising :class:`argparse.ArgumentTypeError` keeps argparse's own reason
    (which would only say "invalid value") from replacing ours, and ends the
    process with exit code 2 and one line instead of a traceback.
    """
    try:
        return validate_http_host(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None


def _port_argument(value: str) -> int:
    """argparse ``type`` for ``--port``: an integer in 1–65535, 0 included in
    the refusal (an ephemeral port no host can be pointed at)."""
    try:
        port = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(
            "port must be an integer between 1 and 65535"
        ) from None
    try:
        return validate_http_port(port)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None


def _add_version_argument(parser: argparse.ArgumentParser) -> None:
    """``--version``: print ``annealbridge <version>`` and exit 0, with the
    same text and help as the CLI's ``--version``."""
    parser.add_argument(
        "--version",
        action="version",
        version=f"annealbridge {package_version()}",
        help="Show the version and exit.",
    )


# Each --log-level choice and the root-logger level it selects.
_LOG_LEVELS = {
    "debug": logging.DEBUG,
    "info": logging.INFO,
    "warning": logging.WARNING,
    "error": logging.ERROR,
}


def _add_log_level_argument(parser: argparse.ArgumentParser) -> None:
    """``--log-level``: the root logger's level, ``warning`` by default.

    Declared through this one helper on both parsers in :func:`main` — the
    early one that must know the level before the settings are read, and the
    full one that lists it in ``--help`` — so the two cannot disagree on its
    choices or default."""
    parser.add_argument(
        "--log-level",
        choices=tuple(_LOG_LEVELS),
        default="warning",
        help=(
            "Logging level; logs go to stderr only (default: warning). "
            "'info' adds summary lines for every solve."
        ),
    )


def main(argv: Sequence[str] | None = None, prog: str = "annealbridge-mcp") -> None:
    """Entry point for ``annealbridge-mcp`` (spec §25).

    stdio is the default transport. Streamable HTTP binds 127.0.0.1:8000
    unless overridden; exposing it beyond localhost requires an explicit
    ``--host`` — an empty one is refused, never read as "every interface".
    Host and port obey the same rule whether they come from the environment
    or from an override. Tool registration happens at import time via the
    tools module; this function only parses arguments and runs the transport.
    Invalid ``ANNEALBRIDGE_*`` settings — refused when read, or when the
    service is wired from them — are reported on stderr and end the process
    with exit code 2 instead of a traceback. Logs go to stderr only, in the
    ``%(asctime)s %(levelname)s %(name)s: %(message)s`` format, at the level
    ``--log-level`` selects for either transport: ``warning`` by default, so
    a host that shows the server's stderr sees warnings and errors only;
    ``info`` adds the per-solve summary lines. ``--log-level`` is parsed
    before the settings are read, because logging must be configured by
    then; an invalid value ends the process with argparse's exit code 2.

    ``--version`` is answered first, before the settings are read, by
    ``mcp_entrypoint.answer_version_request``: it prints
    ``annealbridge <version>`` and exits 0 even when those settings are
    invalid, and logs no unknown-variable warning. The shim answers it the
    same way before importing this module, which is how a core-only install
    still gets the version.

    The ``annealbridge-mcp`` console script does not point here directly: it
    enters through ``annealbridge.interfaces.mcp_entrypoint``, which imports
    this module lazily so a core-only install (no ``[mcp]`` extra) reports the
    missing dependency instead of raising ``ModuleNotFoundError``. Running
    ``python -m annealbridge.interfaces.mcp.server`` still reaches this
    function unchanged.

    ``argv`` and ``prog`` exist for the ``annealbridge mcp`` subcommand, which
    reaches this function through the same missing-extra guard with the
    arguments Typer did not consume. They default to ``sys.argv[1:]`` and
    ``annealbridge-mcp``, so the console script's behaviour is unchanged.
    """
    # Only --version is recognised here; everything else, --help included,
    # is left to the full parser, which needs the settings for its defaults.
    # The same check the console-script shim runs, so ``python -m`` and a
    # direct call answer it identically.
    answer_version_request(argv, prog)
    # Only --log-level is parsed here, by a parser that knows nothing else:
    # parse_known_args leaves every other argument, --help included, to the
    # full parser below. An invalid level ends the process here with
    # argparse's usage line and exit code 2, before any logging is set up.
    log_level_parser = argparse.ArgumentParser(prog=prog, add_help=False)
    _add_log_level_argument(log_level_parser)
    log_level = log_level_parser.parse_known_args(argv)[0].log_level
    # Logging is configured before the settings are read, so even the
    # unknown-variable WARNING they may log comes out in this format; the
    # default level, WARNING, still lets it through.
    # ``force=True`` is required: constructing ``MCPServer`` at import time
    # already ran the SDK's own ``basicConfig`` (a rich handler), and a plain
    # ``basicConfig`` does nothing once the root logger has a handler. The
    # replaced handler carried no filter — redaction happens before a message
    # is logged, in the code that logs it — so nothing is lost with it. The
    # one handler writes to stderr: under stdio, stdout is the protocol
    # channel and must carry nothing else.
    logging.basicConfig(
        stream=sys.stderr,
        level=_LOG_LEVELS[log_level],
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        force=True,
    )
    try:
        settings = load_settings()
    except SettingsError as exc:
        exit_on_settings_error(exc)
    parser = argparse.ArgumentParser(
        prog=prog,
        description="Run the AnnealBridge MCP server.",
    )
    # Already answered above; declared again so --help lists it.
    _add_version_argument(parser)
    # Already applied above; declared again so --help lists it and the full
    # parser does not refuse it as unrecognised.
    _add_log_level_argument(parser)
    parser.add_argument(
        "--transport",
        choices=("stdio", "streamable-http"),
        default="stdio",
        help="Transport protocol (default: stdio).",
    )
    parser.add_argument(
        "--host",
        type=_host_argument,
        default=settings.http_host,
        help=(
            "Bind address for streamable-http (non-empty, no whitespace; "
            f"default: {settings.http_host}; ignored for stdio). Binding "
            "beyond localhost must be requested explicitly; an empty value "
            "is refused rather than treated as every interface."
        ),
    )
    parser.add_argument(
        "--port",
        type=_port_argument,
        default=settings.http_port,
        help=(
            f"Port for streamable-http (1-65535; default: {settings.http_port}; "
            "ignored for stdio)."
        ),
    )
    args = parser.parse_args(argv)

    # The settings were validated above; wire the state from them now so
    # the first tool call cannot hit a configuration error. Wiring can still
    # refuse them (a backend declaring a limit the policy has no value for),
    # and that ends the process the same way as an invalid setting.
    try:
        state = build_state(settings)
    except SettingsError as exc:
        exit_on_settings_error(exc)
    reset_state(state)
    # Ensure the tools, prompts and resources are registered on `mcp`
    # before serving (the package import registers all three).
    import annealbridge.interfaces.mcp  # noqa: F401

    if args.transport == "streamable-http":
        mcp.run("streamable-http", host=args.host, port=args.port)
    else:
        mcp.run("stdio")


if __name__ == "__main__":
    # Under ``python -m`` this file runs as the ``__main__`` module, which is a
    # *different* module object from ``annealbridge.interfaces.mcp.server`` —
    # with its own ``mcp`` instance that the tools never register on. Delegate
    # to the canonical module so exactly one server instance exists. Loading
    # this file *by path* (``mcp dev .../server.py``) creates the same toolless
    # duplicate and cannot be delegated away, so point the Inspector at the
    # package's ``__init__.py`` instead.
    from annealbridge.interfaces.mcp.server import main as _canonical_main

    _canonical_main()
