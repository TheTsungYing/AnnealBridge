[← Back to README](../README.md) · [Documentation index](README.md)

# MCP server

This page covers the `annealbridge-mcp` server: how to install it, the four
tools it exposes alongside its four prompts and eleven resources, how to
configure Claude Desktop and other MCP hosts, the streamable-http transport,
the MCP Inspector, and when an agent should call each tool.

The server is a thin adapter. Each tool fetches the wired-up service, calls
into the core, and returns the core's model — the same code path the
[CLI](cli.md) uses, so an agent and the command line always get the same
answer. `solve_optimization` reports it in a shorter form unless asked for
all of it (see [Compact and full results](#compact-and-full-results)).

## Installation

The MCP server lives behind an extra:

```bash
pip install "annealbridge[mcp]"
```

That adds the `mcp>=2.1,<3` dependency. The core install (and the
`annealbridge` CLI) does not depend on `mcp` at all.

With [uv](https://docs.astral.sh/uv/) there is nothing to install by hand:
`uvx` resolves the package with its extra into an isolated, cached environment
and runs the console script from there. This is the form the host
configurations below use.

```bash
uvx --from "annealbridge[mcp]" annealbridge-mcp
```

The first `uvx` start has to resolve and download the dependency tree — numpy,
dimod, dwave-samplers and the rest — which can take tens of seconds. MCP hosts
put a timeout on starting a server, so that first start can be reported as
disconnected and look like a broken install. Run it once in a terminal before
pointing a host at it:

```bash
uvx --from "annealbridge[mcp]" annealbridge-mcp --version
```

That builds the environment and prints the version; every later start the host
makes reuses the cache and is quick.

`pipx install "annealbridge[mcp]"` is the equivalent that puts
`annealbridge-mcp` on the `PATH` permanently.

The same server is also reachable as a subcommand of the CLI:

```bash
annealbridge mcp
```

The two entry points are interchangeable — every argument, `--help` and
`--version` included, reaches the same parser, and a missing `[mcp]` extra
ends both the same way. The subcommand exists for the
[MCP Registry](#mcp-registry), whose command layout cannot express a console
script whose name differs from the PyPI project.

The `annealbridge-mcp` command itself is installed either way, extra or not.
Without the extra the server does not start: any invocation other than
`--version` — no arguments, `--help` and every transport option included —
prints one line on stderr,

```console
$ annealbridge-mcp
Error: the MCP server needs the optional "mcp" dependency; install it with: pip install "annealbridge[mcp]"
```

and ends with exit code `2`, leaving stdout empty — a missing extra is
reported, never a `ModuleNotFoundError` traceback. Install the extra and the
same command works.

`--version` is the one exception, because the version of the installed
package is worth knowing whether or not the server can run. Without the extra
it still prints `annealbridge <version>` on stdout and ends with exit code
`0`, and adds one line on stderr saying what the server itself would need:

```console
$ annealbridge-mcp --version
annealbridge <version>
Note: the MCP server itself needs the optional "mcp" dependency; install it with: pip install "annealbridge[mcp]"
```

With the extra installed, `--version` prints the same stdout line without the
note; its output is exactly what it was before.

An installed `mcp` release too old for this version of AnnealBridge is
reported like a missing extra — one stderr line, exit code `2`, no
traceback — with an upgrade hint instead:

```console
$ annealbridge-mcp
Error: the installed "mcp" package is not compatible with this version of annealbridge; upgrade it with: pip install --upgrade "annealbridge[mcp]"
```

Run it with no arguments for stdio, the default transport:

```bash
annealbridge-mcp
```

Configuration comes from the `ANNEALBRIDGE_*` environment
([Configuration](configuration.md)). The settings are read and validated
before the transport starts: an invalid value — or settings the service
refuses to be wired from, such as a registered backend declaring a limit key
the policy has no value for — is reported on stderr as one `Error: ...` line
and ends the process with exit code `2` rather than a traceback, so a
misconfigured server fails at launch instead of on the first tool call. A
missing `[mcp]` extra ends the same way, with the same exit code (`--version`
aside, as described above).

Logs go to stderr, one line per record in the form
`<asctime> <LEVEL> <logger name>: <message>`, which keeps stdout clean for
the stdio protocol. The default level is `WARNING`, so a server running
normally writes nothing per call; the unknown-variable `WARNING` is still
printed at that default. `--log-level {debug,info,warning,error}` (see
[Streamable HTTP](#streamable-http) for the full argument list) changes the
level for either transport. At `--log-level info` each call is traced: a
successful local solve logs one line summarising the problem and three per
attempt — the compile, the backend and the attempt's outcome — and a
rejected problem document or a tool error is logged at `INFO` as well. That
format and level are set up by the entry point, so they apply to
`annealbridge-mcp`, `annealbridge mcp` and
`python -m annealbridge.interfaces.mcp.server`; a use that bypasses it
(`mcp dev`, an embedding host, an in-memory `Client(mcp)`) keeps the MCP
SDK's own log handler, format and level, and `--log-level` does not apply to
it.

Used without the entry point, the server builds its service on the first
tool call instead of at launch. An invalid setting then cannot end the
process: that call returns a tool error,
`Error executing tool <name>: <settings message>`, naming the variable but
never its value, the server logs it at `INFO` without a traceback,
and the next tool call tries again.

### Upgrading

`uvx` resolves the newest version on its first run and reuses that cached
environment afterwards, so a host configured as above keeps starting the
version it fetched the first time: a later release on PyPI does not reach it
on its own. Drop the cached environment and restart the host to move forward.

```bash
uv cache clean annealbridge
```

`uv`'s `--refresh` flag forces the same re-resolution on a single run. Putting
it in a host configuration re-resolves on every launch, which costs a network
round trip each time the host starts the server and fails when the machine is
offline, so it suits a one-off check rather than a permanent entry.

A pip or pipx install upgrades the usual way, with
`pip install --upgrade "annealbridge[mcp]"` or `pipx upgrade annealbridge`.

`annealbridge-mcp --version` prints the version that would actually run, and
every `solve_optimization` result carries the same string as
`annealbridge_version` — the two are the fastest way to tell a stale cached
environment from a current one.

### MCP Registry

The server is published to the [MCP Registry](https://registry.modelcontextprotocol.io)
as `io.github.TheTsungYing/annealbridge`, described by `server.json` in the
repository root. A registry client resolves that entry to:

```bash
uvx --from=annealbridge[mcp] annealbridge mcp
```

which is why the CLI carries an `mcp` subcommand: the registry composes a
package command as `<runtimeHint> <runtimeArguments> <identifier>
<packageArguments>`, and `identifier` must be the PyPI project name
(`annealbridge`) because the registry proves ownership by looking for an
`mcp-name: io.github.TheTsungYing/annealbridge` line in the package
description PyPI renders from `README.md`. That line must therefore survive in
the README, and a release that drops it breaks the next registry publish.

`server.json` pins a concrete version in two places — the server version and
the package version — and both must equal the `pyproject.toml` version of the
release being published. The release workflow checks all three against the tag
before it builds anything, then publishes to the registry over GitHub OIDC
once the new version is visible on PyPI, so the two stay in step without a
stored credential.

## Tools

| Tool | Input | Returns |
| --- | --- | --- |
| `get_optimization_capabilities` | `include_schema` (optional, default `false`) | `OptimizationCapabilities` |
| `validate_optimization_problem` | `problem` | `ProblemValidationResult` |
| `recommend_backend` | `problem` | `BackendRecommendationResult` |
| `solve_optimization` | `problem`, `detail` (optional, default `"compact"`) | `SolveResult` plus `detail` |

`problem` is an `OptimizationProblem` document — see
[Problem format](problem-format.md). Every tool returns a structured result
derived from its return type, so a host gets a typed output schema rather than
free text; the shapes are described in [Output format](output-format.md).
Every field of those schemas carries a description, so an agent reading a
result does not have to guess what a field means — that `energy` is for
debugging only, or that `feasible_samples` counts deduplicated candidates.
`tools/list` publishes the first sentence of each field's description; the
full text is in [Output format](output-format.md) for the results and in the
problem model's own schema for the input (see [Context cost](#context-cost)).

The three tools that do real work run the synchronous, CPU-bound core in a
worker thread, so one large problem cannot freeze the event loop and with it
every other client of the server.

### Server instructions

At initialize the server hands the host a short instructions text alongside
its name and version (the installed package version). It is guidance for the
agent, and what an agent sees of it depends on the host: hosts cut the
instructions, defer the tool descriptions, or do both. The guidance is
therefore delivered in three layers, and `tests/mcp/test_host_limits.py` holds
each one inside the limits that are known.

| Layer | What it carries | Held to |
| --- | --- | --- |
| Instructions, first line | what the server is for and when to call it | 250 characters |
| Instructions, first paragraph | the same, plus "prefer it to working the answer out yourself" and which tool to call | 512 characters |
| Instructions, whole text | how to answer the user, how to use the tools, what an `infeasible` result allows the agent to say, and the few modeling rules no error message would teach | 4,096 characters; the answer rules end within the first 2,048 |
| Tool descriptions | when to call each tool; `solve_optimization` ends in the same infeasible and answer rules, word for word | 4,096 characters each |
| `annealbridge://guide` | everything longer, read when it is needed (see [Resources](#resources)) | no host limit |

The limits, as read on 2026-12-24:

| Host | What it does | Source |
| --- | --- | --- |
| Claude Code | Cuts server instructions, and the description of a tool that loads upfront, after 4,096 characters (2,048 before v2.1.296). By default it defers MCP tools: a session starts with the tool names and the instructions only. A tool found through tool search gets 16,384 characters, but the search itself matches only the part within the shorter limit. | [Claude Code: MCP](https://code.claude.com/docs/en/mcp) |
| Codex | Until a tool of the server is loaded, shows the model the first line of the instructions only, at most 250 characters. | [`tools.rs`, `rust-v0.171.0`](https://github.com/openai/codex/blob/rust-v0.171.0/codex-rs/core/src/context/world_state/tools.rs) |
| Codex | Advises server authors to keep the first 512 characters of the instructions self-contained. | [Codex: MCP](https://learn.chatgpt.com/docs/extend/mcp.md?surface=cli) |

Other hosts may have limits of their own that are not known here.

The answer rules are in the instructions, in the `solve_optimization`
description and in every [prompt](#prompts) on purpose: a host that cuts or
defers one of them still delivers another. All three are built from one text,
so they cannot disagree. Neither the instructions nor the guide names a
configuration value or a limit; those come from
`get_optimization_capabilities`.

**The first paragraph** names the everyday requests the server is for —
schedule, roster, assign, pick within a limit, group, order — so an agent
reaches for it when the user never says "optimization", and tells it to prefer
the server to working the answer out itself even for a small case, because the
result is re-validated against the original rules.

**The answer rules** are for a user who knows the problem but not
optimization. What the user says must hold becomes a hard rule and what would
be nice a soft one with a weight; the agent asks only when it cannot tell
which is meant. Rules with nothing to score are written with
`"linear_terms": []` in the `objective`; only the relative size of the weights
then matters, so an ordinary wish gets 1 and one the user stresses gets more.
The agent does not ask the user to confirm the rules before a local solve,
which is free: it solves, then lists the rules as it understood them and any
assumption it made, for the user to correct. The result is a table in the
user's own terms (people by shifts, machines by time slots) instead of
variable names, followed by whether each of the user's rules is kept. Every
hard rule holds in a returned solution; the soft ones are read from
`constraint_evaluations`, where a wish written as several constraints is kept
only if all of them are satisfied. The agent never changes a returned solution
by hand: a roster with two shifts swapped to grant one more wish is one the
server has not checked. To meet the wish it raises the wish's weight or
`num_reads` and solves again, so that what the user gets has been
re-validated. It never turns a wish into a hard rule or drops a variable to get
there: either one changes the problem the user described. Which method ran and
whether the result is proven the best take one plain sentence, without backend identifiers, field
names or reason codes unless the user asks. All of it is in the user's
language.

**How to use the tools.** On a local backend the agent goes straight to
`solve_optimization`: an invalid document comes back as `invalid_problem`
carrying the errors and recommended actions `validate_optimization_problem`
would give. A remote backend or a large problem is validated first. A backend
the user named is used as given and never substituted; otherwise the agent
calls `recommend_backend` and, when the first usable entry is a local backend,
runs it **without asking** — local backends are free, and a question before
every solve is a round trip the user did not ask for. It asks first in two
cases only: the backend to run is a remote one, which spends vendor quota, or
the user wanted to compare backends. The server's own rule is unchanged:
`recommend_backend` advises, and `solve_optimization` runs exactly the backend
the document names. Before a first document the agent is sent to
`annealbridge://guide`.

**When the status is `infeasible`** the agent reads `infeasibility_proven`
first. Only when it is `true` — an exhaustive backend enumerated every
assignment and none was feasible — may it tell the user that no solution
exists. When it is `false`, a heuristic or remote backend found no feasible
solution this time, which proves nothing: the agent says exactly that and
offers another backend, more reads or a relaxed rule. Either way it names the
rule that `infeasibility` shows was broken most often, in the user's words,
and offers concrete ways out, such as one more person or a later deadline. It
presents the rule as a lead, not as the cause: the rates count how often each
constraint was broken, and when two people working one shift each are to cover
three shifts, every constraint is broken equally often. In such a tie the
agent says so and tells which rule the `closest_candidate` still breaks, such
as a shift nobody covers, as a diagnosis and never as an answer.

**The rules no error message will catch** are the ones an agent would
otherwise never learn, because a document that breaks them is still valid:
leave `solver.penalty_multiplier` and `solver.postprocess` at their defaults,
and write [order and timing](problem-format.md#order-and-timing-scheduling) as
at-most-one constraints, never as an inequality over start times. Solver
settings such as the backend belong in the document, not in the call (see
[Tool arguments](#tool-arguments)).

**The guide**, `annealbridge://guide`, holds what used to make the
instructions too long to arrive:

- when each tool is worth a call, in full;
- where the document format is written down: the `problem` parameter of
  `solve_optimization` publishes the problem schema with one line per field,
  `validate_optimization_problem` and `recommend_backend` take that same
  document, and the `annealbridge://schema` resource (or
  `get_optimization_capabilities` with `include_schema: true`) has every
  field's full description; the four [prompts](#prompts) and the example
  [resources](#resources) are listed there too;
- how to choose a backend, including what the reason codes mean — an
  exhaustive backend that fits proves optimality, `R_DENSE_STRENGTH` marks a
  local heuristic that reaches the same energy faster on this problem's shape,
  `R_EXACT_COUNT_STRENGTH` one that finds better answers on it but takes longer
  and `R_PENALTY_WEAKNESS` one with a lower hit rate on it;
- how to read an `infeasible` result, including that an exhaustive backend, if
  `recommend_backend` lists one as usable, settles the question;
- the rules a first document most often breaks: schema version `1.1` or later
  for integer variables, `1.2` or later for cardinality constraints and `1.3`
  for templates, each version accepting everything the ones before it do; a
  counting rule — exactly, at most or at least *k* of a set of binary
  variables — written in `cardinality_constraints`, where a hard at-most-one
  needs no slack variable on a bqm backend; integer coefficients on
  inequalities; unknown fields being rejected; `solver.postprocess` in detail;
  order and timing in full; when to set `solver.wall_clock_limit_seconds`;
- [templates](problem-format.md#templates-version-13) — index sets,
  parameters, variable families and template lists that the server expands,
  for a problem whose rules repeat over sets;
- what a result leaves out by default and how to ask for all of it (see
  [Compact and full results](#compact-and-full-results)), and the advice to
  keep `solver.top_k` small for a large problem;
- one complete minimal problem, so an agent learns the document shape before
  its first call rather than from its first error.

Most rules in the guide are also enforced: an agent on a host that cannot read
resources learns them from the errors of its first attempt, each with a
recommended action.

A `problem` argument that does not fit the schema — a field the schema does
not declare at any level (refused, never dropped), a missing required field,
a value of the wrong type, or a `problem` that is not an object — is not a
tool error. `validate_optimization_problem`, `recommend_backend` and
`solve_optimization` parse the argument themselves and answer with a
structured result, `valid: false` or `status: "invalid_problem"`, whose
`errors` list every such field at once as `UNKNOWN_FIELD`, `MISSING_FIELD` or
`INVALID_FIELD_VALUE` with its path — the same shape as the result for a
semantic error, which follows once the document fits the schema. Only
`solve_optimization` publishes the full problem model as its input schema,
with `additionalProperties: false` at every level, so a schema-aware host may
refuse such a document before sending it to that tool.
`validate_optimization_problem` and `recommend_backend` publish `problem` as a
plain object that points at the schema (see [Context cost](#context-cost)),
so a document given to them always reaches the server, which answers with
the structured errors above. Three kinds of call are still tool errors
rather than structured results: a call with no `problem` argument at all and
an argument other than `problem` with a type or a value the tool cannot take,
both refused by the MCP SDK, and
a call carrying an argument the tool does not declare, refused by the server
(see [Tool arguments](#tool-arguments)). See
[Schema errors](errors.md#schema-errors) and
[Unknown fields are rejected](problem-format.md#unknown-fields-are-rejected).

### Tool arguments

Each tool takes only the arguments listed in the table above, and an argument
a tool does not declare is refused, never ignored. The MCP SDK on its own
drops such an argument without a word: a `solve_optimization` call carrying
`"backend": "exact"` beside `problem` used to run on whatever backend the
document named and return `success`, while the agent believed it had chosen
`exact`. The server now refuses the call before the tool runs, for all four
tools, with a tool error (`isError: true`):

```text
Error executing tool solve_optimization: unknown argument "backend"; solve_optimization takes only: detail, problem. An argument a tool does not declare is refused, never ignored. Solver settings are part of the problem document, not tool arguments: write problem.solver.backend.
```

The message names every undeclared argument and the arguments the tool does
take. When a name is a solver setting, it points at `problem.solver.<name>`;
when it is another top-level field of the problem document, such as
`variables`, it says `The problem argument is the whole document: put
problem.variables inside it.` Only argument names are reported — in their
JSON spelling, each cut to 64 characters, at most five listed — and never
their values. Each tool's published input schema carries
`additionalProperties: false` at its top level, so the rule is visible before
a call is made.

Two lenient readings are kept on purpose, because neither discards anything
the caller sent:

- `problem` may arrive as a JSON string instead of an object — some hosts
  serialise nested objects that way. The MCP SDK parses the string first,
  and the result is exactly the one the object would have given. A string
  that is not JSON is still answered with a structured `INVALID_FIELD_VALUE`
  error ("the problem must be a JSON object"), not a tool error.
- `include_schema` accepts an unambiguous spelling of a boolean, such as
  `"true"`, `"yes"`, `"no"` or `1`. A value that cannot be read as either,
  such as `"maybe"`, is refused by the MCP SDK as a tool error.

`detail`, the optional argument of `solve_optimization`, takes exactly
`"compact"` (the default) or `"full"`. Any other value, `null` included, is
refused by the MCP SDK as a tool error that names both (`Input should be
'compact' or 'full'`), and nothing is solved: a misspelt value is never read as
the default. It is an argument of the call, not a field of the document,
because it changes what is reported and not what is solved.

A call is therefore a tool error, rather than a structured result, in exactly
three cases: it carries no `problem` argument where one is required (refused
by the MCP SDK), an argument has a type or a value the tool cannot take
(refused by the MCP SDK), or it carries an argument the tool does not declare
(refused by the server). Each is logged at `INFO`, which `--log-level info` shows (see
[Installation](#installation)).

### Context cost

Most hosts place the tool descriptions and input schemas from `tools/list`,
and the instructions from initialize, in the model's context for the whole
session, so their size is a cost every conversation pays before the first
call. Whether a host also shows the model the output schemas differs from
host to host. The figures below are what the server returns, measured as the
number of characters of each tool definition serialised to JSON (by alias,
`null` fields left out, non-ASCII characters kept as they are), summed, plus
the number of characters of the instructions text. They are not a
measurement of what any particular host puts in the model's context.

| | 0.5.0 | 0.6.0 | 0.7.0 | Unreleased |
| --- | ---: | ---: | ---: | ---: |
| `tools/list` | 159,666 | 62,794 | 62,914 | 64,406 |
| Instructions | 8,315 | 9,692 | 11,833 | 3,744 |
| **Total** | **167,981** | **72,486** | **74,747** | **68,150** |

In 0.5.0 the full problem schema, about 36,200 characters, appeared once in
each of the three tools that take a `problem`. The instructions grew in 0.7.0
mainly by the rules for answering a user who does not know optimization and
for order and timing; since then the longer guidance, 11,456 characters, is the
`annealbridge://guide` resource, which costs nothing until an agent reads it.
The tools measure:

| Tool | 0.7.0 | Unreleased |
| --- | ---: | ---: |
| `get_optimization_capabilities` | 6,176 | 6,197 |
| `validate_optimization_problem` | 4,796 | 4,796 |
| `recommend_backend` | 5,811 | 5,993 |
| `solve_optimization` | 46,131 | 47,420 |

In `solve_optimization` the input schema takes about 26,200 characters and the
output schema about 17,100.

At a rough four characters per token, the current total is in the order of
17,000 tokens, against about 19,000 in 0.7.0 and 42,000 in 0.5.0; that is an
estimate, not a count from any tokenizer.

The reduction from 0.5.0 to 0.6.0 comes from three changes, all at the
`tools/list` boundary:

- **One copy of the problem schema.** Only `solve_optimization` publishes the
  full problem schema for its `problem` parameter.
  `validate_optimization_problem` and `recommend_backend` publish `problem`
  as `{"type": "object", "description": ...}`, the description pointing at
  `solve_optimization`'s `problem` parameter, the `annealbridge://schema`
  resource and `get_optimization_capabilities` with `include_schema: true`.
- **First sentences in the schemas.** Every description inside a published
  input or output schema is cut to its first sentence, and the property
  `title` that pydantic derives from a field's name is left out. Types,
  enums, bounds, defaults, `required` and `additionalProperties` are copied
  as they are, so the published schemas describe exactly the same documents
  and results as before. The descriptions of a tool's own parameters
  (`problem`, `include_schema`, `detail`) are kept whole.
- **Shorter tool descriptions.** The docstring indentation is removed, and
  paragraphs that repeated the server instructions are gone.

None of this loses the full text. The `annealbridge://schema` resource,
`annealbridge export-schema` and `get_optimization_capabilities` with
`include_schema: true` still return `OptimizationProblem`'s own schema,
word for word, every field's full description included; the full
description of every result field is in [Output format](output-format.md).
Nor does it loosen what the server accepts: all three tools that take a
`problem` hand it to the same parser, so an unknown field, a missing field or
a value of the wrong type at any level still comes back as `UNKNOWN_FIELD`,
`MISSING_FIELD` or `INVALID_FIELD_VALUE` with its path and a
`recommended_action`.

`tests/mcp/test_tools_list.py` holds the line: the total above must stay
within 68,500 characters, and the input schemas of
`validate_optimization_problem` and `recommend_backend` within 1,000
characters each. (The limits of single hosts are a separate matter; see
[Server instructions](#server-instructions).) A change that crosses the budget is meant to be shortened,
or the budget raised deliberately and the figures on this page updated with
it.

### `get_optimization_capabilities`

Describes what this server accepts and which backends are usable right now.

- **Input:** `include_schema`, an optional boolean that defaults to `false`.
  The problem JSON schema is roughly three quarters of the full response, so
  it is left out unless it is asked for: the backend list an agent usually
  wants is a fraction of the size. Pass `true` when the schema itself is
  needed — an unfamiliar field, the exact shape of an integer variable, or
  anything the example in the [modeling guide](#resources) does not cover.
- **Returns:** `OptimizationCapabilities` — the supported variable types,
  constraint operators and objective terms, the accepted schema versions,
  whether inequalities require integer coefficients, the installed package
  version (`annealbridge_version`), `problem_json_schema` (only when
  `include_schema` is `true`, otherwise `null`), and one entry per backend
  with `available`, `enabled`, `unavailable_reason`, its flags (among them
  `supports_interrupt`: whether it accepts `solver.wall_clock_limit_seconds`
  and stops promptly on cancellation), the
  `seed_min` / `seed_max` range it accepts for `solver.seed` (`null` when it
  declares none) and its resource limits.
- **When to call:** when the agent needs the list of backends with their
  limits, or the full problem schema. Not before every problem — a small
  binary problem on a local backend can follow the example at the end of
  `annealbridge://guide`. Pass `include_schema: true` when the document needs
  more than that example shows. It performs no solving
  and no network requests.

`schema_version` is the newest accepted version (`"1.3"`) and
`schema_versions` lists them all, newest last (`["1.0", "1.1", "1.2", "1.3"]`),
each a superset of the one before; `supported_variable_types` lists `binary`
and `integer`. All three are derived from the pydantic model rather than
hard-coded, as is the embedded JSON schema. Integer variables are only allowed
when the problem carries `"version": "1.1"` or later at its top level,
`cardinality_constraints` only with `"version": "1.2"` or later, and the
template fields only with `"version": "1.3"`. Every backend's `limits` ends
with `max_template_bindings`, the ceiling on expanding a document's templates.

Each `backends[].name` is the **registry key** — the value to put in
`solver.backend`, and the one `ANNEALBRIDGE_ENABLED_BACKENDS` is matched
against. `solver.backend` is a closed schema that accepts only the eight
built-in names, so a backend has to be registered under its own
`capabilities.name` for a request to be able to name it at all. `enabled`
already accounts for server policy, so a backend reported as not enabled will
not become usable by asking for it.

A backend whose own availability check fails — it raises, or reports a
category the server does not know — does not fail the call: that backend is
listed with `available: false` and the redacted failure as its
`unavailable_reason`, and every other backend is listed as usual.

### `validate_optimization_problem`

Checks a problem without solving it.

- **Input:** `problem`, the same document `solve_optimization` takes. Its
  published schema is a plain object that points at the problem schema
  rather than repeating it (see [Context cost](#context-cost)); the server
  checks the whole document either way.
- **Returns:** `ProblemValidationResult` — `valid`, all errors (each with a
  `recommended_action`: the semantic errors, or the
  [schema errors](errors.md#schema-errors) of a document that does not fit the
  schema), advisory warnings, the estimated compiled
  variable count, the objective scale, and the model type the chosen backend
  would compile to.
- **When to call:** before `solve_optimization` when the target is a remote
  backend or the problem is large (many variables, wide integer ranges) —
  problems get fixed before quota is spent. On a local backend the agent may
  solve directly: an `invalid_problem` result carries the same errors and
  recommended actions. Nothing is compiled or solved and no network requests
  are made.

Validation collects **all** errors in one pass, so one round trip is enough to
fix a problem. That pass includes the two checks that depend on the named
backend: a `solver.seed` outside the `seed_min` / `seed_max` range that
backend declares is an `INVALID_SOLVER_PREFERENCE` error, and a
`solver.wall_clock_limit_seconds` on a backend that does not declare
`supports_interrupt` is a `WALL_CLOCK_LIMIT_UNSUPPORTED` error. The size estimate
follows the model type: on a bqm backend it counts the slack bits of every
inequality plus the binary-encoding bits of
every integer variable, so wider bounds cost more compiled variables — a hard
cardinality at-most-one has no slack bits, being a pairwise penalty; on a cqm
backend integers are native and no encoding bits are counted. Errors and
warnings about a cardinality constraint name their path under
`cardinality_constraints`, and in a version `1.2` document a hard linear
at-most-one gets the advisory `CARDINALITY_FORM_AVAILABLE` warning on a bqm
backend (see [Problem format](problem-format.md#linear-at-most-one-constraints)).

A version `1.3` document with templates is expanded first and the expanded
problem validated: errors in a template point into it
(`constraint_templates[1].terms[0].variable`, `…where[0]`), errors and
warnings on a generated entry name the template that generated it with a
` (generated by …)` suffix, and the expansion's own warnings come first. The
estimate is the expanded problem's. A document over the template ceiling gets
`TEMPLATE_EXPANSION_LIMIT`, and while the server is already expanding as many
template documents as it allows, `CONCURRENCY_LIMIT` (retryable); both with
`valid: false`. There is no tool that returns the expanded document itself;
the mapped errors and the generated names in a result are meant to be enough,
and `annealbridge expand` prints it on the command line (see
[CLI](cli.md#expand)).

### `recommend_backend`

Ranks this server's backends for a given problem.

- **Input:** `problem`, published like `validate_optimization_problem`'s: a
  plain object pointing at the problem schema, the whole document still
  checked by the server.
- **Returns:** `BackendRecommendationResult` — one entry per backend with its
  rank, whether it is `usable` right now, the model type it would compile to,
  deterministic reason codes, blocking errors, the warnings
  `validate_optimization_problem` would give for that backend, and the
  estimated compiled variable count.
- **When to call:** when choosing between backends. Deterministic, with no
  network I/O, no solving, no concurrency slot and no quota consumed (a
  document with templates takes a template-expansion slot while it is
  expanded, and gets the expansion's warnings in every entry's `warnings`).

**Advisory only.** It never rewrites `problem.solver.backend`;
`solve_optimization` always uses the backend the caller asked for. The ranking
is based on problem structure, backend capabilities and server policy — there
is no cost estimation.

A problem with integer variables adds reason codes: `R_INTEGER_NATIVE` when
the backend compiles to cqm and takes integers as they are,
`R_INTEGER_ENCODED` when it compiles to bqm and must binary-encode them, and
`R_INTEGER_BLOWUP` when that encoding also raises an
`INTEGER_QUADRATIC_BLOWUP` warning — a backend carrying that code is ranked
after the ones without it.

Three further reason codes order the **local heuristics among themselves**,
from a structural preference each backend declares and that was measured, not
guessed. All are matched only on the **bqm path**: a backend that compiles to
cqm never carries any, whatever it declares.

`R_DENSE_STRENGTH` says the backend declares that on a large dense model with
no effective hard constraint it reaches the same energy as its peers in a
fraction of the time, and that this problem is one: at least 500 estimated
compiled variables (slack and integer encoding bits included), a density of at
least `0.5`, and no effective hard constraint anywhere in the document.
Density is the number of distinct variable pairs the model will couple divided
by `m(m−1)/2` for the `m` declared variables, counting a pair once however
many objective terms or constraints — hard or soft — contribute it.

`R_EXACT_COUNT_STRENGTH` says the backend declares better answers on problems
such as rosters and assignments, and that this problem is one: at most 2,000
estimated compiled variables, all variables binary, equal coefficients within
each effective hard constraint, and every variable in at least one hard `==`
constraint with a positive `rhs`. The better answer takes longer: up to half a
minute when it was measured one solve at a time, and over two minutes on a
machine that was already fully busy. Such a solve practically cannot be stopped
part-way, so a host that gives up on a tool call sooner needs a longer limit
(see [Other MCP hosts](#other-mcp-hosts)).

`R_PENALTY_WEAKNESS` says the backend declares a lower hit rate on models
whose hard constraints compile to penalties, and that this problem is one: the
bqm path with at least one *effective* hard constraint, each of which becomes
a penalty term that dwarfs the objective. A hard constraint is effective when
it has a non-zero coefficient and is not redundant over the declared bounds —
an `x <= 1` on a binary variable compiles to no penalty and so does not count.

The codes sort *within* a tier — a `structure_fit` key applied after the
existing exhaustive / local / remote tiers and before registry order — so they
reorder peers and never make an unusable backend usable, never move a local
backend ahead of a fitting `exact`, and never touch the remote backends. In
practice, within the local heuristic tier (a fitting `exact` still ranks
first): a large dense problem with no effective hard constraint ranks `tabu`,
`simulated_bifurcation`, `simulated_annealing`; an exact-count problem (the
shipped rosters) ranks `tabu`, `simulated_annealing`, `simulated_bifurcation`;
any other problem with an effective hard constraint (the shipped knapsack)
ranks `simulated_annealing`, `tabu`, `simulated_bifurcation`; a small unconstrained one matches no
shape and keeps registry order, `simulated_annealing`, `tabu`,
`simulated_bifurcation`.

The rule is conservative, and an agent should know where. A large dense
problem that carries one effective hard constraint is ranked
`simulated_annealing`, `tabu`, `simulated_bifurcation` even at a size where
simulated bifurcation might finish far sooner, because the speed advantage was
measured only on unconstrained instances. Faced with that combination, say in
the answer that the ranking is playing safe and name the alternative, instead
of presenting the top entry as the only option. Likewise a roster written with
"at least N", or one above 2,000 compiled variables, keeps
`simulated_annealing` first although `tabu` may find a better one. See
[Backends](backends.md#how-recommend-orders-the-local-heuristics) for the
measurements the thresholds come from.

### `solve_optimization`

Validates, compiles, solves, re-validates and ranks.

- **Input:** `problem`, and optionally `detail`. This is the one tool whose
  published input schema is the full problem schema, with each field's
  description cut to its first sentence (see [Context cost](#context-cost)).
- **Returns:** `SolveResult` plus the field `detail` — ranked feasible
  solutions with their objective values, chosen variables and soft constraint
  results, or a structured error with a `recommended_action`. What the default
  leaves out is described in
  [Compact and full results](#compact-and-full-results) below. Domain
  failures are results, not exceptions:
  `status` is one of `success`, `infeasible`, `invalid_problem`,
  `resource_limit_exceeded`, `backend_unavailable`, `configuration_error` or
  `solver_error`.
- **When to call:** only after translating the user's request into explicit
  binary or bounded-integer variables, an objective, and hard or soft linear
  constraints. Natural-language requirements do not belong in the tool input.
- **Progress:** when the host asked for progress (it sent a progress token
  with the call), the server sends one progress notification as each stage
  of each attempt starts — compile, solve, validate — with the message
  `attempt 2 of 3: solving on simulated_annealing` and the stage count as
  progress out of the total the attempt budget allows. Nothing finer, never
  per read, and no configuration value in the message. Without a progress
  token nothing is sent. A notification that cannot be delivered (the host
  went away mid-solve) is logged once on the server, at `INFO` (shown with
  `--log-level info`), and the rest are skipped; the solve itself finishes
  and returns its result regardless. The server uses progress notifications
  only, not MCP logging, which the 2026-07-28 protocol deprecates and
  delivers only on a per-request opt-in.
  Once the server has seen the cancellation no further progress notification
  is sent.
- **Cancellation:** a cancelled request stops the solve; see
  [Cancellation](#cancellation) below.

Things worth knowing before calling it:

- An integer variable needs `"type": "integer"` with both `lower_bound` and
  `upper_bound`, and the problem must carry `"version": "1.1"` or later.
  Integer values come back as `int`s inside their declared bounds.
- A rule that exactly, at most or at least *k* of a set of binary variables
  are chosen goes in `cardinality_constraints` (`variables`, `operator`,
  `rhs`), which needs `"version": "1.2"` or later; a hard at-most-one there
  compiles on a bqm backend without a slack variable. Each comes back in
  `constraint_evaluations` under its own `id`, after the linear constraints,
  with `actual_value` the number of its variables chosen — a hard one only
  with `detail: "full"`.
- A problem whose variables and rules repeat over sets can be written with
  [templates](problem-format.md#templates-version-13) (`"version": "1.3"`):
  `index_sets`, `parameters`, `variable_families` and the template lists,
  which the server expands before anything else. The result then speaks in
  generated names — variables `x[a,0]`, constraint ids `city_once[a]` — and a
  generated variable nothing references is left out of it, with an
  `UNUSED_TEMPLATE_VARIABLES` warning. Expansion counts against the solve's
  wall-clock limit; a document over the template ceiling is refused with
  `resource_limit_exceeded` / `TEMPLATE_EXPANSION_LIMIT`, never truncated.
- Inequality constraints (`<=`, `>=`) require integer coefficients and
  right-hand sides. Soft constraint weights are in objective units and are not
  normalized.
- Leave `solver.penalty_multiplier` at its default unless a previous result
  was infeasible on a remote backend; hard-constraint penalties are managed by
  the server.
- Every candidate is re-validated against the *original* problem, never judged
  by the solver's energy or by a sampler's own feasibility flag.
- On an `infeasible` result, read `infeasibility_proven` first. Only `true`
  — an exhaustive backend enumerated every assignment and none was feasible —
  means the problem has no solution. `false` means a heuristic or remote
  backend found no feasible solution this time, which is not a proof, and the
  answer must not say that no solution exists; the server instructions tell
  the agent to say so plainly and offer a next step (see
  [SolveStatus](output-format.md#solvestatus)). Then read `infeasibility` to
  learn which candidate came closest to feasibility and how often each hard
  constraint was violated, instead of reporting only that nothing was found.
- `solver.wall_clock_limit_seconds` caps how long the server spends on the
  solve; `null` (the default) sets no limit. It is a ceiling, not a budget:
  when it runs out the result holds what was completed, re-validated and
  ranked as usual, with `wall_clock_limit_reached: true` and a
  `WALL_CLOCK_LIMIT_REACHED` warning, and it may differ between runs even
  with a seed. Only the local heuristics accept it (`supports_interrupt` in
  the capabilities); elsewhere it is refused with
  `WALL_CLOCK_LIMIT_UNSUPPORTED`. It is not the remote option blocks'
  `time_limit_seconds`, which is a run time the vendor spends in full. See
  [Wall-clock limit](problem-format.md#wall-clock-limit).
- `solver.postprocess` is `"auto"` by default: on a backend that is not
  exhaustive — any heuristic or remote backend — it repairs and locally
  improves the best samples of each attempt whenever the problem has a hard
  constraint, in the original variables, on this machine, before ranking;
  each solution's `source` says whether the solver or post-processing
  produced it, and `attempts[].postprocess` what it did. It costs local CPU
  time, not quota. The server instructions tell the agent to leave the field
  alone: a problem too large for it is solved without it, with a
  `POSTPROCESS_SKIPPED` warning, while `"repair_local_search"` asked for by
  name is refused there with `POSTPROCESS_LIMIT` and ignored on an exhaustive
  backend with `PARAMETER_IGNORED`. `"none"` switches it off. See
  [Post-processing](problem-format.md#post-processing).
- Whatever the `status`, `warnings` holds the same advisory warnings
  `validate_optimization_problem` gives for that backend (`SEED_IGNORED`,
  `PARAMETER_IGNORED`, `LARGE_INTEGER_RANGE`, `SOFT_WEIGHT_SMALL`, ...),
  followed by any warning raised during the run (`REMOTE_RETRIES_DISABLED`,
  `POSTPROCESS_LIMIT_REACHED`, `POSTPROCESS_RECOMMENDED`,
  `POSTPROCESS_SKIPPED`, `WALL_CLOCK_LIMIT_REACHED`).
  `POSTPROCESS_RECOMMENDED` is the one to act on when post-processing was
  switched off: the run found nothing feasible, showed no sign of
  convergence, or ranked first an answer one change would improve (see
  [Warning codes](errors.md#warning-codes)).
  Skipping `validate` therefore never hides them; only an `invalid_problem`
  result carries none. Read them before trusting an answer that looks weaker
  than expected — a wide integer range on a heuristic backend, for example,
  can return a slightly sub-optimal value with `status: success`.

#### Compact and full results

A core `SolveResult` lists every constraint and every variable of every
returned solution. For a roster of twelve people over fourteen days that is
387 constraints and 336 variables per solution, nearly all of them saying that
a hard constraint holds or that a variable is 0, and a host that finds a
result too long does not show it to the model: Claude Code saves a text result
over 50,000 characters to a file and passes on only the beginning.
`solve_optimization` therefore returns a compact view unless asked otherwise:

| `detail` | `constraint_evaluations` | `variables` | `infeasibility.hard_violation_rates` |
| --- | --- | --- | --- |
| `"compact"` (default) | the soft constraints, and any hard constraint that is not satisfied | only those whose value is not 0; one that is not listed is 0 | only the hard constraints at least one candidate broke; one that is not listed was broken by none |
| `"full"` | every constraint | every variable | every hard constraint |

The first two apply to every returned solution and to
`infeasibility.closest_candidate`. A returned solution satisfies every hard
constraint (`hard_constraints_satisfied` is always `true`), so for it the list
is the soft constraints only; the closest candidate keeps the hard constraints
it breaks. Order is unchanged, and so is every other field: `attempts`,
`warnings`, `errors`, `metadata` and the scores are the same in both. Nothing
about the solve changes either — every candidate is re-validated against every
constraint and ranked the same way, and `detail` only chooses what is
reported.

The result carries one field the Python API and the CLI do not have,
`detail`, naming the view it holds, whatever the `status`. With `"full"` the
rest is the core's `SolveResult`, field by field.

Characters of the text form of a result; they vary by a few with the timings in
it. The structured content is the same data. How the text is written depends
on the installed MCP SDK: `mcp` up to 2.2 indents it, 2.4 does not.

| Problem | Solutions | `"compact"`, 2.1.1 | `"compact"`, 2.4.0 | `"full"`, 2.1.1 | `"full"`, 2.4.0 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `shift_scheduling_week` | 5 | 12,226 | 8,031 | 177,906 | 111,852 |
| 12 people, 14 days | 1 | 6,970 | 4,682 | 128,447 | 80,522 |
| 12 people, 14 days | 5 | 28,073 | 18,008 | 635,464 | 397,210 |
| 12 people, 14 days, `infeasible` | 0 | 26,253 | 16,971 | 191,200 | 122,324 |

The size still grows with the number of solutions, and the server never drops
one to make a result shorter: for a large problem set `solver.top_k` low.
An `infeasible` result grows with the number of hard constraints the candidates
broke, so one where several hundred were broken can still be longer than a
host shows; so can a result with many soft constraints, which are always
listed.

#### Cancellation

When the client cancels a `solve_optimization` request — a
`notifications/cancelled` message, or an in-process client abandoning the
call — the server stops the solve instead of computing a result nobody will
read:

- The solve stops at its next checkpoint (see
  [Backends](backends.md#wall-clock-limits-and-cancellation)). On a local
  heuristic that is soon: measured on a simulated-annealing problem that takes
  about 5 s, cancelled after 0.5 s, the solve stopped within about 0.1 s
  rather than running its remaining ~4.9 s with every shard thread busy.
- The handler returns only after the solve's worker threads have finished,
  so nothing keeps computing for the cancelled request, and the concurrency
  slot is free again by then.
- No response is sent for the cancelled request — no partial result — and no
  progress notification is sent once the server has seen the cancellation.
- On a backend that cannot stop part-way (`supports_interrupt: false`:
  `exact` and the four remote backends) the cancellation takes effect at the
  service's own checkpoints only: no further attempt starts and
  post-processing does not run, but the backend call already running
  finishes first. On a remote backend a cancellation **makes no remote call**
  — no cancel, no delete, no retry — so a job already submitted keeps running
  on the vendor side and **still consumes quota**.

`validate_optimization_problem` and `recommend_backend` are fast and are not
cancellable in this way. The CLI is separate: Ctrl+C during `annealbridge
solve` does not stop a running shard early (see [CLI](cli.md#solve)).

## Prompts

| Name | Title | For a request of the shape |
| --- | --- | --- |
| `pick_subset` | Pick a subset within a budget or capacity | which items to take within a budget, weight or capacity (a knapsack) |
| `assign` | Assign people or jobs to seats, shifts or machines | who does what, or what goes where (an assignment) |
| `schedule_shifts` | Schedule people to shifts | who works which shift, with coverage, workload limits and preferences (a roster) |
| `schedule_jobs` | Schedule jobs on machines over time | when each job runs on which machine, one job at a time per machine and the steps of a job in order (a production schedule) |

Each takes one optional string argument, `request`: the user's own words. Given
one, the rendered prompt opens with that text and the instruction to translate
it; without one it is the guide alone, so a host can offer the prompt before
the user has typed anything.

What comes back is a single user message: which decisions become variables,
what the objective and the constraints look like for that shape, which schema
version to declare, which tools to call and in what order, and how to present
the result to someone who does not know optimization — followed by the
smallest complete document of that shape, embedded in full. The guidance
repeats what the [server instructions](#server-instructions) and the modeling
guide already say and adds no rule of its own; like them it names no configuration value and no
limit. A test parses each embedded document, validates it against the schema
and solves it on `exact` to its proven optimum, so the example an agent copies
is one that runs. The `assign`, `schedule_shifts` and `schedule_jobs`
documents are version `1.2` and write every rule as a cardinality constraint
(with `"constraints": []`), since each of their rules only counts chosen
variables; the `pick_subset` document stays version `1.0`, its weight limit
being a weighted sum. The closing part every prompt shares also says when a
document is better written with
[templates](problem-format.md#templates-version-13) (version `1.3`) — a
request too large or too regular to list entry by entry — and points at the
`tsp_template` resource, without changing the embedded examples, which keep
their versions.

Each shape also has fuller documents among the [resources](#resources):
`pick_subset` the `knapsack` and `integer_knapsack` examples, `assign` the
`assignment` example, `schedule_shifts` the `shift_scheduling`,
`shift_scheduling_week` and `exam_timetabling` examples, and `schedule_jobs`
the `factory_scheduling` example; `tsp_template` and `shift_scheduling_week`
show a whole model written with templates.

A host that supports prompts — Claude Desktop, for one — lists them in its
input menu. That makes them the one place a user sees what this server is for
without reading a tool description: picking a prompt walks the agent from
the user's sentence to a problem document of that everyday shape, which it
then solves with the tools above.

## Resources

| URI | Contents |
| --- | --- |
| `annealbridge://examples/knapsack` | 0/1 knapsack: four binary variables, a maximized linear objective, one hard `<=` capacity constraint. Schema version `1.0` |
| `annealbridge://examples/integer_knapsack` | Bounded integer knapsack: four integer variables (0..3), a hard capacity constraint and one soft constraint with a weight. Schema version `1.1` |
| `annealbridge://examples/assignment` | Three workers to three tasks: one binary per pair, a minimized cost objective, six hard `== 1` constraints |
| `annealbridge://examples/tsp` | Travelling salesman over four cities: a quadratic objective over city/position pairs with hard `== 1` constraints |
| `annealbridge://examples/shift_scheduling` | Three people onto four shifts: one binary per person/shift pair, a minimized dislike objective, hard `== 1` coverage per shift, hard `<= 2` shifts per person, a hard rest rule and one soft preference with a weight. Schema version `1.0` |
| `annealbridge://examples/exam_timetabling` | Four exams into three slots, every rule a cardinality constraint: one binary per exam/slot pair, a minimized inconvenience objective, hard `== 1` per exam, hard `<= 1` per slot for exams that share students (no slack variable on a bqm backend) and one soft `<= 1` preference with a weight. Schema version `1.2` |
| `annealbridge://examples/factory_scheduling` | Three jobs, each cut and then painted, on two machines within five hours: one binary per operation and start hour, a minimized weighted completion time, and the order of the operations written as hard `<= 1` constraints instead of an inequality over start times. Schema version `1.2` |
| `annealbridge://examples/tsp_template` | The four-city travelling salesman problem of `tsp`, written with templates: two index sets (one cyclic), a distance table, one variable family, a quadratic term template and two cardinality constraint templates, which the server expands into the same 16 variables, 48 terms and 8 constraints. Schema version `1.3` |
| `annealbridge://examples/shift_scheduling_week` | Six people, seven days, a day and a night shift, written with templates: one variable family, a minimized dislike objective and every rule a cardinality constraint template — hard cover per shift, one shift a day, no day shift right after a night shift, at most four shifts each and one person away on weekdays, plus soft wishes for a day off with a weight. The server expands it into 84 variables, too many for `exact`, so it names `tabu`. Schema version `1.3` |
| `annealbridge://schema` | The full `OptimizationProblem` JSON schema, a description on every field |
| `annealbridge://guide` | The modeling guide: when to call each tool, how to choose a backend, how to read an `infeasible` result, the rules a first document most often breaks, templates, and a complete minimal problem |

The guide is served as `text/plain`, the other ten as `application/json`.

The guide is the long form of the
[server instructions](#server-instructions), which hosts cut after a few
thousand characters: the instructions tell an agent to read it before it
writes a first document.

The nine examples are the repository's [`examples/*.json`](../examples),
shipped inside the package as data files (`annealbridge/interfaces/examples/`)
because the repository directory never reaches an installed wheel. They are
the same files the CLI's [`annealbridge example`](cli.md#example) prints, so
a core install without the `[mcp]` extra reads the same documents. A test
holds the packaged and repository copies byte-for-byte equal, so the document
an agent reads over MCP cannot drift from the file the README links to. Each
is a complete, runnable document: read one instead of guessing at a shape the
guide's minimal example does not cover.

The schema resource is the same text `annealbridge export-schema` prints and
the same object `get_optimization_capabilities` returns as
`problem_json_schema` when called with `include_schema: true` — three ways to
the one schema, so a host that can read resources need not spend a tool call
on it. The schema `solve_optimization` publishes in `tools/list` is a
compact form of it, with each description cut to its first sentence; these
three return every description in full (see [Context cost](#context-cost)).

## Claude Desktop (stdio)

Add the server to `claude_desktop_config.json`:

| OS | Configuration file |
| --- | --- |
| macOS | `~/Library/Application Support/Claude/claude_desktop_config.json` |
| Windows | `%APPDATA%\Claude\claude_desktop_config.json` |

**Settings → Developer → Edit Config** in the app opens the file, creating it
if it does not exist yet. For the Microsoft Store (MSIX) build on Windows and
for the Linux build, the official documentation does not state a location;
consult the host's documentation, and use the Edit Config button to open the
file the app actually reads. Source:
<https://modelcontextprotocol.io/docs/develop/connect-local-servers>.

With uv installed this is the whole configuration: `uvx` fetches the package
the first time the host starts the server and reuses its cache afterwards —
run the `--version` warm-up from [Installation](#installation) once first, so
that fetch does not happen inside the host's start-up timeout. Configuration goes through `env`:

```json
{
  "mcpServers": {
    "annealbridge": {
      "command": "uvx",
      "args": ["--from", "annealbridge[mcp]", "annealbridge-mcp"],
      "env": {
        "ANNEALBRIDGE_ALLOW_REMOTE": "false"
      }
    }
  }
}
```

If you installed the package with pip instead, `"command"` is the
`annealbridge-mcp` executable. A virtual environment is not on the host's
`PATH`, so use the absolute path:

```json
{
  "mcpServers": {
    "annealbridge": {
      "command": "/path/to/venv/bin/annealbridge-mcp"
    }
  }
}
```

On Windows the path is `C:\\path\\to\\venv\\Scripts\\annealbridge-mcp.exe`
(escape the backslashes in JSON). Every value in an `env` block is a string,
including booleans and numbers. After editing the file, quit Claude Desktop
completely and start it again.

## Other MCP hosts

Any MCP host that speaks stdio — Codex, other desktop clients, or your own
client built on an MCP SDK — is configured the same way: run
`annealbridge-mcp` as the server command, with no arguments for stdio, and put
the `ANNEALBRIDGE_*` settings in whatever environment block the host provides.
Only the surrounding configuration file format differs.

Claude Code registers the server from the command line:

```bash
claude mcp add annealbridge -- uvx --from "annealbridge[mcp]" annealbridge-mcp
```

`--scope local|project|user` (default `local`) decides where the entry is
stored: the `local` and `user` scopes in `~/.claude.json`
(`%USERPROFILE%\.claude.json` on Windows), the `project` scope in `.mcp.json`
at the project root. Source: <https://code.claude.com/docs/en/mcp>.

Codex reads its servers from `[mcp_servers.<name>]` tables — `command`,
`args` and `env` — in `~/.codex/config.toml`, or in the `.codex/config.toml`
of a trusted project; `codex mcp add <name> -- <command>` adds one from the
command line. The official documentation does not state the location on
Windows; consult the host's documentation. The same command as the Claude
Desktop configuration above:

```toml
[mcp_servers.annealbridge]
command = "uvx"
args = ["--from", "annealbridge[mcp]", "annealbridge-mcp"]
env = { ANNEALBRIDGE_ALLOW_REMOTE = "false" }
required = true
startup_timeout_sec = 60
tool_timeout_sec = 300
```

`required` and `startup_timeout_sec` make Codex wait until the server is ready.
Without them it gives a server one second before it builds the first list of tools, and this
server took more than four in a test with Codex, so a request sent right away
can be answered without it. `startup_timeout_sec` is the most Codex waits (30
seconds by default in the source of `rust-v0.180.0`; the documentation still
says 10, which is what versions up to 0.110 used); the first `uvx` start can
take longer still, so do the `--version`
warm-up from [Installation](#installation) first. The price of
`required = true` is that Codex refuses to start when this server is not ready
in time. To wait without that, leave the line out and set
`mcp_optional_startup_grace_ms = 0` at the top level of the file, above every
table: Codex then waits for each server's own `startup_timeout_sec`.

`tool_timeout_sec` is how long Codex waits for one tool call. `tabu`, which
`recommend_backend` puts first for rosters and similar problems, can take more
than a minute on a busy machine (see
[Backends](backends.md#where-the-exact-count-rule-comes-from)), and a call that
runs out of time returns no answer at all. The default is 300 seconds in the
source of `rust-v0.180.0`, but older versions wait 60 or 120, and the
documentation still says 60; the line makes it 300 in all of them.

Sources: <https://learn.chatgpt.com/docs/extend/mcp.md?surface=cli> and, for
the two defaults,
[`rmcp_client.rs`, `rust-v0.180.0`](https://github.com/openai/codex/blob/rust-v0.180.0/codex-rs/codex-mcp/src/rmcp_client.rs).

## Streamable HTTP

For hosts that connect over HTTP instead of stdio:

```bash
annealbridge-mcp --transport streamable-http --host 127.0.0.1 --port 8000
```

| Argument | Default | Notes |
| --- | --- | --- |
| `--transport` | `stdio` | `stdio` or `streamable-http` |
| `--host` | `ANNEALBRIDGE_HTTP_HOST`, i.e. `127.0.0.1` | Non-empty, no whitespace. Ignored for stdio |
| `--port` | `ANNEALBRIDGE_HTTP_PORT`, i.e. `8000` | `1`–`65535` (`0` is refused). Ignored for stdio |
| `--log-level` | `warning` | `debug`, `info`, `warning` or `error`: the level of the log written to stderr, for either transport. `info` traces each call (see [Installation](#installation)) |
| `--version` | — | Print `annealbridge <version>` and exit `0` without starting a transport. Read before any setting, so it works even when an `ANNEALBRIDGE_*` value is invalid, and works without the `[mcp]` extra too, adding a note on stderr (see [Installation](#installation)) |

> **Security.** The server has **no authentication or authorization of any
> kind.** It binds `127.0.0.1` by default, and binding beyond localhost must
> be requested explicitly: an empty host is rejected as a configuration error,
> never read as a request to bind every interface. Do not expose it directly
> to a public network or bind it to `0.0.0.0`. If remote access is genuinely
> needed, put it behind an authenticating reverse proxy or on a private
> network. Read [Security](security.md) before changing the bind address.

## MCP Inspector

For interactive development, install a toolchain that ships the MCP CLI —
either the project's `[dev]` extra or `mcp[cli]` — and run the Inspector
against the package module:

```bash
pip install -e ".[dev]"          # or: pip install "mcp[cli]>=2,<3"
mcp dev src/annealbridge/interfaces/mcp/__init__.py
```

Point it at `__init__.py`, not `server.py`. `mcp dev` loads its target by file
path, which builds a *second* module object with its own server instance that
the tools were never registered on — the Inspector would then list no tools
at all, and a `:mcp` suffix does not change that. The package module imports
the canonical server together with its tools, prompts and resources, so
loading it by path reaches the one instance all of them live on.

Alternatively, drive the installed entry point directly with the Node-based
Inspector:

```bash
npx @modelcontextprotocol/inspector annealbridge-mcp
```

Either way the Inspector lists the four tools, the four prompts and the eleven
resources, shows the tools' generated input/output schemas, and lets you
submit a problem JSON by hand, render a prompt and read a resource — the
fastest way to see what an agent will see.

## Typical agent workflow

Each of the four tools has its moment rather than a fixed place in a queue.
The full sequence below is what a careful run looks like; the fast path after
it is what a simple problem takes.

1. **`get_optimization_capabilities`** — when the agent needs the list of
   backends with their limits, or the full schema (`include_schema: true`).
   It tells it which variable types and operators it may use, which schema
   version to declare, which
   backends are `available` *and* `enabled` on this server, and what limits
   they enforce. It is worth the round trip when the document goes beyond the
   shape the example in `annealbridge://guide` shows, or when a backend's
   availability or limits matter before formulating — a large problem aimed at
   a backend that is switched off wastes the whole formulation.
2. **`validate_optimization_problem`** — before spending anything on a remote
   backend, and whenever the problem is large. It returns *all* semantic
   errors at once, each with a recommended action, plus the estimated compiled
   size. This is where a malformed constraint or an integer bound that
   explodes into hundreds of encoding bits gets caught, at zero cost.
3. **`recommend_backend`** — whenever the user did not name a backend. It
   ranks every backend for this specific problem with deterministic reason
   codes and the blocking errors that make one unusable, so the agent picks on
   evidence rather than on a name. It is advisory: the agent still writes the
   backend it wants into `solver.backend`, and a backend the user *did* name
   is used as given. When the first usable entry is a local backend, the
   server instructions tell the agent to run it without asking and to say in
   the answer, in plain words, which method ran; it asks first only before a
   remote backend, or when the user wanted to compare backends or be consulted.
4. **`solve_optimization`** — last, whether or not the steps above were taken.
   Its result carries the ranked solutions and, on failure, a structured error
   with a recommended action. Its `warnings` are the same ones step 2 gives for
   that backend, so an agent that skipped step 2 still sees them.

The fast path is shorter. For a small binary problem on a local backend, the
agent writes the document and calls `solve_optimization` directly — with
`recommend_backend` first when the user named no backend, running its first
usable local entry without asking, as the server instructions say. An invalid
document does not cost a solve: it comes back as
`invalid_problem` with the same errors and `recommended_action`
`validate_optimization_problem` would have given, and the corrected document
is sent again. On a host that asks the user to approve every tool call, that
turns a simple problem from four prompts into one or two.

Steps 1–3 perform no solving, no network requests and consume no vendor quota,
so an agent can iterate freely, and a local solve is free as well — only a
step 4 on a remote backend spends anything. If step 4 returns `infeasible` on
a remote backend, the usual next move is to re-read the per-attempt data in
the result rather than to blindly raise `penalty_multiplier` — the server
manages penalties itself.
