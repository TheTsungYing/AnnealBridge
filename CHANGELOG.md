# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Upgrade notes

The problem schema, the error codes, the Python API, the CLI and the settings
are unchanged. So are the MCP tools other than `solve_optimization`, except for
the order `recommend_backend` gives.

- **`recommend` puts `tabu` first for rosters and similar problems.** On a
  problem of up to 2,000 compiled variables where every variable is under a
  hard "exactly N" rule (rosters, assignments, tours, timetables), the first
  local heuristic is now `tabu` instead of `simulated_annealing`, with the new
  reason code `R_EXACT_COUNT_STRENGTH`. An `exact` that fits still comes first.
  An agent that runs the first usable entry gets better answers and waits
  longer: up to 28 seconds when solves ran one at a time, and up to 135 seconds
  on a fully busy machine. Such a solve practically cannot be stopped part-way,
  neither by `solver.wall_clock_limit_seconds` nor by cancelling, so a host with
  a short tool timeout needs a longer one; `docs/mcp.md` shows the setting for
  Codex. A document that names its backend runs on that backend as before.
- **`solve_optimization` over MCP returns less by default.** In every returned
  solution and in `infeasibility.closest_candidate`, `constraint_evaluations`
  no longer lists the hard constraints that are satisfied and `variables` no
  longer lists the variables whose value is 0. In an `infeasible` result,
  `hard_violation_rates` no longer lists the hard constraints no candidate
  broke. A client that reads any of them has to treat a missing variable as 0
  and a missing rate as 0, or pass the new argument `detail: "full"`, which
  returns all three lists as before.
- **The result of `solve_optimization` has one more field**, `detail`, naming
  the view it holds (`"compact"` or `"full"`). A client that compares the
  result or its schema field by field has to allow for it.
- **The MCP server instructions are a different, much shorter text.** They go
  from 11,833 to 3,744 characters, and the longer guidance is now the resource
  `annealbridge://guide`. A client or test that looks for a phrase in the
  instructions, such as "When to call each tool", finds it in the guide.
- **One more MCP resource.** Resources go from ten to eleven, and the new one
  is `text/plain`, not JSON. A client or test that compares the list, or parses
  every resource as JSON, has to be updated.

### Added

- `SolverCapabilities.strong_on_exact_counts`, `False` unless a backend
  declares it, and the recommendation reason code `R_EXACT_COUNT_STRENGTH`.
  Only `tabu` declares it.
- Optional argument `detail` of the MCP tool `solve_optimization`:
  `"compact"`, the default, or `"full"` for every constraint, every variable
  and every violation rate. Any other value is refused.
- MCP resource `annealbridge://guide`, the modeling guide: when to call each
  tool, how to choose a backend, how to read an `infeasible` result, the rules
  a first document most often breaks, templates, and a complete minimal
  problem. It holds what no longer fits into the instructions.
- `docs/mcp.md` lists the length limits of the hosts that are known, with
  their sources, and tests hold the instructions and the tool descriptions
  within them. Its Codex configuration now waits for the server to be ready
  and allows a tool call 300 seconds.

### Changed

- **`recommend` ranks `tabu` ahead of `simulated_annealing` where it was
  measured to be better.** The annealer used to lead every problem with a hard
  constraint only because it is registered first. Over 3,123 solves, on rosters
  of 102, 960, 1,440 and 1,920 compiled variables its answers were on average
  7.3%, 12.5%, 46.4% and 84.3% away from the best known one, those of `tabu`
  0.5%, 3.1%, 3.9% and 5.0%. The new order applies only on the bqm path, up to
  2,000 compiled variables, when all variables are binary, each effective hard
  constraint has equal coefficients, and every variable is in a hard `==`
  constraint with a positive `rhs`. Everything else keeps its order: packing,
  independent-set and covering problems, where the annealer is the better one,
  and also rosters written with "at least N" or above the limit. See
  `docs/backends.md` for the measurements and for what the rule gives up.
- **MCP solve results are short enough to reach the model.** A roster for
  twelve people and fourteen days came back as 80,000 to 128,000 characters of
  text per solution, depending on the MCP SDK version, nearly all of it
  satisfied hard constraints and variables that are 0; Claude Code saves a
  result that long to a file, and an agent that could not read it rewrote two
  hard rules as score terms to get a shorter one. The default view leaves
  those entries out, which brings that solution to 7,000 characters or less.
  It also leaves the violation rates that are 0 out of an `infeasible` result,
  which for the same roster goes from over 120,000 characters to between
  17,000 and 27,000. Every candidate is still validated against every constraint.
- The rules for answering a user tell the agent never to change a returned
  solution by hand: to meet one more wish it raises the wish's weight or
  `num_reads` and solves again, and it never turns a wish into a hard rule or
  drops a variable. They also tell it to name the
  assumptions it made, and to read only the soft rules from
  `constraint_evaluations`, since every hard rule holds in a returned solution.
- **The MCP server instructions fit into what hosts pass on.** Claude Code
  keeps the first 4,096 characters of a server's instructions, and in 0.7.0 the
  rules for answering a user came after that, so an agent there never saw them
  and named backends and result fields in its answers. The instructions now
  open with one line saying when to call the server, which is all Codex shows
  before a tool is loaded, followed by the answer rules, how to use the tools,
  what an `infeasible` result allows the agent to say and the few modeling
  rules no error message would teach.
- The `solve_optimization` description ends in the same answer and `infeasible`
  rules, for hosts that show an agent the tool but not the full instructions.
  To make room, the rules that an error message explains anyway moved to the
  guide.
- The requests to paste in `docs/scenarios/` begin by naming AnnealBridge: for
  a small problem an assistant may otherwise work the answer out by itself.

## [0.7.0] - 2026-12-23

### Upgrade notes

Read these before upgrading an existing installation or client; each is
described in full under Added, Changed or Fixed below. No field was added to
or removed from the problem schema or the results: the one schema change is
the value `"auto"` for `solver.postprocess`, now its default. The MCP tools
and their arguments, the CLI options, the `ANNEALBRIDGE_*` settings and the
dependency floors are unchanged.

- **The same document can now give a different, usually better answer.**
  `solver.postprocess` defaults to `"auto"` instead of `"none"`: on a backend
  that is not exhaustive (every local heuristic and every remote backend), a
  problem with a hard constraint has its best samples repaired and locally
  improved before ranking. With the same seed, solutions, `source`, `energy`
  (`null` for a produced assignment), `sample_count`, `attempts` and the
  elapsed time may all differ from 0.6.0, and a successful repair ends the
  retries, so fewer attempts may run. Set `"postprocess": "none"` to get the
  0.6.0 solutions back exactly; `POSTPROCESS_RECOMMENDED` can then appear in
  one more case (see Fixed). `exact`, and problems without a hard constraint,
  are unchanged.
- **Solves can take longer.** Post-processing runs on this machine's CPU for
  up to a few seconds per attempt on a large problem, remote backends
  included; it spends no vendor quota. A large problem that ends `infeasible`
  pays it in every retry and can take about twice as long.
  `ANNEALBRIDGE_MAX_POSTPROCESS_EVALUATIONS` bounds it.
- **`postprocess_candidates` counts without `solver.postprocess`.** In a
  document that did not switch post-processing on, 0.6.0 ignored it with a
  `PARAMETER_IGNORED` warning. Under `"auto"` it takes effect wherever
  post-processing runs, and a value above
  `ANNEALBRIDGE_MAX_POSTPROCESS_CANDIDATES` (100 by default) is refused there
  with `POSTPROCESS_LIMIT`. Remove the field or lower it.
- **One more value in the problem schema.** A client that keeps its own copy
  of the schema should export it again. A document that spells out
  `"postprocess": "auto"` is refused by 0.6.0 and earlier.
- **One more code.** The catalog grows from 66 to 67 codes with the advisory
  warning `POSTPROCESS_SKIPPED`.
- **An agent words its answers differently.** The MCP server instructions and
  every prompt now say how to answer a user who does not know optimization:
  the result as a table, whether each rule is kept, the method in one plain
  sentence, and the rules as understood listed after a local solve instead of
  confirmed before it. The server's tools, their arguments and their results
  do not change with it.
- **More MCP prompts, examples and resources.** Prompts go from three to four
  (`schedule_jobs`), bundled examples from seven to nine
  (`factory_scheduling`, `shift_scheduling_week`) and resources from eight to
  ten. A client or test that compares these lists, or the output of
  `annealbridge example`, has to be updated.
- **The MCP server takes slightly more context.** `tools/list` plus the server
  instructions go from 72,486 to 74,747 characters, nearly all of it in the
  instructions (9,692 to 11,833). See Context cost in `docs/mcp.md`.
- **An MCP server started with `uvx` does not upgrade on its own.** `uvx`
  keeps the environment it resolved on its first run: run
  `uv cache clean annealbridge`, restart the host, and check with
  `annealbridge-mcp --version`. See Upgrading in `docs/mcp.md`.

### Added

- `solver.postprocess: "auto"`, the new default. A problem too large for the
  server's ceilings is solved without post-processing and carries the
  `POSTPROCESS_SKIPPED` warning; `"repair_local_search"` asked for by name is
  still refused with `POSTPROCESS_LIMIT`, and so is a
  `postprocess_candidates` raised above its ceiling under either value.
- Example `factory_scheduling`, also served as
  `annealbridge://examples/factory_scheduling`: three jobs with two ordered
  operations on two machines, the order written as at-most-one cardinality
  constraints.
- "Order and timing" in `docs/problem-format.md`, and the same rule in the MCP
  server instructions: write "B only after A" as at-most-one constraints per
  slot, never as an inequality over start times, which heuristics rarely
  satisfy. The instructions also say when to set
  `solver.wall_clock_limit_seconds`.
- MCP prompt `schedule_jobs`, "Schedule jobs on machines over time": one binary
  per task and start slot, one job at a time per machine and the steps of a job
  in order, ending in a complete two-job example that solves to a proven
  optimum. `factory_scheduling` is its fuller counterpart.
- The MCP server instructions and every prompt say how to answer a user who
  does not know optimization: "must" is a hard rule and "ideally" a soft one,
  asked about only when unclear; no question to confirm the rules before a
  local solve; the result as a table in the user's terms, whether each rule is
  kept, and the rules as understood, in the user's language; the backend and
  the proof of optimality in one plain sentence without identifiers. For an
  `infeasible` result they add concrete ways out, naming the most often broken
  rule as a lead rather than the cause, or the one the closest candidate breaks
  when no rule stands out. They also say how to write rules with nothing to
  score (`"linear_terms": []`) and which weights to give wishes then.
- Example `shift_scheduling_week`, also served as
  `annealbridge://examples/shift_scheduling_week`: six people over seven days
  with two shifts a day, written with schema `1.3` templates (84 variables). It
  is the first example too large for `exact`; it names `tabu`, and a lower bound
  proves its optimum.
- Pages for people who do not know optimization, in English and Traditional
  Chinese: making a shift roster and scheduling jobs on machines
  (`docs/scenarios/`), each with a request to paste, a real result, what to do
  when nothing comes out, and the sizes that were measured. Both READMEs link to
  them.

### Fixed

- `POSTPROCESS_RECOMMENDED` was missing when the reads agreed on a poor
  answer: `simulated_bifurcation` could rank the empty selection of a knapsack
  first, with `success` and no warning. With `"postprocess": "none"` it is now
  also raised when changing one variable of rank 1 by one gives a better
  solution that satisfies every hard constraint.

### Changed

- MCP server instructions, prompts and the `solve_optimization` description
  tell the agent to leave `solver.postprocess` at its default instead of when
  to turn it on.

The two changes below are internal: for the same request the compiled model
and the samples the backend returns, before any post-processing, are bit for
bit the ones 0.6.0 produced, and neither change touches a field, code or
setting. Timings were measured on an Intel Core i5-12500 with OpenBLAS, before
and after on the same machine.

- **The BQM compiler no longer adds penalty terms to a Python dict one
  interaction at a time.** Contributions are gathered in arrival order and
  merged with a stable sort, and a hard constraint over 16 or more compiled
  variables builds its pairs as numpy arrays. On a problem with 400 integer
  variables (bounds 0..7) and five hard constraints over all of them (1,255
  compiled variables, 785,675 interactions) one compile drops from 1.9 s to
  0.26 s, a cost every penalty retry pays again. The compiled model is the
  same down to the variable order, the interaction order, every bias and the
  offset. Working memory follows the final interaction count and the widest
  constraint, not the number of constraints. Problems whose constraints are
  all narrow compile as fast as before.
- **`simulated_bifurcation` on the `cpu` device runs its integration loop in
  place**: the same operations in the same order, written into buffers
  allocated once per batch instead of new arrays on every step. The solve is
  1.1 to 2.5 times faster, the most at many reads — on dense ±1 SK instances
  with 1000 steps, dSB at 1000 variables and 100 reads goes from 1.7 s to
  1.2 s (bSB from 1.0 s to 0.9 s), and dSB at 400 variables and 1000 reads
  from 10 s to 4 s. The per-batch state memory at 10 000 variables and 1024
  reads peaks at 166 MiB instead of 244 MiB (dSB) or 205 MiB (bSB). The
  `cuda` device runs the previous loop, unchanged. In `docs/backends.md` the
  per-step costs and the `cpu` column of the GPU table are re-measured; the
  table comparing the three local heuristics still shows the timings
  recorded when the backend was added.

## [0.6.0] - 2026-12-16

### Upgrade notes

Read these before upgrading an existing installation or client; each is
described in full under Added, Changed or Fixed below. No field was added to
or removed from the problem schema or the results, and the dependency floors
are unchanged.

- **One more code.** The catalog grows from 65 to 66 codes with the advisory
  warning `POSTPROCESS_RECOMMENDED`; a result from a heuristic or remote
  backend may now carry it. `status`, solutions and ranking are unchanged.
- **`NON_INTEGER_INEQUALITY` is reported once per constraint**, at
  `constraints[i]`, where it used to be reported once per non-integer value at
  `constraints[i].terms[j]` / `constraints[i].rhs`. A client that counted these
  errors or matched on those paths has to match the constraint path.
- **Passing a `dict` to the Python API raises `TypeError`** instead of
  `AttributeError`.
- **MCP tools refuse arguments they do not declare.** A host or script that
  passed extra arguments to an MCP tool now gets a tool error instead of
  having them ignored.
- **MCP `tools/list` carries less text.** A client that read the full field
  descriptions from a tool's `inputSchema` / `outputSchema` in `tools/list`
  should read `annealbridge://schema` (or `docs/output-format.md` for results)
  instead; `validate_optimization_problem` and `recommend_backend` no longer
  carry `$defs`.
- **MCP server instructions no longer tell the agent to ask before a local
  solve.** An agent that follows them now runs the recommended local backend
  directly and says which one ran. The server's own behaviour is unchanged.
- **`annealbridge-mcp` logs at `WARNING` by default.** To keep the previous
  stderr output, add `--log-level info`.
- **CLI: with `--json`, a document that does not fit the problem schema is
  answered on stdout,** where it used to be reported on stderr with an empty
  stdout. The exit code is still `2`. A script that read stderr for that case
  has to read stdout.
- **An MCP server started with `uvx` does not upgrade on its own.** `uvx`
  keeps the environment it resolved on its first run: run
  `uv cache clean annealbridge`, restart the host, and check with
  `annealbridge-mcp --version`. See Upgrading in `docs/mcp.md`.

### Added

- Top-level imports: `from annealbridge import OptimizationProblem,
  OptimizationService, ExecutionPolicy, SolveResult, Solution, SolveError,
  ProblemValidationResult, BackendRecommendationResult, CancelToken,
  SolveCancelled, __version__`. Loaded on first access; `import annealbridge`
  itself loads no submodule.
- Warning `POSTPROCESS_RECOMMENDED`: raised when `solver.postprocess` is
  `"none"`, the backend is not exhaustive, the problem has a hard constraint
  and the wall-clock limit cut nothing, and the run is either `infeasible`
  with candidates, or `success` with at least 20 samples of which 95% or more
  are different assignments. Advisory only; nothing is switched on.
- `annealbridge solve --nonzero` lists only the variables with a non-zero
  value in the report and closes the listing with a count of the ones left
  out. The default report still lists every variable, and `--json` is
  unaffected.
- `annealbridge-mcp --log-level {debug,info,warning,error}`, for both
  transports.
- MCP server instructions say how to read an `infeasible` result: check
  `infeasibility_proven` first; unless it is `true`, a heuristic or remote
  backend only failed to find a feasible solution this time and the agent
  must not report "no solution".
- MCP server instructions give a rule for `solver.postprocess`: set
  `"repair_local_search"` when the backend is not exhaustive and the problem
  has a hard constraint; leave it off on an exhaustive backend. The schema
  default (`"none"`) is unchanged.

### Changed

- `NON_INTEGER_INEQUALITY` names the non-integer values and, when a common
  multiplier of at most 1,000,000 exists, gives the multiplier and the scaled
  coefficients and rhs (`0.6 x + 0.5 y <= 1` → multiply by 10 → `6, 5`, rhs
  `10`); for a soft constraint it adds that the weight must be divided by the
  multiplier squared, and for a hard constraint with integer coefficients that
  the rhs can simply be rounded. The problem is never rewritten.
- An `operator` of `<`, `>`, `!=` or `=` gets a rewrite hint after
  `Input should be '==', '<=' or '>='` (`< n` → `<= n - 1`, `> n` →
  `>= n + 1`, `=` → `==`; `!=` has no single-constraint form). The JSON schema
  is unchanged.
- A missing top-level `constraints` says to write `"constraints": []`; the
  field stays required.
- **MCP `tools/list` is about 60% smaller.** What a host receives before the
  first call — every tool definition plus the server instructions — went from
  about 168,000 characters to about 72,500. Only `solve_optimization`
  publishes the problem schema now; `validate_optimization_problem` and
  `recommend_backend` publish their `problem` parameter as a plain object that
  points at it. Inside the published schemas each field description is cut to
  its first sentence and the generated property titles are dropped; types,
  enums, bounds, defaults, `required` and `additionalProperties` are
  unchanged. The full schema with every description is still what the
  `annealbridge://schema` resource, `annealbridge export-schema` and
  `get_optimization_capabilities` with `include_schema: true` return. The
  server validates the whole document exactly as before. A test holds the
  total within 75,000 characters; see "Context cost" in `docs/mcp.md`.
- **MCP tools refuse arguments they do not declare.** A call such as
  `solve_optimization` with `"backend": "exact"` beside `problem` used to drop
  the extra argument silently and solve on the document's own backend. All
  four tools now answer with a tool error (`isError: true`) naming the
  argument and, when it is a field of the problem document, where it belongs
  (`problem.solver.backend`). The published input schemas carry
  `additionalProperties: false`.
- **MCP server instructions: no question before a local solve.** When the
  user named no backend, the agent is now told to run the first usable entry
  of `recommend_backend` without asking when it is a local backend, and to say
  which backend ran, why, and whether optimality was proven. It asks first
  only before a remote backend or when the user asked to compare or be
  consulted. The server's own behaviour is unchanged: `recommend_backend`
  advises and a backend is never substituted.
- **`annealbridge-mcp` logs at `WARNING` by default.** The per-solve `INFO`
  lines no longer reach stderr unless `--log-level info` is given.
- With `--json`, `solve`, `validate` and `recommend` now answer a document
  that does not fit the problem schema on stdout, with their own result model
  (`status: "invalid_problem"` / `valid: false`, the result the MCP tools
  return for the same document), and print nothing on stderr. The exit code is
  still `2`. Unusable input, a bad option and invalid settings are unchanged:
  one message on stderr, empty stdout.
- The `solve` report lists variables in natural name order (`p0_s2` before
  `p0_s10`), in the best solution and in an infeasible result's closest
  candidate. `--json` keeps the order of the result model.
- In the human-readable error and warning blocks, a recommended action shared
  word for word by several entries is printed once, under the first of them.
- `annealbridge --version`, `--help` and `example` no longer import the
  models, the solvers, numpy or dimod, and start in about 0.3 s instead of
  1.3 s.

### Fixed

- `OptimizationService.validate` / `recommend` / `solve`, `validate_problem`,
  `validate_problem_full` and `expand_problem` raise `TypeError` naming
  `OptimizationProblem.model_validate` when given something that is not an
  `OptimizationProblem`.
- `annealbridge-mcp --version` (and `annealbridge mcp --version`) prints the
  version and exits `0` on an install without the `[mcp]` extra, adding one
  stderr note that the server itself needs the extra. Every other argument
  still exits `2` with the install hint.

### Development

- A default-parameter quality baseline
  (`tests/scenarios/test_default_quality_baseline.py`): a 60-item knapsack, a
  140-variable roster and an 8-city tour with verified optima, solved with and
  without post-processing.
- A test holds MCP `tools/list` plus the server instructions within 75,000
  characters, and another checks in a subprocess that `annealbridge --version`
  loads neither the solvers nor dimod.

## [0.5.0] - 2026-11-18

### Upgrade notes

Read these before upgrading an existing installation or client; each is
described in full under Added, Changed, Fixed or Security below. The problem
schema, the result fields and the dependency floors are unchanged.

- **More codes.** The error catalog grows from 64 to 65 codes with
  `COEFFICIENT_MAGNITUDE_TOO_LARGE`, and validation adds the warning
  `FRACTIONAL_HARD_EQUALITY`. A client that switches on codes should expect
  them.
- **A problem whose coefficients overflow the floating-point range is now
  invalid.** `validate` answers `valid: false` and `solve` answers
  `invalid_problem` / `COEFFICIENT_MAGNITUDE_TOO_LARGE`, where `validate`
  used to accept it and `solve` returned `resource_limit_exceeded` /
  `PENALTY_OVERFLOW`. A client that matched on that status or code for such a
  problem has to match the new ones.
- **`fujitsu_da` no longer follows HTTP redirects, and refuses a response
  body larger than 64 MiB.** An endpoint configured through `FUJITSU_DA_URL`
  has to answer directly; one that redirected now fails with
  `REMOTE_SOLVER_ERROR`.
- **CLI: a problem file that is not UTF-8 exits with code `2`,** on one
  stderr line, where it used to print a traceback and exit `1`. A script that
  treated exit `1` as "the problem is invalid" no longer sees it for an
  unreadable file.
- **An MCP server started with `uvx` does not upgrade on its own.** `uvx`
  keeps the environment it resolved on its first run: run
  `uv cache clean annealbridge`, restart the host, and check with
  `annealbridge-mcp --version`. See Upgrading in `docs/mcp.md`.

### Added

- Warning `FRACTIONAL_HARD_EQUALITY`: on the BQM path, for a backend that is
  not exhaustive, a hard equality whose coefficients and `rhs` share a
  spacing below 1 (their greatest common divisor as exact rationals, as in
  `0.5x + 0.5y == 0.5`) can be violated by less than one unit, which the
  hard penalty is not derived for; a heuristic backend may then find no
  feasible solution. `validate`, `recommend` and `solve` now say so, at
  `constraints[i]` or at the generating constraint template. The warning is
  advisory: the compiled model is unchanged.

### Changed

- A problem whose finite coefficients add up beyond the floating-point range
  is now rejected during validation with `invalid_problem` /
  `COEFFICIENT_MAGNITUDE_TOO_LARGE` (new error code). Previously `validate`
  reported it as valid and `solve` returned `resource_limit_exceeded` /
  `PENALTY_OVERFLOW` "after 0 attempt(s)", even for a problem without a hard
  constraint. An overflowing objective range is reported on every path and
  by `validate_problem` (path `objective`), and `recommend` answers
  `valid: false`; an overflowing soft penalty bound is reported on the BQM
  path only (path `constraints`), and `recommend` lists the BQM-path backends
  as blocked.
- `PENALTY_OVERFLOW` before the first attempt has its own wording; the code
  and the `resource_limit_exceeded` status are unchanged. An initial penalty
  that is already infinite reads `Initial hard penalty inf exceeds the
  floating-point range: ...; nothing was compiled or solved`, and a finite
  initial penalty whose compiled model has a non-finite bias reads `The model
  compiled at the initial hard penalty ... has a non-finite bias: ...; no
  backend was called`. The message after one or more attempts is unchanged.
- The schema description of `solver.leap_hybrid_bqm.time_limit_seconds` and
  `docs/problem-format.md` now state what both hybrid backends have always
  done: a value below the sampler's minimum for the model is raised to that
  minimum and reported in `metadata.effective_time_limit_seconds`. Only the
  text changed; it was documented for `leap_hybrid_cqm` alone.
- `ANNEALBRIDGE_ENABLED_BACKENDS`: a name that matches no registered backend
  is still accepted, but is now listed in a WARNING at startup instead of
  silently enabling nothing.
- `recommend` validates the backend-independent part of a problem once, not
  once per backend, and one validation analyses each inequality once. Output
  is unchanged, log lines included. Measured on a problem with 3,000 binary
  variables and 3,000 hard inequalities, `recommend` took about 105 ms instead
  of 960 and `validate` about 58 ms instead of 103. For Python callers:
  `validate_expanded` takes an optional `cache` (new `ValidationCache`, one
  per expansion and per call; another expansion raises `ValueError`), and the
  estimates in `validation.estimates` take an optional `problem_analysis`
  (new `ProblemAnalysis`, built by `analyze_problem`).

### Fixed

- `optimality_proven` and `infeasibility_proven` are no longer `true` for an
  exhaustive backend whose enumeration the wall-clock limit interrupted: a
  partial enumeration proves nothing. This is a second line of defence:
  `SolverCapabilities` already refuses to declare a backend both exhaustive
  and interruptible, and the service no longer relies on that declaration
  alone. No built-in backend is affected.
- CLI: a problem file that is not UTF-8 (a UTF-16 file written by Windows
  PowerShell 5.1 `>` or `Out-File`, for instance) printed a traceback and
  exited `1`. It is now reported like any other unusable input, on one stderr
  line with exit code `2`, with a hint to save the file as UTF-8 when it
  starts with a UTF-16 byte-order mark. The message for stdin and for a file
  is the same and gives the offset of the first undecodable byte, never the
  bytes.
- Settings errors no longer echo a rejected `ANNEALBRIDGE_LIMITS` value (the
  message ended in `(got <value>)` under a header saying values are not
  echoed), no longer upper-case a key of that JSON object
  (`ANNEALBRIDGE_LIMITS.iterations`, not `.ITERATIONS`), and drop pydantic's
  `Value error, ` prefix.
- MCP: the tools parsed the submitted problem and assembled the capabilities
  view on the event loop, so a large document stalled every other request
  and progress notification of the server for as long as it took to parse.
  Both now run on a worker thread, like the validation, recommendation and
  solve that follow. Results, timing and cancellation are unchanged.
- `annealbridge-mcp` / `annealbridge mcp`: an installed `mcp` package too old
  for this version printed an `ImportError` traceback. It is now reported on
  one stderr line with an upgrade hint and exit code `2`, as a missing
  `[mcp]` extra is.
- Docs: `docs/limitations.md` attributed "typically returns a single sample"
  to both Leap hybrid backends; it applies to `leap_hybrid_bqm`. The
  `integer_knapsack` example output in `docs/cli.md` was missing its
  `Optimality proven: yes` line.
- `fujitsu_da`: a vendor response nested too deeply for the JSON parser
  raised an unclassified `RecursionError`. It is now the same
  `REMOTE_SOLVER_ERROR` as any other response that is not valid JSON.

### Security

- `fujitsu_da` no longer follows HTTP redirects. The standard library's
  default handling repeated the request — `X-Api-Key` header included —
  against whatever host the `Location` header named, without checking that
  the host was unchanged or that the scheme was still `https`. A 3xx answer
  is now reported as `REMOTE_SOLVER_ERROR` (`HTTP <status>: redirect not
  followed`) and nothing is sent to the redirect target. An endpoint
  configured through `FUJITSU_DA_URL` must therefore answer directly.
- `fujitsu_da`: the `job_id` the vendor returns is percent-encoded before it
  is placed in the status and delete request paths, so it can no longer
  change the path those requests (which carry the API key) are sent to. A
  `job_id` of `.` or `..` is refused as a response without a usable job ID.
- `fujitsu_da`: a response body larger than 64 MiB is refused with
  `REMOTE_SOLVER_ERROR` instead of being read and parsed without bound. The
  body is neither truncated nor quoted; the message names the limit and
  suggests requesting fewer solutions (`num_output_solution` × `num_group`).
  A result that large was accepted before.
- Release workflow: `mcp-publisher`, which runs with the OIDC identity that
  publishes to the MCP Registry, was downloaded from `releases/latest` and
  executed unverified. It is now pinned to one release and checked with
  `sha256sum -c` before it is unpacked.
- Release workflow: a pushed tag was built and published without any test
  having run on it. The workflow now runs the whole CI workflow on the tagged
  commit and publishes only when every job passes, and refuses a tag whose
  commit is not on `main`.
- All workflows: the GitHub token is read-only by default
  (`permissions: contents: read`) and every action is pinned to a full commit
  SHA. The release build pins `build` and `twine` to exact versions and no
  longer uses a pip cache.

### Development

- Tests no longer depend on the developer machine's configuration: an autouse
  fixture removes every `ANNEALBRIDGE_*` variable and points Ocean at an
  empty config file, so an exported setting or a `dwave.conf` holding a token
  cannot change a result.
- A skipped or xfailed test without the `remote` marker now fails the run;
  the "no skip, no xfail" rule was a convention before.
- Architecture tests: the import-boundary check now also sees relative
  imports, `from annealbridge import <package>` and dynamic imports with a
  literal module name; the backend-name check reads the names from the
  registry and scans all of `interfaces/` and `config/`.

## [0.4.0] - 2026-09-29

### Upgrade notes

Read these before upgrading an existing installation or client; all but the
last are described in full under Added, Changed or Fixed below.

- **Higher dependency floors.** `pydantic>=2.10`, `numpy>=2.0`,
  `dimod>=0.12.19`, `dwave-samplers>=1.3`, `typer>=0.26`, and with their
  extras `mcp>=2.1,<3` and `dwave-system>=1.26`. An environment pinned below
  one of them — to numpy 1.x, say — has to upgrade it before this release
  installs.
- **MCP: a problem that does not fit the schema is no longer a tool error.**
  `validate_optimization_problem`, `recommend_backend` and
  `solve_optimization` used to answer it with `isError: true` and pydantic's
  text; they now return a structured result, `status: "invalid_problem"` or
  `valid: false`, carrying the new codes `UNKNOWN_FIELD`, `MISSING_FIELD` and
  `INVALID_FIELD_VALUE`. A client that detected schema errors through
  `isError` has to read the result instead. On the CLI the exit code `2` is
  unchanged, but the stderr listing of such errors has a new format.
- **New output fields, always present.** `source` on every solution;
  `postprocess` and `postprocess_ms` on every attempt;
  `wall_clock_limit_reached` on the result, on every attempt and on every
  `postprocess` object; and in the capabilities view, `supports_interrupt` on
  every backend, `max_postprocess_candidates` and
  `max_postprocess_evaluations` in the `limits` of every non-exhaustive
  backend and `max_template_bindings` in every backend's `limits`, while
  `schema_version` now reports `"1.3"`. With the new options left at their
  defaults, every existing value other than the timings is unchanged, as are
  the ranking and the retries (a BQM solve's first `compile_ms` now includes
  the preparation its retries reuse); a client that rejects unknown fields
  has to accept these.
- **More codes.** The error catalog grows from 48 to 64 codes: fourteen new
  error codes and the two warnings only a run can raise,
  `POSTPROCESS_LIMIT_REACHED` and `WALL_CLOCK_LIMIT_REACHED`. Validation adds
  five warning codes, `CARDINALITY_FORM_AVAILABLE` and four about templates.
  A client that switches on codes should expect them.
- **The CLI's `--json` output and `export-schema` are always UTF-8 with `\n`
  newlines.** On Windows, a script that decoded redirected output in the
  console code page has to decode it as UTF-8.
- **The example files shipped in the package moved** from
  `annealbridge/interfaces/mcp/examples/` to
  `annealbridge/interfaces/examples/`. Their contents and the MCP resource
  URIs are unchanged; only code that read them by package path is affected.
- **Python API.** `diagnose_infeasibility`, `deduplicate_samples`,
  `evaluate_objective`, `evaluate_objective_batch`, `CandidateSet` and
  `ProcessedCandidates` are no longer importable from the module
  `annealbridge.orchestration.optimizer`; import them from
  `annealbridge.orchestration`, which exports them as before. Code that
  reads `problem.constraints` itself does not see the new cardinality
  constraints; `OptimizationProblem.all_constraints()` returns both kinds.
- **An MCP server started with `uvx` does not upgrade on its own.** `uvx`
  keeps the environment it resolved on its first run: run
  `uv cache clean annealbridge`, restart the host, and check with
  `annealbridge-mcp --version`. See Upgrading in `docs/mcp.md`.

### Added

- Opt-in post-processing in the original variables:
  `solver.postprocess: "repair_local_search"` (default `"none"`) takes the
  best `solver.postprocess_candidates` distinct samples of each attempt
  (default `10`), greedily repairs the infeasible ones and moves the feasible
  ones toward a local optimum, with single-variable ±1 steps and pair moves
  over two variables that share a hard constraint (a swap inside a one-hot
  group, trading one knapsack item for another). It never touches slack bits,
  encoding bits or the hard penalty, runs single-threaded on this machine
  whatever the backend, and is deterministic. Every assignment it produces is
  re-validated and ranked exactly like a solver sample, so rank 1 may be one
  the solver never returned; `Solution.source` (`repaired`, `local_search`,
  `repaired_local_search`) marks it, with `energy: null` and
  `sample_count: 0`, and `SolveAttempt.postprocess` / `postprocess_ms` report
  what it did and how long it took. It is skipped on an exhaustive backend,
  with `PARAMETER_IGNORED`. While it is on, an attempt whose samples were all
  infeasible but whose repair succeeded counts as feasible, so no penalty
  retry follows. Known limits: an integer moves by ±1 per step within a cap
  of `4 · n` steps, and permutation constraints such as a TSP's need four
  variables changed at once, which no move does. The human-readable report of
  `annealbridge solve` names the source and summarizes post-processing when
  rank 1 comes from it, and is unchanged otherwise. `PostprocessStats` and
  `SolutionSource` are exported from `annealbridge.models`. See the
  Post-processing section of `docs/problem-format.md`.
- Two server ceilings for it, reported in the capabilities limits of every
  non-exhaustive backend: `ANNEALBRIDGE_MAX_POSTPROCESS_CANDIDATES` (default
  `100`) on `postprocess_candidates`, and
  `ANNEALBRIDGE_MAX_POSTPROCESS_EVALUATIONS` (default `20000000`), a
  per-attempt budget of move evaluations that also charges each attempt's
  one-off setup, so a solve with retries can spend up to the number of
  attempts times it. Their keys, `postprocess_candidates` and
  `postprocess_evaluations`, are refused in `ANNEALBRIDGE_LIMITS` like the
  other built-in ones. Neither is checked while post-processing is off or on
  an exhaustive backend.
- Error code `POSTPROCESS_LIMIT` (`resource_limit_exceeded`):
  `postprocess_candidates` above its ceiling, or a problem whose single
  neighbourhood scan already exceeds the evaluation budget; refused before
  the backend is called and listed as blocking by `recommend`. Warning code
  `POSTPROCESS_LIMIT_REACHED`: post-processing stopped at the evaluation
  budget or the step cap; at most one per solve, the status is unaffected.
- `annealbridge example` lists the example problems shipped inside the
  package, one name and title per line, and `annealbridge example <name>`
  prints one to stdout byte for byte as the file holds it, so
  `annealbridge example knapsack > problem.json` or
  `annealbridge example knapsack | annealbridge solve -` works on any install,
  a core one without extras included. An unknown name lists the available
  ones on stderr and exits `2`. The command reads no `ANNEALBRIDGE_*`
  setting. It prints the same files the MCP server serves as
  `annealbridge://examples/<name>`. See the `example` section of
  `docs/cli.md`.
- `annealbridge capabilities --json` prints the structure the MCP tool
  `get_optimization_capabilities` returns by default (`include_schema:
  false`), field for field, with `problem_json_schema: null`; the schema
  itself stays with `export-schema`. Without `--json` it still prints the
  table.
- `solve`, `validate` and `recommend` read the problem from stdin when
  `PROBLEM_FILE` is `-`, decoded as UTF-8 with or without a byte-order mark;
  every message about it names the source `<stdin>`.
- A fifth example, `shift_scheduling` (`examples/shift_scheduling.json`):
  three people onto four shifts, one binary per person/shift pair, a
  minimized dislike objective, hard `== 1` coverage per shift, at most two
  shifts per person, no Monday night followed by Tuesday day, and one soft
  preference; the optimum has total dislike 7. It compiles to 21 variables,
  so validating or solving it on `exact` adds an `EXACT_NEAR_LIMIT` warning.
  The MCP server serves it as the new resource
  `annealbridge://examples/shift_scheduling`, the fuller counterpart of the
  `schedule_shifts` prompt.
- `solver.wall_clock_limit_seconds` (default `null`, no limit): an upper
  bound on a solve's wall-clock time on this server, measured from the same
  instant as `elapsed_ms`. It is a ceiling that stops the solve early, not
  the budget the remote option blocks' `time_limit_seconds` hands a vendor.
  When it runs out the solve stops at its next checkpoint and returns what it
  completed, re-validated and ranked as usual, with the status the result
  earns (`success`, or `infeasible` with a message saying nothing was found
  within the limit), `wall_clock_limit_reached: true` on the result, on each
  attempt that was cut short and on post-processing that stopped early, and
  one `WALL_CLOCK_LIMIT_REACHED` warning. The flags are set only when work
  was actually left undone — skipped reads, shards or batches, unfinished
  post-processing, a retry not started — never because the uninterruptible
  stages (validation, compilation, re-validation) ran past the limit, which
  they can. A limit that does not fire changes nothing, bit for bit; one that
  fires makes the result depend on machine speed and load, the worker
  counts, BLAS threads and the GPU, so the same seed can give a different
  result. Accepted by every schema version, finite and `> 0` or
  `INVALID_SOLVER_PREFERENCE`, with no server ceiling. See the Wall-clock
  limit section of `docs/problem-format.md`, and `docs/backends.md` for each
  backend's checkpoints and worst-case overrun (a `tabu` shard cannot be
  stopped once started; `simulated_bifurcation` drops a cut batch, so at the
  default 100 reads a limit that fires returns no samples).
- A new backend capability, `supports_interrupt`, reported by the
  capabilities view: `true` for `simulated_annealing`, `tabu` and
  `simulated_bifurcation`, `false` for `exact` and the four remote backends,
  which refuse a wall-clock limit with the new error code
  `WALL_CLOCK_LIMIT_UNSUPPORTED` (`invalid_problem`) in `validate` and
  `solve`, and list it as blocking in `recommend`. A backend cannot declare
  it together with `exhaustive`. A third-party backend that declares it must
  accept a keyword-only `interrupt` in `solve` (an `Interrupt`, from the new
  module `annealbridge.interrupt`; checked when the service is built), and
  when interrupted return the reads it completed, possibly none,
  with `RawSolverResult.interrupted=True` instead of raising. See Adding a
  backend in `docs/backends.md`.
- Cancelling a solve. An MCP client that cancels `solve_optimization`
  (`notifications/cancelled`, or an in-process client abandoning the call)
  now stops the solve: the handler returns once the solve's threads have
  finished, sends no response and no further progress. Measured on a
  simulated-annealing problem that takes about 5 s, cancelled after 0.5 s:
  the solve used to run on for about 4.9 s after the cancellation and now
  stops within about 0.1 s. A library caller passes
  `OptimizationService.solve(problem, cancel=CancelToken())` and calls
  `token.cancel()` from another thread; the solve then raises
  `SolveCancelled` (not an `OptimizerError`, and the only exception `solve`
  raises by design) with no partial result, its concurrency slot released
  and its threads finished. Both are exported from
  `annealbridge.orchestration`. On `exact` and the remote backends a
  cancellation only takes effect between backend calls; on a remote backend
  it makes no remote call, so a submitted job still runs and consumes quota.
  The CLI's Ctrl+C is unchanged. See `docs/mcp.md` and
  `docs/architecture.md`.
- `annealbridge solve` and `annealbridge validate` take
  `--wall-clock-limit SECONDS`, overriding `solver.wall_clock_limit_seconds`
  from the JSON; `nan` and `inf` exit `2`, any other value is validated like
  the same value in the JSON.
- Warning code `WALL_CLOCK_LIMIT_REACHED`, and error code
  `WALL_CLOCK_LIMIT_UNSUPPORTED` above.
- Problem schema version `"1.2"`, a superset of `"1.1"`, and with it
  `cardinality_constraints`: an optional top-level list of constraints on how
  many of a set of binary variables are chosen. Each entry is
  `{"id", "type", "variables", "operator", "rhs"}` plus `weight` when soft
  (and an optional `description`), meaning "the number of `variables` that
  take the value 1 `operator` `rhs`": one-hot is `"==", 1`, at most *k*
  `"<=", k`, at least *k* `">=", k`. It means exactly what the linear
  constraint with every coefficient 1 means — the same feasibility,
  `violation_amount` and soft score `weight × violation²` — and shares the
  constraint id namespace. `rhs` is an integer within ±(2³¹ − 1). Errors and
  warnings point at `cardinality_constraints[i]...` and speak in counts;
  every result lists the cardinality constraints in `constraint_evaluations`
  (and the infeasibility diagnostics' `hard_violation_rates`) after the linear
  ones, each under its own id with `actual_value` the number chosen. A
  non-empty list needs version `"1.2"` or later; an empty one is accepted by
  every version and left out when a problem is serialized. On the CQM path an
  entry is the native linear constraint it means. See the Cardinality
  constraints section of `docs/problem-format.md`.
- A pairwise encoding for a declared hard at-most-one: on the BQM path a hard
  cardinality constraint with `"<=", 1` over two or more variables compiles
  to `λ · Σ_{i<j} x_i·x_j` — no slack variable, no linear term — which is zero
  while at most one is chosen and at least λ otherwise, so the hard-penalty
  guarantee is unchanged, and `estimated_compiled_variables` counts no slack
  bit for it. Every other cardinality form, and every soft one, compiles bit
  for bit like the equivalent linear constraint. Measured against the slack
  form on six binary problems, `tabu` gained the most (it reached the proven
  optimum where the slack form rarely did) and `simulated_annealing` held or
  slightly improved its objective, while `simulated_bifurcation` improved on
  two problems but collapsed to nearly all-zero samples on a weighted
  set-packing problem, for a reason not yet understood; `docs/limitations.md`
  and `docs/backends.md` carry that caveat. The pairwise encoding can reach
  `PENALTY_OVERFLOW` sooner than the slack form, since it lacks the slack
  form's negative linear term; that is still always the structured error.
- Error codes `FEATURE_REQUIRES_NEWER_VERSION` (a field the problem's version
  does not have: a non-empty `cardinality_constraints` below `"1.2"`, or a
  non-empty template field below `"1.3"`; path `version`),
  `CARDINALITY_VARIABLE_NOT_BINARY` (an integer variable listed in a
  cardinality constraint) and `DUPLICATE_CARDINALITY_VARIABLE` (a variable
  listed twice in one), all `invalid_problem` and not retryable.
- Warning code `CARDINALITY_FORM_AVAILABLE`: in a version `"1.2"` or later
  document on a BQM backend, a hard linear constraint that is an at-most-one
  over two or more distinct binary variables, every coefficient 1, is pointed
  at `cardinality_constraints`, where it would need no slack variable. The
  constraint itself is never re-encoded: a linear `<= 1` keeps its slack
  encoding in every version.
- A sixth example, `exam_timetabling` (`examples/exam_timetabling.json`),
  version `"1.2"` with every rule a cardinality constraint: four exams into
  three slots, one binary per exam/slot pair, a minimized inconvenience
  objective, hard `== 1` per exam, hard `<= 1` per slot for exams that share
  students, and one soft `<= 1` preference; the unique optimum has total
  inconvenience 6 and it compiles to 13 variables. The MCP server serves it as
  the new resource `annealbridge://examples/exam_timetabling`;
  `annealbridge example` lists it, and `scripts/check_install.py` solves it
  on an installed wheel.
- In the Python API, exported from `annealbridge.models`:
  `CardinalityConstraint`; `LoweredCardinalityConstraint`, the frozen linear
  form `CardinalityConstraint.lowered()` returns (the same object for as long
  as the declaration's fields keep their values, a new one as soon as any
  changes, so it stays in memory until the problem is freed; its `terms`
  list is read-only by contract); and `OptimizationProblem.all_constraints()`,
  the linear constraints followed by the lowered cardinality ones, which is
  how every stage of the pipeline reads constraints.
- Problem schema version `"1.3"`, a superset of `"1.2"`, for large, regular
  models written once instead of entry by entry. Seven optional fields, all
  empty by default and left out when a problem is serialized: `index_sets`
  (named, ordered lists of string or integer elements, of order `"none"`,
  `"linear"` or `"cyclic"`), `parameters` (tables of numbers keyed by
  elements, as `{"key": [...], "value": n}` rows, with an optional
  `default`), `variable_families` (one variable per combination of index
  sets, named `x[a,0]`), and a template sibling for every explicit list —
  `objective.linear_term_templates`, `objective.quadratic_term_templates`,
  `constraint_templates` and `cardinality_constraint_templates` — that
  repeats one entry `for_each` binding of its indices (`"i in city"`), kept
  when every `where` condition holds (`"i != j"`, `"dist[i,j] > 0"`), with
  references such as `x[i,p+1]` and `dist[i,j]`. The strings follow two small
  ASCII grammars, parsed once and never evaluated. The server expands the
  templates into an ordinary problem before anything else — explicit entries
  first, then the generated ones in a fixed order — so validation,
  compilation, solving and re-validation are unchanged, and results carry the
  generated names (`x[a,0]`, constraint ids such as `city_once[a]`). A shift
  past the end of a `linear` set leaves out that objective term, or the whole
  generated constraint; a `cyclic` set wraps around. A generated variable that
  no objective term or constraint references is left out of the problem and
  of its solutions. Errors point into the template that caused them, and one
  the validator finds on a generated entry is mapped back to its template,
  its message ending with `(generated by ...)`; the lists are capped (20 per
  template, the rest counted by code). A non-empty template field needs
  `"version": "1.3"`. See the Templates section of `docs/problem-format.md`.
- `annealbridge.validation.expand_problem(problem)`, with the keyword
  `max_template_bindings` (default `250000`), which returns an
  `ExpandedProblem` (`source`, `problem`, `errors`, `warnings`,
  `limit_exceeded`) and never raises: the expanded problem, or the
  errors that stopped it, never a partial result. Exported with it are
  `ExpandedProblem`, `DEFAULT_MAX_TEMPLATE_BINDINGS` and `validate_expanded`,
  which validates an expansion with every path mapped back to the templates.
- `annealbridge expand PROBLEM_FILE` (a path, or `-` for stdin) prints the
  expanded problem as JSON on stdout, UTF-8 with `\n` newlines: a `"1.3"`
  document is labelled `"1.2"` and its emptied template fields are left out,
  so a server that only knows `"1.2"` accepts it. The expansion's warnings go
  to stderr; expansion errors go to stderr with exit `1` and nothing on
  stdout; a file that cannot be read, is not JSON or does not fit the schema
  exits `2`. It expands under `ANNEALBRIDGE_MAX_TEMPLATE_BINDINGS` and does no
  other validation. See the `expand` section of `docs/cli.md`.
- `ANNEALBRIDGE_MAX_TEMPLATE_BINDINGS` (default `250000`), the ceiling on
  expanding a document's templates: on the number of bindings they would
  iterate, computed before anything is generated, and on the work while
  generating, which also counts every pair of terms or members in a
  generated constraint. A document above it is refused whole, never
  truncated. The capabilities view reports it as `max_template_bindings`, the
  last key of every backend's `limits`.
- A template-expansion gate: expanding and validating a document with
  templates takes one of `ANNEALBRIDGE_MAX_CONCURRENT_SOLVES` slots of its own,
  in `validate`, `recommend` and `solve` alike, so parallel requests cannot
  multiply the memory an expansion takes; a full gate answers the retryable
  `CONCURRENCY_LIMIT`. A document without templates never takes it.
- Error codes `TEMPLATE_REFERENCE_INVALID`, `INDEX_SET_INVALID`,
  `PARAMETER_TABLE_INVALID`, `PARAMETER_VALUE_MISSING` and
  `DUPLICATE_TEMPLATE_NAME` (`invalid_problem`), and
  `TEMPLATE_EXPANSION_LIMIT` (`resource_limit_exceeded` from `solve`,
  `valid: false` from `validate` and `recommend`), none of them retryable; the
  catalog now has 64 codes. Warning codes `EMPTY_TEMPLATE_EXPANSION`,
  `TEMPLATE_BOUNDARY_SKIPPED`, `TEMPLATE_TERMS_MERGED` and
  `UNUSED_TEMPLATE_VARIABLES`, one per template or family, each with its
  count.
- A seventh example, `tsp_template` (`examples/tsp_template.json`), version
  `"1.3"`: the four-city tour of `tsp` written with two index sets (one of
  them cyclic), a distance table, one variable family and three templates. It
  expands to the model of `examples/tsp.json` term for term, with `x_a_0`
  named `x[a,0]`, and its optimum is again 8. The MCP server serves it as the
  new resource `annealbridge://examples/tsp_template` and now lists eight
  resources; `annealbridge example` lists it, and `scripts/check_install.py`
  solves it and runs `expand` on it on an installed wheel.

### Changed

- Schema version `"1.2"`, as seen from outside. Adding it leaves every
  `"1.0"` and `"1.1"` document parsing, validating, compiling, estimating,
  solving and serializing bit for bit as it did just before, the other
  changes of this release aside (pinned by tests, among them a compatibility
  golden recorded before the change, `tests/golden/compat_a377f35.json`);
  what changes is:
  - the problem JSON Schema, and with it the MCP tools' input schema, gains
    `cardinality_constraints` and `$defs.CardinalityConstraint`, the `version`
    enum gains `"1.2"`, and the descriptions of `constraints` and of a
    variable's `type` are reworded;
  - the capabilities view (MCP and `capabilities --json`) lists `"1.2"` in
    `schema_versions` (with `"1.3"`, below, it reports `schema_version:
    "1.3"`), and the descriptions of `schema_versions` and
    `supported_constraint_operators` are reworded;
  - `"version": "1.2"` is accepted instead of rejected, and the schema error
    for any other unknown version now lists `'1.2'` among the allowed
    values;
  - a `"1.0"` or `"1.1"` document carrying `cardinality_constraints`, which
    0.3.0 rejected as a field the schema does not declare, is now accepted
    when the list is empty; a non-empty one gets
    `FEATURE_REQUIRES_NEWER_VERSION`, and one whose entries are malformed
    gets the schema errors inside it first and the version error once they
    are fixed;
  - the MCP server instructions, the tool descriptions and the three prompts
    describe cardinality constraints and the version rule (`"1.1"` or later
    for integers, `"1.2"` or later for cardinality constraints); the
    `assign` and `schedule_shifts` prompts' embedded examples are now version
    `"1.2"` documents written with cardinality constraints (the same optima),
    while `pick_subset` stays `"1.0"`; the resource list and the
    `annealbridge example` list gain `exam_timetabling`; and the output
    schema descriptions of `ConstraintEvaluation.actual_value`,
    `constraint_evaluations` and `hard_violation_rates` state the order and
    the count.
- Schema version `"1.3"`, as seen from outside. Adding it leaves every
  `"1.0"`, `"1.1"` and `"1.2"` document parsing, validating, compiling,
  estimating, solving and serializing bit for bit as it did just before, the
  other changes of this release aside — the three existing goldens pass
  unchanged and were not re-recorded — and a `"1.3"` document without
  templates behaves exactly like the same document labelled `"1.2"`. What
  changes is:
  - the problem JSON Schema, and with it the MCP tools' input schema, gains
    the five top-level template fields, `objective.linear_term_templates` and
    `objective.quadratic_term_templates`, and their `$defs` (`IndexSet`,
    `Parameter`, `ParameterValue`, `VariableFamily`, `LinearTermTemplate`,
    `QuadraticTermTemplate`, `ConstraintTemplate`,
    `CardinalityConstraintTemplate`, `CardinalityMemberTemplate`), every one
    `additionalProperties: false`; the `version` enum gains `"1.3"`, and some
    descriptions are reworded;
  - the capabilities view (MCP and `capabilities --json`) reports
    `schema_version: "1.3"` and `schema_versions: ["1.0", "1.1", "1.2",
    "1.3"]`, every backend's `limits` ends with `max_template_bindings`, and
    some descriptions are reworded; the `capabilities` table shows the new
    limit on every row;
  - `"version": "1.3"` is accepted instead of rejected, and the schema error
    for any other unknown version now lists `'1.3'` among the allowed values;
  - a document of an earlier version carrying a template field, which 0.3.0
    rejected as a field the schema does not declare, is now accepted when the
    field is empty; a non-empty one gets `FEATURE_REQUIRES_NEWER_VERSION`
    naming every template field used, and one whose entries are malformed
    gets the schema errors inside it first;
  - the MCP server instructions, the tool descriptions and the closing part
    that all three prompts share describe templates and the version rule
    (`"1.3"` for templates); the prompts' embedded examples keep their
    versions; the resource list and the `annealbridge example` list gain
    `tsp_template`; and the CLI gains the `expand` command;
  - `ANNEALBRIDGE_LIMITS` refuses one more built-in key, `template_bindings`
    (twelve in all);
  - in the Python API, `validate_problem` and `validate_problem_full` take a
    keyword `max_template_bindings` (default `250000`) and expand a problem
    with templates first; and `OptimizationProblem.all_constraints()`, both
    compilers, `encode_integer_variables`, the objective builders and
    evaluators, `validate_solution`, `validate_batch`, `process_candidates`,
    `diagnose_infeasibility`, `run_postprocess`, `compute_objective_scale`,
    `variable_bounds` and `estimate_interaction_density` raise the new
    `TemplatesNotExpandedError` (a `ValueError`, exported from
    `annealbridge.models`) when handed a problem or objective whose templates
    are not yet expanded, instead of silently ignoring them.
- Visible even with post-processing off, the default: every solution now
  carries `"source": "solver"`, every attempt carries `"postprocess": null`
  and `"postprocess_ms": null`, and the capabilities `limits` of every
  non-exhaustive backend gain `max_postprocess_candidates` and
  `max_postprocess_evaluations`. Every other value, the ranking and the retry
  behaviour are unchanged.
- Raised the minimum dependency versions to the lowest ones the test suite
  actually passes against: `pydantic>=2.10`, `numpy>=2.0`, `dimod>=0.12.19`,
  `dwave-samplers>=1.3`, `typer>=0.26`, `mcp>=2.1,<3` (the `mcp`, `all` and
  `dev` extras) and `dwave-system>=1.26` (the `dwave` and `all` extras);
  `pydantic-settings>=2.7` is unchanged. The previous floors were never
  tested and did not hold: `dwave-system>=1.10` could not be resolved at all,
  `dimod` 0.12.0–0.12.1 and `numpy` 1.24 (on Python 3.12) have no wheels and
  need a compiler, pydantic before 2.10 warns about the `model_type` field on
  import, typer before 0.26 warns under click 8.5 and breaks under click
  8.2–8.4, numpy 1.x defaults to 32-bit integers on Windows, and `mcp` 2.0
  lacks the stdio client API. An environment pinned below a new floor (for
  example to numpy 1.x) has to upgrade that dependency.
- CI now runs the test suite on Windows as well as Linux (Python 3.11 and
  3.12 on both), adds a job that installs every direct dependency at its
  declared minimum (`uv pip install --resolution lowest-direct`) and runs the
  suite against it, and a test now checks that the version quoted in both
  READMEs and in the example outputs of `docs/output-format.md` and
  `docs/cli.md` matches `pyproject.toml`.
- A BQM retry no longer redoes the compile work that does not depend on the
  hard penalty (integer and slack encoding, the objective, the soft
  penalties): it is done once per solve and each retry only re-expands the
  hard penalty terms, with a model bit for bit identical to a fresh compile.
  How much a retry saves depends on the problem: measured on a 250-variable
  dense quadratic objective with one-hot constraints, a retry's `compile_ms`
  fell from about 53 ms to 5 ms; on a problem dominated by wide hard
  constraints, about 20%. The first attempt's `compile_ms` now includes that
  one-time preparation. A compiler takes part through the new optional
  `SupportsPrepare` protocol, whose `prepare()` returns a `PreparedModel`; a
  compiler without it compiles from scratch on every attempt, as before.
- A problem document that does not fit the schema — a field the schema does
  not declare, a missing required field, a value of the wrong type, a problem
  that is not an object — is now reported with three new error codes,
  `UNKNOWN_FIELD`, `MISSING_FIELD` and `INVALID_FIELD_VALUE` (not retryable),
  every such error at once, each with its path in the validator's notation
  (`constraints[0].terms[1].coefficient`; an unknown key that is not a plain
  identifier is written as a JSON string in brackets) and a catalog
  recommended action; the message never echoes the submitted value. Over MCP,
  `validate_optimization_problem`, `recommend_backend` and
  `solve_optimization` no longer answer such a document with a tool error
  (`isError: true` and pydantic's text) but with a structured result shaped
  like any semantic error: `status: "invalid_problem"`, or `valid: false`.
  This change leaves their published input schema byte for byte as it was
  (the schema grows only with the new schema versions above); only a call
  with no `problem` argument at all is still an SDK tool error. On the CLI,
  exit code `2` and an empty stdout under `--json` are unchanged, but stderr
  now lists the errors as `[CODE] path: message` under `Schema errors (n):`,
  each with its recommended action, instead of `path: message` lines. Semantic
  errors are still reported only once the document fits the schema. See the
  Schema errors section of `docs/errors.md`.
- The shipped example files moved from the package data of
  `annealbridge.interfaces.mcp` (`annealbridge/interfaces/mcp/examples/`) to
  that of `annealbridge.interfaces` (`annealbridge/interfaces/examples/`), so
  the CLI reads them without the `[mcp]` extra. The resource URIs and the
  four existing files are byte for byte unchanged, but anything that read
  the files by the old package path must switch to the new one.
- `docs/mcp.md` now states where each host keeps its configuration: Claude
  Desktop's `claude_desktop_config.json` on macOS and Windows (and the app's
  Edit Config button for any other build), the `claude mcp add --scope`
  locations of Claude Code, and Codex's `[mcp_servers.<name>]` tables in
  `~/.codex/config.toml`, with a TOML entry for AnnealBridge; each with its
  source. Both READMEs point at it from the MCP section.
- Visible without a wall-clock limit: every result and every attempt now
  carries `"wall_clock_limit_reached": false`, every `postprocess` object
  too, and every backend in the capabilities view (`--json` and the MCP
  tool) carries `supports_interrupt`. Every other value is unchanged; a solve
  with neither a limit nor a cancel token runs exactly as before, and an MCP
  solve, which now always carries a cancel token, returns the same result for
  the same seed.
- The shard pool of `simulated_annealing` and `tabu` names its worker
  threads `annealbridge-shard_<n>`, so they can be told apart in a thread dump.

### Fixed

- A failed shard of `simulated_annealing` or `tabu` in a solve with neither
  `solver.wall_clock_limit_seconds` nor a `CancelToken` (a library or CLI
  solve) no longer leaves the other shards running in the background: the
  shards not yet started are skipped, and the `SOLVER_ERROR` is reported only
  after the shards already running have ended, instead of at once. No shard
  thread outlives the solve, and its concurrency slot is no longer freed
  while they still use CPUs. The report can come later by up to one shard per
  worker (25 reads; see the overrun table in `docs/backends.md`). Successful
  results, seeded or not, are unchanged.
- On the CLI, a problem document nested too deeply, or holding an integer
  too long to parse, is now reported as invalid JSON with exit `2` on every
  command that reads one, instead of ending in a Python traceback.

- An integer variable (or, in schema `1.3`, a variable family) whose bound
  is too long for Python to write out (more than 4,300 digits) no longer
  makes validation raise `ValueError` while writing the bound into
  `INTEGER_RANGE_TOO_LARGE`: such a bound is now described by its length.
  Every bound Python can write out is shown exactly as before.
- Validating a problem with many hard linear constraints no longer takes
  time proportional to the number of variables for each of them: the check
  that a hard constraint can be met looked up the bounds of every variable
  per constraint. Results are unchanged; a problem with tens of thousands
  of constraints and variables validates in a second instead of minutes.
- The CLI's machine-readable output (`--json` on `solve`, `validate` and
  `recommend`, the new `capabilities --json`, and `export-schema`) is now
  always UTF-8 with `\n` newlines. On Windows, redirected to a file or a
  pipe, it used to be encoded in the console code page (cp950, cp1252, …)
  with `\r\n` newlines, so non-ASCII text in it did not decode as UTF-8, and
  a problem with a name the code page cannot encode made `solve --json` fail
  with `UnicodeEncodeError`. The JSON itself is unchanged; human-readable
  output and stderr are unchanged too. See the Output encoding section of
  `docs/cli.md`.

## [0.3.0] - 2026-09-22

### Added

- The MCP server now exposes three prompts and five resources beside its four
  tools. The prompts — `pick_subset`, `assign` and `schedule_shifts` — each
  take the user's request in their own words as one optional `request`
  argument and return a guide for turning that shape of request into a problem
  document (which decisions become variables, what the objective and the
  constraints are, which schema version to declare, which tools to call),
  ending in the smallest complete document of that shape; a host lists them in
  its input menu, which makes them the one place a user sees what the server
  is for without reading a tool description. They repeat what the server
  instructions already say and add no rule of their own, and a test validates
  and solves each embedded example. The resources are the four example
  documents (`annealbridge://examples/knapsack`, `integer_knapsack`,
  `assignment`, `tsp`) and the full problem schema
  (`annealbridge://schema`, the same text `annealbridge export-schema`
  prints), all `application/json`. The examples ship inside the package as
  data files, since the repository's `examples/` directory never reaches an
  installed wheel, and a test holds the packaged copies byte-for-byte equal to
  it. The server instructions now name both surfaces, and
  `scripts/check_install.py` checks an installed wheel lists them and serves
  the packaged example unchanged.
- `solve_optimization` reports progress. A host that sends a progress token
  with the call receives one MCP progress notification as each stage of each
  attempt starts — compile, solve, validate — carrying a message such as
  `attempt 2 of 3: solving on simulated_annealing` and the stage count as
  progress out of the total the attempt budget allows; without a token
  nothing is sent, and a notification the host can no longer receive is
  logged once and the rest skipped while the solve finishes regardless.
  Underneath, `OptimizationService.solve` grew a keyword-only `on_progress`
  callback, called with a new `orchestration.SolveProgress` (attempt number,
  attempt budget, stage, backend name, and the message above) on the solving
  thread and outside every timing window; an exception it raises is logged
  and dropped, never turned into `solver_error`. Without the argument the
  service behaves exactly as before, and the CLI passes none. `validate` and
  `recommend` report no progress.
- A successful `SolveResult` now carries a `message`: one deterministic
  English sentence an agent can relay as is, where the field used to be null
  unless something had gone wrong. It names the backend that produced the
  answer, whether optimality is proven, the rank-1 objective with the
  optimization direction, and how many distinct candidates the attempt saw,
  how many of those were feasible and how many are returned — every one a
  fact the result already carries in a field of its own, computed from the
  same values, so the sentence cannot disagree with what sits beside it.
  There are two shapes, one per kind of backend: `exact proved optimality:
  rank 1 has objective 17 (maximize); 10 of 16 distinct candidates were
  feasible, 5 returned.` when an exhaustive backend enumerated everything,
  and `simulated_annealing found 11 distinct candidates (10 feasible), 5
  returned: rank 1 has objective 17 (maximize); optimality is not proven.`
  for a heuristic. `with soft violation X` follows the objective when rank 1
  carries one, and the heuristic shape adds `on attempt N` when the answer
  came from a retry (an exhaustive backend is given a single attempt).
  It deliberately holds no timing and no configuration value or limit, so the
  same request produces the same sentence — timings stay in `elapsed_ms` and
  the per-attempt fields. The infeasible and failure paths keep the messages
  they had, and the `message` field description now documents all three.
- `OptimizationCapabilities` gained `annealbridge_version`, the installed
  package version, read from the same `package_version()` source as
  `SolveResult.annealbridge_version`, so a capabilities response names the
  build that produced it. Both interfaces build the same view: the MCP tool
  returns the field, and the CLI `capabilities` command carries it in the
  object it renders from, whose table still prints backends only.
- `recommend` orders the local heuristics by problem shape instead of by
  registry position, from two new `SolverCapabilities` declarations that are
  `False` unless a backend opts in: `strong_on_large_dense` (declared by
  `tabu` and `simulated_bifurcation`) and `weak_on_penalty_dominated`
  (declared by `simulated_bifurcation` alone). The first says the backend
  reaches the same energy as its peers in a fraction of the time on large
  dense unconstrained models; the second says it has a measured lower hit rate
  once hard constraints compile to penalties. A new `structure_fit` sort key,
  applied after the existing tiers and before registry order, scores a backend
  `0` when it declares the strength and the problem is large, dense and free
  of effective hard constraints, with the reason code `R_DENSE_STRENGTH`; `2`
  when it declares the weakness and the problem has at least one effective
  hard constraint, each of which becomes a penalty far above the objective,
  with `R_PENALTY_WEAKNESS`; and `1` otherwise. Both shapes are matched **only
  on the bqm path**, so a backend that compiles to cqm is never matched
  whatever it declares. Large means at least 500 estimated compiled variables,
  slack and integer encoding bits included; dense means the distinct variable
  pairs the model will couple — from the objective's quadratic terms and from
  the variable clique of every effective constraint, hard or soft, each pair
  counted once — reach at least half of `m(m−1)/2` for the `m` declared
  variables; and a hard constraint is effective when it has a non-zero
  coefficient and is not redundant over the declared bounds, since a redundant
  inequality such as `x <= 1` on a binary variable compiles to no penalty.
  Within the local heuristic tier a large dense problem with no effective hard
  constraint therefore ranks `tabu`, `simulated_bifurcation`,
  `simulated_annealing`; one with an effective hard constraint, such as the
  shipped knapsack, ranks `simulated_annealing`, `tabu`,
  `simulated_bifurcation`; a small unconstrained one matches neither shape and
  keeps registry order — and an `exact` the problem fits still ranks first
  overall in every case. Like every other dispatch in the service this reads a
  declaration, never a name, so `exact` and the remote backends are untouched,
  nothing becomes usable or unusable, and there is still no cost estimation,
  no benchmark and no history. The thresholds are calibrated on the
  measurements already recorded here and repeated in `docs/backends.md`, which
  gains a `Best for` column, a **When to choose it** paragraph per local
  heuristic, a section on this ordering — including what the conservative rule
  gives up on a large dense problem that does carry a hard constraint — and
  the two new fields in its "Adding a backend" checklist; `docs/mcp.md` and
  both READMEs describe the same thing from the agent's side.
- An eighth backend, `simulated_bifurcation`, implemented here on `numpy`:
  the classical-mechanics heuristic of Goto et al., "High-performance
  combinatorial optimization based on classical mechanics", *Science Advances*
  **7**, eabe7953 (2021). One integration step updates every variable of every
  read at once with a single dense matrix product, which is what makes it a
  matrix routine rather than a loop over reads. It is part of the core install
  — `numpy` is already a dependency — takes the BQM path, and honours
  `num_reads` (parallel trajectories), `num_sweeps` (integration steps) and
  `seed` (`0`–`4294967295`, the same range `tabu` declares). Both variants of
  the paper are implemented and selected by a `solver.simulated_bifurcation`
  option block: `mode: "discrete"` (dSB, the default) and `mode: "ballistic"`
  (bSB). Which one wins is problem-dependent, which is why the choice is
  exposed — on dense ±1 SK instances at 1000 variables dSB matched the best
  energy simulated annealing and tabu search found (−9112) in 3.9 s against
  their 33 s and 11.6 s, while bSB stopped three units short; on the shipped
  integer knapsack example it is the other way round, with dSB stalling at a
  local minimum three units above the optimum bSB reaches. Its weak spot is
  the small penalty-dominated QUBO that most of the shipped examples are: it
  hits their optimum in 1–5 % of its reads against about 7 % for the annealer,
  so the knapsack example needs roughly 2000 reads. Neither more steps nor a
  steepest-descent polish improved that when measured, so no polish is
  applied. It is registered fourth, after `tabu`, ranks with the other local
  heuristics in `recommend`, and is bounded by the existing
  `ANNEALBRIDGE_MAX_LOCAL_READS`, `ANNEALBRIDGE_MAX_SWEEPS` and
  `ANNEALBRIDGE_MAX_LOCAL_RETRIES` — it declares no time limit, because there
  is no wall clock anywhere in it. The result is a function of `(problem,
  num_reads, num_sweeps, seed, mode, device)`; the BLAS thread count is not
  part of that (measured bit-identical at 1 and 6 threads), but a different
  CPU instruction set or BLAS build may round the matrix products differently,
  which is a weaker promise than `tabu` makes and is documented as such.
- `ANNEALBRIDGE_SB_DEVICE` (`cpu`, the default, or `cuda`) chooses where the
  `simulated_bifurcation` dynamics run, with a new `gpu` extra
  (`pip install "annealbridge[gpu]"`) supplying PyTorch, imported lazily and
  only on the `cuda` setting. The extra is deliberately **not** part of `all`:
  torch is a large download, and on Windows the wheel PyPI serves is the
  CPU-only build, so a CUDA run needs `torch` reinstalled from PyTorch's own
  index — a second step a pip extra cannot express, and one the backends page
  spells out. **The backend never falls back to the CPU**: with `cuda` set, no
  torch reports `not_installed` and torch without a visible CUDA device
  reports `unavailable`, both through the ordinary capabilities view, because
  a silent fallback would hide a misconfigured server behind an answer that
  merely arrived more slowly. Measured on a GeForce GTX 1660 SUPER against the
  OpenBLAS CPU path on dense ±1 SK instances (1000 steps, 100 reads): 0.8 s
  against 2.3 s at 1000 variables, 6.4 s against 25.5 s at 5000, and 23 s for
  10 000 variables on the GPU at 740 MB of VRAM; the same request twice was
  bit-identical on the GPU, while the GPU's samples differ from the CPU's for
  the same request, as the device is part of the reproducibility contract.
- `ANNEALBRIDGE_SB_MAX_VARIABLES` (int ≥ 1, default `10000`) caps the compiled
  problem the `simulated_bifurcation` backend accepts, internal slack and
  integer-encoding variables included. It holds the couplings as a dense
  single-precision `N × N` matrix — `4 N²` bytes, about 400 MB at the default
  — so unlike the read and sweep ceilings it bounds memory rather than time,
  and like them it is a refusal, not a clamp: a larger problem is refused with
  the new `SB_VARIABLE_LIMIT` error code under `resource_limit_exceeded`,
  before compiling. The backend declares the cap in its capabilities (a new
  `compiled_variable_limit` declaration any backend may make), so the service
  checks it from the pre-compile estimate exactly as it checks the exhaustive
  ceiling, `recommend` lists the same refusal in `blocking`, and
  `capabilities` reports it as `max_variables`. It is a settings-only value,
  not a policy limit key, for the same reason the worker counts are: it sizes
  one backend's machine.
- A seventh backend, `tabu`, on `dwave.samplers.TabuSampler` — a multistart
  tabu search and a strong heuristic on dense QUBOs, where simulated annealing
  spends sweeps on moves tabu search rules out. It is part of the core install:
  no extra, no credential, no network. It takes the BQM path, honours
  `num_reads` and `seed`, and, having no notion of sweeps, declares
  `supports_num_sweeps=False` so a non-default `num_sweeps` raises
  `PARAMETER_IGNORED` rather than being swallowed by the sampler's `**kwargs`.
  Its seed range is `0`–`4294967295`, deliberately *not* the simulated
  annealer's `0`–`2147483647`: the two samplers in `dwave-samplers` disagree, so each
  backend declares its own rule instead of sharing a constant. It is registered
  third, after `simulated_annealing`, and bounded by the existing
  `ANNEALBRIDGE_MAX_LOCAL_READS` and `ANNEALBRIDGE_MAX_LOCAL_RETRIES` — no new
  limit key.
- The `tabu` backend fixes `timeout=None` and `num_restarts=0` rather than
  accepting the vendor defaults, and neither is reachable from a solver
  preference. The vendor's `timeout=20` is a 20 ms wall clock *per read*, which
  would make every answer a function of the machine's speed and its current
  load — at 2000 variables the first search is still being cut off mid-way and
  returns a worse energy than the untimed one. With the wall clock gone,
  `num_restarts=0` is what bounds the work instead: one plain search per read,
  costing a predictable *count* of variable updates (about 4 ms per read at 30
  variables, 12 ms at 200, 88 ms at 800, 330 ms at 2000, single-threaded).
  Restarts were not traded away for quality — on dense ±1 SK instances at 300
  and 600 variables, a fixed time budget spent on more restarts scored no
  better than the same budget spent on more reads — so diversification is left
  to `num_reads`, which the caller controls and policy caps. The result is
  therefore a function of `(problem, num_reads, seed)` alone.
- `ANNEALBRIDGE_TABU_WORKERS` (int ≥ 1, unset auto-detects the CPUs available
  to the process) sets how many read shards the `tabu` backend samples at once.
  It is a separate variable from `ANNEALBRIDGE_SA_WORKERS` because the two
  samplers are tuned independently, and like it, it changes wall time only —
  never a result.
- `tests/unit/test_registry_entry.py` pins what the MCP Registry entry depends
  on but nothing else would notice going missing: the
  `mcp-name: io.github.TheTsungYing/annealbridge` comment in `README.md` —
  present *and* followed by a boundary, since a name glued to a trailing
  character fails to match just as silently as a deleted line — the same name
  in `server.json`, its PyPI identifier being this distribution, and both of
  its version fields equalling `pyproject.toml`. The release workflow checks
  the versions too, but only once a release is under way; these run on every
  `pytest`, and the README marker had no check at all — dropping it let PyPI
  publish and failed only the registry job, after the version number was spent.

### Changed

- `get_optimization_capabilities` takes an `include_schema` boolean that
  defaults to `false`, and the default response no longer carries
  `problem_json_schema`: the field's type went from `object` to
  `object | null`, so the output schema a host sees changed with it. The
  schema was roughly three quarters of every response, so the plain call is
  now about a quarter of its former size, and an agent that only
  needs the backend list with its limits now pays for none of it, while
  `include_schema: true` returns exactly the schema it always did, identical
  to what `annealbridge export-schema` prints. `build_capabilities` grew a
  matching `include_schema` keyword argument defaulting to `true`, so the CLI
  `capabilities` command and every other direct caller are unchanged; with it
  false the cached schema is not even serialised, rather than serialised and
  dropped. The server instructions and the `validate_optimization_problem`
  description now say to pass `include_schema: true` when the schema itself is
  what is needed, and `scripts/check_install.py` asks for it the same way —
  which is also where the stale `Call order` assertion, left behind when
  those instructions' heading became `When to call each tool`, is fixed.
- The `structure_fit` key described under *Added* changes what `recommend`
  prints for problems that already existed: the shipped
  `examples/knapsack.json` now lists `simulated_bifurcation` last among the
  local heuristics and carries one extra reason code,
  `R_LOCAL_HEURISTIC, R_PENALTY_WEAKNESS`, where it previously carried
  `R_LOCAL_HEURISTIC` alone. No backend became usable or unusable, and
  `solve` is unaffected — `solver.backend` is still used exactly as given.
- The MCP server instructions now tell an agent how to turn a recommendation
  into the one backend a request carries, which was the one step the four tool
  descriptions left to guesswork. A backend the user named is used as given
  and never substituted; otherwise `recommend_backend` is called — the step is
  no longer described as being for when "the choice is not obvious" — and its
  reason codes are read, `R_DENSE_STRENGTH` and `R_PENALTY_WEAKNESS`
  included. When more than one local backend is usable and the user did not
  ask for an answer without being consulted, the agent presents the top
  entries with one-line reasons and **asks** which to run instead of deciding
  silently; either way the answer names the backend that ran and why. The
  `recommend_backend` and `solve_optimization` descriptions carry the matching
  sentences, and the instructions still name no configuration value and no
  limit — the reason codes they point at are categorical.
- The read sharding the simulated annealer grew — the fixed 25-read shard
  layout, the `SeedSequence`-derived per-shard seeds, the bounded fan-out and
  the in-order merge — moved out of `solvers/simulated_annealing.py` into a
  shared `solvers/sharding.py`, because `tabu` needs exactly the same rules and
  the reproducibility contract they carry (layout and seeds depend on
  `(num_reads, seed)` alone, so the answer is the same at any worker count) is
  one contract, not two that happen to agree. `simulated_annealing` behaves
  identically: same shard size, same derived seeds, same results for the same
  seed.
- The release workflow publishes to the MCP Registry as well as to PyPI. A new
  `publish-registry` job runs after `publish-pypi`, authenticates with GitHub
  OIDC (no stored credential) and publishes `server.json`. It first polls
  PyPI for the exact version being released and the
  `mcp-name: io.github.TheTsungYing/annealbridge` marker, because the registry
  proves ownership by reading that line out of the description PyPI renders
  from `README.md` and the JSON API lags an upload by a few seconds. The
  existing tag check now also refuses a `server.json` whose two version fields
  disagree with the tag, before anything irreversible happens. Recorded in the
  *Releasing* section of `CONTRIBUTING.md` and the *MCP Registry* section of
  `docs/mcp.md`.
- The MCP server instructions and tool descriptions now say which tool is worth
  a call in a given situation instead of prescribing the same four steps every
  time. On a local backend an agent may call `solve_optimization` directly —
  an invalid document comes back as `invalid_problem` carrying the same errors
  and `recommended_action` `validate_optimization_problem` would have given, so
  nothing is lost by finding out that way — while a remote backend or a large
  problem is still validated first, before quota is spent, and
  `get_optimization_capabilities` is for when the backend list with its limits
  or the full schema is actually needed rather than for every problem. On a
  host that asks the user to approve every tool call, a simple problem now
  costs one or two approvals instead of four. The instructions and the
  `solve_optimization` description also open with the everyday requests this
  server answers — which items to take within a budget or capacity, how to
  assign people or jobs to seats, shifts or machines, in which order to visit a
  handful of places, how to split things into groups or pick a subset meeting
  several requirements at once — so an agent recognizes them when the user
  never says "optimization". The **choosing a backend** rules (a named backend
  is used as given; otherwise `recommend_backend`, and more than one usable
  local backend means asking the user) and the four rules a first document
  breaks are unchanged, and the instructions still name no configuration value
  and no limit. Both READMEs gained a *what this is not for* section and the
  `--version` warm-up command in their MCP sections; `docs/mcp.md` matches, in
  its *Server instructions* and *Typical agent workflow* sections.

## [0.2.1] - 2026-09-16

Published to the [MCP Registry](https://registry.modelcontextprotocol.io) as
`io.github.TheTsungYing/annealbridge`. No optimization behaviour changed.

### Added

- `annealbridge mcp` runs the MCP server, exactly as the `annealbridge-mcp`
  console script does. Every argument is handed to the server's own parser,
  `--help` and `--version` included, so the two entry points answer
  identically, and a missing `[mcp]` extra prints the same one-line install
  hint on stderr and exits `2` through the same shim. It exists for the MCP
  Registry, which composes a package command as `<runtimeHint>
  <runtimeArguments> <identifier> <packageArguments>` and requires
  `identifier` to be the PyPI project name, so no console script whose name
  differs from the project is reachable. `server.main()` gained optional
  `argv` and `prog` parameters to support it; their defaults are the console
  script's previous behaviour. Documented in the new `mcp` section of
  `docs/cli.md` and the *Installation* section of `docs/mcp.md`.
- `server.json` in the repository root describes the server for the MCP
  Registry. A registry client resolves it to
  `uvx --from=annealbridge[mcp] annealbridge mcp`, covered by a real
  subprocess test. Its two version fields must equal the `pyproject.toml`
  version of the release being published.

### Changed

- `README.md` carries an `mcp-name: io.github.TheTsungYing/annealbridge` HTML
  comment. The MCP Registry proves ownership of a PyPI package by looking for
  that line in the description PyPI renders from the README, so it must
  survive every release; dropping it breaks the next registry publish.
  Documented in the new *MCP Registry* section of `docs/mcp.md`.

## [0.2.0] - 2026-09-16

### Added

- `annealbridge --version` and `annealbridge-mcp --version` print
  `annealbridge <version>` and exit `0`. Both are answered before any
  `ANNEALBRIDGE_*` setting is read, so they work while a setting holds an
  invalid value, and `annealbridge-mcp` logs no unknown-variable warning for
  them; `annealbridge --help` and `annealbridge-mcp --help` now list
  `--version` (subcommand help does not). Without the `mcp` extra,
  `annealbridge-mcp` still reports the missing extra and exits `2`.
  Documented in the new *Global options* section of `docs/cli.md` and the
  option table of `docs/mcp.md`.
- Each backend entry of `get_optimization_capabilities` gains `seed_min` and
  `seed_max`: the inclusive range of `solver.seed` the backend accepts, or
  `null` when it declares none. A backend declares them on
  `SolverCapabilities` — both together, only with `supports_seed=True` and
  with `seed_min <= seed_max`, or the declaration fails to construct. They
  are the backend's own rule, not a policy limit. `simulated_annealing`
  declares `0`–`2147483647`. Documented in the *BackendCapability* table of
  `docs/output-format.md`, the `get_optimization_capabilities` section of
  `docs/mcp.md` and *Declare `SolverCapabilities`* in `docs/backends.md`.

### Changed

- Both READMEs were restructured for a first-time reader: a PyPI badge, a
  Mermaid flowchart of the pipeline under the tagline (replacing the ASCII
  diagram), then *Quick start* (`pip install` and a self-contained Python
  knapsack that needs no file), *Use it from an AI agent (MCP)* (the `uvx`
  host entry, `claude mcp add` and the three tool calls behind one chat
  turn), *Use it from the command line*, *The problem JSON*, *How it works*,
  *Backends*, *Design guarantees* (the former *Features*), *Documentation*
  and *Development*. *Installation in depth*, *Security in one paragraph*
  and *Status* were folded into one-line pointers to `docs/mcp.md`,
  `docs/security.md` and `docs/limitations.md`; no technical statement
  changed.
- Dependency floors now match what the code actually calls:
  `pydantic-settings>=2.7` (`NoDecode`) and `dwave-system>=1.10`
  (`LeapHybridCQMSampler`). Older versions installed but failed on import or
  on the first hybrid CQM solve.
- The default test suite is strict: `xfail_strict` makes an xfail that starts
  passing a failure, and `filterwarnings = error` turns every warning into
  one. CI now runs on pushes to `main` and on pull requests only, cancels a
  superseded run on the same ref, and caches pip downloads between runs.
- A new *Upgrading* section in `docs/mcp.md` records that `uvx` reuses the
  environment it resolved on its first run, so a later release does not reach
  an existing host configuration by itself: `uv cache clean annealbridge` and
  a host restart do, `--refresh` re-resolves a single run at the cost of a
  network round trip, and pip or pipx installs upgrade the usual way.
  `annealbridge-mcp --version` and the `annealbridge_version` field of a
  result identify the version actually running. Both READMEs point at it from
  the MCP section.
- Documentation corrections: the `mcp dev` command in `docs/mcp.md` now points
  at `src/annealbridge/interfaces/mcp/__init__.py` (the previous target,
  `server.py`, loaded a second server instance that exposes no tool); the CLI
  examples in both READMEs show the `Elapsed` and `Optimality proven` lines;
  the capabilities docstring, `docs/mcp.md` and `docs/configuration.md` state
  that `solver.backend` accepts only the six built-in names and that a
  registry key must equal its `capabilities.name`; the `capabilities` example
  in `docs/cli.md` notes that it reflects an install without the `dwave`
  extra; and `docs/configuration.md` records that `ANNEALBRIDGE_SA_WORKERS ×
  ANNEALBRIDGE_MAX_CONCURRENT_SOLVES` bounds the concurrent sampling threads.
- Fujitsu DA result decoding drops an unreachable branch and gains tests for
  malformed vendor responses.
- `recommend()` now reports an exhaustive backend's `EXACT_VARIABLE_LIMIT`
  blocking entry in the same wording `solve()` uses — "Compiled problem has N
  variables (including internal), exceeding the exhaustive backend limit of
  L", where it previously said "Estimated compiled variables (N) exceed the
  exhaustive backend limit of L". The code, the `solver.backend` path and the
  condition that triggers it are unchanged.
- Internal tidy-up of `orchestration/` (no behaviour change): `ExecutionPolicy`
  gains `required_limit()`, which every solve-time check now reads its ceiling
  through instead of comparing against a possibly-`None` `limit()`; the
  `NO_COMPILER_FOR_MODEL_TYPE` and `EXACT_VARIABLE_LIMIT` messages are built
  by one function each in `orchestration/limits.py`; and the service's
  compile/solve/validate loop is split into `_prepare_attempts`,
  `_solve_attempt` and the pure `_infeasible_message`, with the last
  attempt's metadata assigned in exactly one place.
- Internal tidy-up of `validation/` and `orchestration/limits.py`, with a new
  `models/reflection.py` (no behaviour change): the backend-fit warnings are
  split into `_warn_exact_limits` and `_warn_embedding_density`, the decision
  behind `PARAMETER_IGNORED` is the pure `_ignored_parameters`, and the
  annotation reflection the validator and the limit checks each carried is
  now one set of primitives in `models/reflection.py`. Every warning code,
  message, path and order is unchanged.
- The Fujitsu DA backend's INFO line after a solve uses the format every
  other backend logs: "Backend fujitsu_da solved problem <name>: <n>
  variables, <m> samples (job_id=…, solve_time_us=…,
  effective_time_limit_seconds=…)", where it previously said "Backend
  fujitsu_da finished job <id>: <n> variables, <m> solutions (…)".
- `docs/backends.md` records the fixed cost of simulated-annealing sharding:
  every shard re-runs the sampler's default beta-range estimate, which with
  `ANNEALBRIDGE_SA_WORKERS=1` and 400 reads (16 shards) adds about 9–18 %
  wall time at the default 1000 sweeps and 52–73 % at 200 sweeps; more
  workers offset it. It also states that the D-Wave backends declare their
  credentials through `solvers.ocean.ocean_sampler_holder`.
- Internal tidy-up of `config/`, `interfaces/` and `orchestration/limits.py`
  (no behaviour change): `ServerSettings.to_policy()` copies the fields
  listed in `ExecutionPolicy.model_fields`, with a test pinning the two
  models' field names, types, defaults and bounds to each other; the
  `enabled_backends` / `allow_remote` gates are defined once in
  `policy_gate_errors`, shared by `gate_errors` and the capabilities view's
  `enabled`; `interfaces.composition.exit_on_settings_error` gives the CLI and
  the MCP server one settings-error message and exit `2`; and the CLI's
  `solve`, `validate` and `recommend` share `_run` and `Annotated` option
  aliases, with help and output unchanged word for word.
- Internal tidy-up of `solvers/` (no behaviour change): backends share
  `base.result_from_sampleset`, `base.log_solved` and `base.record_column`;
  the D-Wave backends obtain their sampler holder from
  `ocean.ocean_sampler_holder`, which also declares their credentials and the
  Ocean config-file token source; remote metadata is built by one function,
  `metadata.remote_metadata`, which still filters timing through the
  whitelist and which `sanitize_sampleset_info` now uses; and a comment
  explains why the simulated-annealing seed range copies the
  `dwave-samplers` rule, with a test pinning that rule and the single- and
  multi-shard paths to it.
- Development tooling adopts `ruff` (no runtime behaviour change): it is
  installed with the `[dev]` extra and enables only the F (Pyflakes) and I
  (import sorting) rules, configured under `[tool.ruff]` in `pyproject.toml`.
  CI's Test job runs `ruff check .` before `pytest`, and `pytest` still runs
  when that step fails. Imports were re-sorted to match, except in
  `annealbridge.interfaces.mcp`, whose server-before-tools order is kept so a
  core-only `annealbridge-mcp` still exits 2 with the install hint; one unused
  import was removed from a test and a shared test fixture was renamed. There
  is no formatter.
- A `solver.seed` outside the range the selected backend declares is now
  refused during validation: `validate` and `solve` report
  `INVALID_SOLVER_PREFERENCE` at `solver.seed` ("solver.seed must be an
  integer between 0 and 2147483647 on backend simulated_annealing, got -1"),
  so `validate` returns `valid: false` and `solve` returns `invalid_problem`
  without calling the backend. Previously `validate` reported the problem
  valid and `solve` returned `solver_error` with a sampling error — on a
  request of at most 25 reads the sampler's own message, which states the
  range as `0` to `2^32 - 1`. Only `simulated_annealing`
  declares a range; a backend that does not support seeding still raises
  only `SEED_IGNORED` for any seed, the problem schema accepts the same
  values (only the `seed` field description now mentions the range), and
  `version: "1.0"` and `"1.1"` documents are checked by the same rule — a
  seed the sampler rejected before is now refused earlier, and no seed it
  accepted is refused. Documented in
  `docs/problem-format.md`, `docs/backends.md`, `docs/errors.md` and
  `docs/mcp.md`.
- `recommend()` lists a validation error that only one backend's declaration
  raises — today a seed outside its range — in that backend's `blocking`: the
  entry is `usable: false` with `R_UNUSABLE` and
  `estimated_compiled_variables: null`, while the problem stays `valid` and
  the other backends are unaffected. Previously that backend was reported
  usable although a solve on it failed. Documented in the
  *BackendRecommendation* table of `docs/output-format.md`.
- The `INVALID_SOLVER_PREFERENCE` recommended action adds that a seed must
  lie within the seed range the selected backend declares in its
  capabilities. Documented in `docs/errors.md`.

### Fixed

- `get_optimization_capabilities` and `annealbridge capabilities` no longer
  fail as a whole when one backend's availability check raises: that backend
  is listed with `available: false` and the redacted `unavailable_reason`
  "availability check failed: unexpected <ExceptionClass>: <message>", and
  the other backends are listed as usual. Previously the MCP tool returned a
  generic tool error and the CLI command exited `1`. A backend reporting an
  availability category outside the known set is listed the same way, its
  redacted detail ("no reason reported" when it gave none) followed by
  "(unknown availability category '<category>')"; `solve` and `recommend`
  now redact that detail in their message too. The view now asks through the same
  guard `solve` and `recommend` use, whose results and messages are
  unchanged. Documented in `docs/output-format.md`, `docs/mcp.md` and
  `docs/cli.md`.
- `annealbridge-mcp` now also exits `2` with one `Error: ...` line on stderr,
  instead of exit `1` with a traceback, when every setting is valid but the
  service refuses to be wired from them — for example a registered backend
  declaring a limit key the policy has no value for. When the server is used
  without its entry point (`mcp dev`, an embedding host), the service is
  built on the first tool call; a settings error there now reaches the client
  as `Error executing tool <name>: <settings message>`, naming the variable
  but never its value, and the server logs it at `INFO` without a traceback.
  Previously the
  client got only `Error executing tool <name>` and the server logged the
  error with a traceback. Documented in `docs/mcp.md`.
- The MCP server's own log format now takes effect. Started through
  `annealbridge-mcp` or `python -m annealbridge.interfaces.mcp.server`, every
  record is one stderr line, `<asctime> <LEVEL> <logger name>: <message>`,
  the unknown-`ANNEALBRIDGE_*`-variable `WARNING` included. Previously the
  rich handler the MCP SDK installs at import left the server's logging setup
  without effect, so records came out in rich format, wrapped at 80 columns.
  stdout still carries only the stdio protocol, and uses that bypass the
  entry point (`mcp dev`, an embedding host, an in-memory `Client(mcp)`) keep
  the SDK's handler. Documented in `docs/mcp.md`.
- `metadata.timing_us` drops a whitelisted key whose value is NaN or
  ±infinity, or an integer too large for a float — including a Fujitsu DA
  millisecond string `"NaN"` or `"inf"`, or one that overflows when converted
  to microseconds — and keeps the
  others; `effective_time_limit_seconds` and `average_chain_break_fraction`
  are `null` (not reported) when not finite. Previously such values were
  serialised as `null` inside `timing_us`, against its `number` type, so an
  MCP client validating the tool's output schema rejected the result.
  Documented in the *Timing whitelist* paragraph of `docs/output-format.md`
  and the Fujitsu DA section of `docs/backends.md`.

### Performance

- Five hot paths do less repeated work; every output — biases, violations,
  `satisfied` flags, ranking, metadata — is bit-for-bit what it was. The BQM
  compiler's non-finite-bias check reads dimod's numpy vectors instead of
  iterating every bias in Python (about 20 ms → 0.04 ms on a model with
  eighteen thousand interactions, paid again on every retry); the batch
  validator computes each constraint residual once instead of twice; the
  INFO trace line derives the penalty scale from the hard penalty already
  computed instead of walking the problem a second time; the Ocean config
  parse behind `is_available()` is memoised on the same credential
  fingerprint the redaction cache uses (env token plus every config file's
  path, mtime and size — any change still shows on the next call), so one
  capabilities query parses the INI once rather than once per D-Wave
  backend; and a Leap hybrid attempt fetches its sampler twice instead of
  three times and asks `min_time_limit` once instead of twice, the
  pre-submission check's value being reused by the solve of the same
  attempt. The submitted `time_limit` is unchanged.
- Candidate deduplication and ranking (spec §25) do the same work with
  fewer sorts; `samples`, `energies`, `counts` and the ranked top-k are
  identical for every input. Integer (CQM and decoded-integer) rows are
  packed into a few `uint64` words -- one field per column, sized to that
  column's range -- instead of one sort key per column, so a 200-variable
  result sorts on a handful of keys rather than 201 (10.8 → 3 ms on 2000
  rows, 54 → 18 ms on 10000). Ranking builds the assignment tie-break key
  and runs the full sort only on the rows that can still place in the
  top-k (found with a partition on ranking score, then objective value,
  keeping every row tied at the k-th place), instead of on every feasible
  candidate. Assignments that fit one packed word -- up to 64 binary
  variables, so every exact-backend enumeration -- deduplicate with a
  single stable sort on the word plus a vectorised per-group minimum,
  rather than a two-key sort, and the first-seen order is recovered with
  a counting pass instead of another sort (a 2^20-row enumeration
  deduplicates in about 230 ms instead of 490).
- The BQM compiler gathers every linear, quadratic and offset contribution
  in Python and lets dimod build the model once from numpy vectors,
  instead of feeding each penalty term into a live model through
  `add_linear` / `add_quadratic` (about a microsecond per call). Every
  bias is the same chain of float additions in the same order, so the
  compiled model -- variable order, offset, each linear and quadratic bias
  -- is bit-for-bit what it was (checked against the previous compiler on
  the 40 golden problems, the examples and 900-odd random binary and
  integer problems, including fractional equality coefficients and soft
  weights); a 200-integer-variable, 25-constraint problem compiles in
  about 31 ms instead of 65. The estimates and the validator analyse each
  inequality once per pass: `count_slack_bits` and `constraint_bit_count`
  accept the caller's `analyze_inequality` result, so
  `estimate_compiled_variables`, `estimate_encoded_interactions` and the
  inequality warnings no longer analyse the same constraint twice (full
  validation of the same problem about 2.0 ms instead of 3.0), and
  `expand_square` indexes its pair loop instead of slicing a new list per
  variable. Every estimate and warning is unchanged.

### Security

- The vendor job id in the Fujitsu DA backend's two INFO lines (`submitted
  job` and the solve line) now passes through credential redaction.
- The problem name (the user-supplied `problem.name`) in the INFO line every
  backend logs after a successful solve now passes through credential
  redaction; the exact, simulated-annealing and D-Wave backends previously
  logged it verbatim.

## [0.1.0] - 2026-09-11

First public release.

### Added

- Structured `OptimizationProblem` JSON contract (schema versions `1.0` and
  `1.1`) with binary and bounded-integer variables, linear/quadratic
  objectives, and hard/soft linear constraints.
- Deterministic pipeline: validate → compile → solve → re-validate every
  candidate against the original problem → rank. Feasibility and objective
  values are never inferred from solver energy.
- BQM compiler (automatic hard-constraint penalties, binary slack for
  inequalities, binary encoding of integers) and CQM compiler (native
  constraints, native integers).
- Six solver backends behind one `SolverBackend` protocol: `exact`,
  `simulated_annealing`, `dwave_qpu`, `leap_hybrid_bqm`, `leap_hybrid_cqm`
  and `fujitsu_da` (Fujitsu Digital Annealer over its HTTPS API, no vendor
  SDK).
- Backend recommendation (`recommend_backend` / `annealbridge recommend`),
  advisory only.
- MCP server (`annealbridge-mcp`, stdio and streamable-http) exposing
  `get_optimization_capabilities`, `validate_optimization_problem`,
  `recommend_backend` and `solve_optimization`.
- CLI (`annealbridge`) with `solve`, `validate`, `recommend`, `capabilities`
  and `export-schema`.
- Policy layer driven by `ANNEALBRIDGE_*` environment variables: remote
  execution and remote retries off by default, every resource limit enforced
  as an error and never silently clamped, no silent fallback between
  backends.
- Credential redaction for every remote backend, declared per backend and
  covered by a credential-leak test suite.
- Architecture tests that enforce the layering (`models ← validation ←
  penalty ← compiler ← solvers ← orchestration ← CLI / MCP`) and prove that a
  new backend plugs into the pipeline without changing it.
- A `Release` workflow (`.github/workflows/release.yml`) publishes the built
  distribution to PyPI through Trusted Publishing when a `vX.Y.Z` tag is
  pushed; it refuses a tag that does not match the `pyproject.toml` version.
  Running the workflow by hand publishes the same artefact to TestPyPI.
- The READMEs and `docs/mcp.md` document `uvx` / `pipx` as the way to run
  `annealbridge-mcp` without managing a virtual environment, give the
  `uvx`-based `claude_desktop_config.json` entry first, and show Claude Code's
  `claude mcp add`. The links in `README.md` are absolute, so they survive on
  the PyPI project page.
- `SolveResult` now reports the service's own wall clock: `elapsed_ms` on
  the result (whatever the status) and `compile_ms` / `solve_ms` /
  `validate_ms` on every recorded attempt, for local and remote backends
  alike. These are independent of the vendor-reported `metadata.timing_us`
  and are the only result fields that vary between runs.
- `SolveResult.optimality_proven`: `true` only when an exhaustive backend
  enumerated every assignment, so rank 1 is the global optimum of the
  ranking score. The mirror of `infeasibility_proven`.
- `SolveAttempt.compiled_variables` and `compiled_interactions`: the actual
  size of the model each attempt ran (`CompiledProblem.num_interactions` is
  new too), as opposed to the estimate `validate` reports.
- `SolveResult.annealbridge_version`: the package version that produced the
  result, read through the new `annealbridge.version.package_version()`
  that the MCP server now shares.
- `annealbridge solve` prints `Elapsed:` in the header and `Optimality
  proven:` after a successful solve.
- The `simulated_annealing` backend samples its reads in shards of 25, up to
  `ANNEALBRIDGE_SA_WORKERS` of them concurrently (new setting; unset detects
  the CPUs available to the process). The shard layout and shard seeds depend
  on `num_reads` and `seed` only, so a result is identical for any worker
  count or machine — the setting changes wall time, never an answer. Measured
  on twelve cores: 256 variables × 1000 reads about 4× faster; on one core
  the per-shard overhead is 4–15 %. No new dependency: the sampler's C++ loop
  already releases the GIL and keeps its RNG thread-local.
- CI `package` job builds the sdist and wheel and installs the wheel — core
  and `[mcp]` — into clean virtual environments on Ubuntu and Windows, then
  runs the new `scripts/check_install.py` from outside the checkout through
  the real console scripts; the same probe reproduces the check locally
  (2026-09-11 install verification, gap 4).
- `Solution.sample_count`: how many rows of that attempt's raw solver output
  carried this business assignment, before deduplication. It is not a
  confidence measure — an exhaustive backend enumerates every business
  assignment once per combination of the slack and integer-encoding bits, so
  the count reflects the compiled model's internal variables rather than the
  solution.
- `SolveResult.infeasibility`: an `infeasible` result now says *why*. It
  carries the last attempt's `closest_candidate` — the candidate with the
  smallest total hard violation, ties going to the one seen first, with the
  validator's full per-constraint evaluations — and one
  `hard_violation_rates` entry per hard constraint, in problem order, giving
  how many of that attempt's deduplicated candidates the constraint rejected.
  Everything is recomputed from the original problem, never from solver
  energy, and the field stays `null` on every other status and when the
  attempt returned no samples at all. `annealbridge solve` prints the closest
  candidate and the rates after `Infeasibility proven:`.
- **Every output field now documents itself.** `SolveResult`,
  `ProblemValidationResult`, `BackendRecommendationResult` and
  `OptimizationCapabilities` — and every model nested in them — carry a
  `description` on each field, so the MCP `outputSchema` an agent receives
  explains what a field *means* instead of only its type: that `energy` is
  for debugging and never feeds feasibility, the objective or the ranking;
  that the `*_ms` timings are the service's own wall clock and unrelated to
  the vendor's `metadata.timing_us`; that `sampler_reported_feasible` is the
  vendor's claim and not a verdict; and what each of the seven `status`
  values means. The wording follows `docs/output-format.md`, and tests fail
  if any property in the four schemas loses its description. Input schemas
  were already documented; no field, default or serialized value changed.

### Changed

- **`SolveResult.metadata` is no longer `null` on the local backends.**
  `exact` and `simulated_annealing` now report a `SolverExecutionMetadata`
  like every other backend: `backend`, `remote: false`, the `model_type` the
  service stamps, and — on `simulated_annealing` — `num_reads_requested`,
  the reads asked of the sampler (the whole request, not a shard). A local
  run has no vendor side, so `timing_us` is empty and `solver_id`,
  `effective_time_limit_seconds`, `sampler_reported_feasible` and the two
  QPU fields stay `null`. A consumer that read `metadata is null` as "this
  ran locally" must read `metadata.remote` instead. `metadata` is still
  `null` whenever no attempt completed — the service invents nothing.
- **Seeded `simulated_annealing` results differ from 0.1.0 when
  `num_reads > 25`.** Reads beyond one shard are sampled under seeds derived
  from the request seed (`numpy.random.SeedSequence`), so the sample set for a
  given seed is a different — equally reproducible — draw than before. A
  request of at most 25 reads passes the seed straight through and returns
  exactly what it did. The reproducibility contract is now explicit: the
  result depends on `(problem, num_reads, num_sweeps, seed)` and on the
  `dwave-samplers` / `numpy` versions, and on nothing else. A seed outside
  the sampler's `0 ≤ seed < 2³¹` is a `solver_error` for any `num_reads`, as
  the single-call path already reported it.
- Soft constraints are now scored from their **exact** residual: the
  feasibility tolerance that decides `satisfied` no longer zeroes
  `violation_amount` / `weighted_penalty` for a soft constraint, and
  `soft_violation_score` sums `weight × residual²` over every soft constraint.
  This is what the BQM and CQM compilers already charge for, so the ranking
  can no longer prefer an assignment the solver was paying to avoid (a
  residual inside the tolerance under a huge weight). `satisfied`,
  `soft_violations` and every hard-constraint field are unchanged.
- A hard inequality whose minimal left-hand side overshoots the right-hand
  side by less than the feasibility tolerance (only reachable at magnitude
  ≥ 1e12) now compiles with zero slack bits instead of escaping as an
  uncaught `ValueError` from `validate_problem_full()` /
  `OptimizationService.solve()`. Constraints outside the tolerance are still
  rejected as `TRIVIALLY_INFEASIBLE`.
- `ANNEALBRIDGE_HTTP_HOST` must be a non-empty value without whitespace and
  `ANNEALBRIDGE_HTTP_PORT` must be in `1–65535`; invalid values are a
  `SettingsError` (exit code 2) instead of an empty host silently binding
  every interface or an out-of-range port raising at socket bind. The
  `annealbridge-mcp --host` / `--port` overrides obey the same rule.
- Removed the `Typing :: Typed` trove classifier. The wheel ships no
  `py.typed` and the project runs no type checker yet, so the classifier
  promised more than the package delivers; it will return together with
  `py.typed` once a type check is part of CI.
- Documentation: the README quick start now solves a problem file the reader
  saves from the page instead of `examples/knapsack.json`, which the wheel
  does not ship; every `examples/` path in the docs is marked as a repository
  checkout path (2026-09-11 install verification, gap 2).

### Fixed

- `annealbridge-mcp` on a core-only install (no `[mcp]` extra) now prints a
  one-line install hint on stderr and exits with code 2 instead of crashing
  with `ModuleNotFoundError: No module named 'mcp'`; the console script now
  enters through `annealbridge.interfaces.mcp_entrypoint`, which imports
  nothing from `mcp` at module level.
  `python -m annealbridge.interfaces.mcp.server` is unchanged.
- CQM compilation now refuses a model whose objective or native constraint
  carries a non-finite bias (a soft weight × coefficient product that
  overflowed) with `COMPILATION_FAILED`, matching the BQM path; no backend
  is called with such a model.
- A `PENALTY_OVERFLOW` failure after at least one completed attempt keeps
  that attempt's solver metadata (solver id, timing, usage), as the other
  failure paths already did.
- Remote backends (`fujitsu_da`, `dwave_qpu`, `leap_hybrid_bqm`,
  `leap_hybrid_cqm`) declare their credentials to the shared redaction in
  their own constructor, so a directly constructed backend masks its key in
  error messages even when no `SolverRegistry` was built.
- The Ocean config-file token cache is keyed by the `DWAVE_API_TOKEN` value
  too, so unsetting the environment token after it was cached no longer
  leaves the config-file token unmasked.
- `LazySampler` closes an Ocean sampler it stops caching (credential
  rotation or `REMOTE_AUTH_FAILED` invalidation), best effort and outside
  its lock, instead of leaking the underlying client's threads and session
  in a long-running MCP server.
- Documentation: the `SolveAttempt` table now says that `unique_samples` and
  `feasible_samples` are both counted **after** deduplication, and that
  fewer entries in `solutions` than `feasible_samples` means the list was
  truncated to `solver.top_k`. The previous wording ("how many satisfied
  every hard constraint") read as a count of raw solver rows.

[Unreleased]: https://github.com/TheTsungYing/AnnealBridge/compare/v0.7.0...HEAD
[0.7.0]: https://github.com/TheTsungYing/AnnealBridge/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/TheTsungYing/AnnealBridge/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/TheTsungYing/AnnealBridge/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/TheTsungYing/AnnealBridge/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/TheTsungYing/AnnealBridge/compare/v0.2.1...v0.3.0
[0.2.1]: https://github.com/TheTsungYing/AnnealBridge/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/TheTsungYing/AnnealBridge/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/TheTsungYing/AnnealBridge/releases/tag/v0.1.0
