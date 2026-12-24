[← Back to README](../README.md) · [Documentation index](README.md)

# Errors and Warnings

This page is the complete catalog of the codes AnnealBridge can return: the
error codes that appear in `SolveResult.errors`, the warning codes that appear
in `SolveResult.warnings` and `ProblemValidationResult.warnings`, the reason
codes the backend recommender attaches to each ranked backend, and the exit
codes the CLI uses.

Domain failures are **returned, never raised**. A caller that gets a result
back always gets a `status` plus a structured explanation; nothing is left to a
stack trace. The one exception is not a failure but a request: a solve its
caller cancelled gets no result at all (see [Cancellation](#cancellation)).

## The SolveError structure

Errors and warnings share one shape.

| Field | Type | Meaning |
| --- | --- | --- |
| `code` | string | A stable code from this page. Codes are a vocabulary an agent can learn: the wording of a message may change, the code does not. |
| `path` | string \| null | JSON path into the submitted problem, e.g. `constraints[0].weight`, `variables[2]`, `cardinality_constraints[1].variables[0]`, `solver.num_reads`. For a version `1.3` document it points into the template that generated the entry, e.g. `constraint_templates[1].terms[0].variable` (see [Templates](problem-format.md#errors-point-at-the-template)). `null` when the failure is not attributable to one field. |
| `message` | string | What went wrong, with the concrete values involved. |
| `retryable` | boolean | Whether the identical request may succeed later with no change to the problem or the configuration. Always `false` for a warning. |
| `recommended_action` | string \| null | Fixed categorical guidance for this code. The text is the same for every occurrence and **never contains configuration values** — no limits, no hostnames, no credentials. |

Validation collects **all** errors in one pass, so a caller sees every problem
with the document at once rather than fixing them one round-trip at a time.
The one exception is the boundary between the two layers: a document that does
not fit the schema is reported with every schema error at once, and its
semantic errors follow once it does — see [Schema errors](#schema-errors).

## Errors by status

`SolveResult.status` tells a caller what kind of failure it is; the code says
which one. The table headings below group each code under the status it is
reported with.

### `invalid_problem` — the submitted document is wrong

No backend is invoked and no quota is spent. Fix the document and resubmit.

The first three codes are schema errors: the document does not fit the problem
schema, so it never became a problem the validator could check (see
[Schema errors](#schema-errors)). Their recommended action is quoted in full.

| Code | What it means | Recommended action (summary) |
| --- | --- | --- |
| `UNKNOWN_FIELD` | The document carries a field the problem schema does not declare, at any level. Unknown fields are refused, never dropped: an invented field could otherwise silently change the problem. | The field is not part of the problem schema and unknown fields are never ignored; remove it, or use the field the schema declares for that purpose. Read the schema before inventing a field: get_optimization_capabilities with include_schema true, the annealbridge://schema resource, or annealbridge export-schema. |
| `MISSING_FIELD` | A field the problem schema requires is absent, for example `objective` or a variable's `name`. A missing top-level `constraints` says to write `"constraints": []` when the problem has none. | A field the problem schema requires is absent; add it at the reported path (the schema lists every required field: get_optimization_capabilities with include_schema true, the annealbridge://schema resource, or annealbridge export-schema). |
| `INVALID_FIELD_VALUE` | A value has the wrong type or is not one of the allowed values — a string or a boolean in a numeric field, an operator outside `==` / `<=` / `>=`, an unknown backend name — or the problem itself is not a JSON object (then `path` is `null`). For the operators `<`, `>`, `!=` and `=` the message adds a fixed rewrite hint: `<` becomes `<= n - 1`, `>` becomes `>= n + 1`, `!=` has no single-constraint form, `=` becomes `==` (see [Schema errors](#schema-errors)). | The value at the reported path has the wrong type or is not one of the allowed values, as the message describes; replace it with a value of the type the problem schema declares (numbers as JSON numbers, not strings or booleans; an operator as one of the listed symbols). |
| `NO_VARIABLES` | The problem declares no variables, so there is nothing to optimize. | Declare at least one variable. |
| `UNKNOWN_VARIABLE` | A term, or a cardinality constraint's `variables` list, references a variable that is not declared. | Add the variable, or correct the name in the term. |
| `DUPLICATE_VARIABLE` | The same variable name is declared more than once. | Remove the duplicate declarations. |
| `RESERVED_VARIABLE_NAME` | A variable name starts with `__`, reserved for compiler-internal slack and encoding bits. | Rename it to a name that does not start with a double underscore. |
| `DUPLICATE_CONSTRAINT_ID` | Two or more constraints share the same `id`; `constraints` and `cardinality_constraints` share one namespace. | Give every constraint a unique id so results trace back to it. |
| `SELF_QUADRATIC_TERM` | A quadratic term multiplies a binary variable by itself, where `x·x = x`. | Express it as a linear term on that variable. (Legal for an integer variable.) |
| `NON_FINITE_COEFFICIENT` | A coefficient, `rhs`, `constant` or `weight` is NaN or infinite. | Replace it with a finite numeric value. |
| `EMPTY_CONSTRAINT` | A constraint has no terms, or a cardinality constraint lists no `variables`, and constrains nothing. | Add at least one term, or remove the constraint. |
| `CARDINALITY_VARIABLE_NOT_BINARY` | A cardinality constraint lists an integer variable in `variables` (path `cardinality_constraints[i].variables[j]`); it can only count chosen binary variables. | A cardinality constraint counts chosen binary variables only; list binary variables, or express a sum of integer variables as a linear constraint in constraints. |
| `DUPLICATE_CARDINALITY_VARIABLE` | A cardinality constraint lists the same variable more than once; the path names each repeat (`cardinality_constraints[i].variables[j]`). Each listed variable counts once, so a repeat would be meaningless or a mistake. | Remove the repeated name; if the variable should count more than once, write a linear constraint in constraints with that coefficient instead. |
| `NON_INTEGER_INEQUALITY` | A `<=` / `>=` constraint has non-integer coefficients or `rhs`, but slack encoding needs integers. Reported once per constraint, at `constraints[i]`; the message lists the non-integer values. When a common multiplier of at most 1,000,000 makes every value an integer, the message gives that multiplier and the resulting coefficients (in terms order) and rhs; for a soft constraint it adds that the weight must be divided by the square of the multiplier, and for a hard constraint whose coefficients are already integers it adds that rounding the rhs (down for `<=`, up for `>=`) gives the same constraint. When no such multiplier exists, or the scaled constraint would exceed the 2^53 magnitude limit, the message says that no rewrite is suggested. The server never rewrites the constraint itself. | Scale coefficients and rhs by a common multiplier, or restate it as an equality. |
| `HARD_CONSTRAINT_HAS_WEIGHT` | A hard constraint carries a `weight`, but the server decides the hard penalty. | Remove the weight, or make the constraint soft if it is only a preference. |
| `SOFT_CONSTRAINT_MISSING_WEIGHT` | A soft constraint has no positive `weight`, so its violation cost is undefined. | Supply a positive weight in objective units, or make the constraint hard. |
| `INVALID_SOLVER_PREFERENCE` | A solver preference is outside its allowed range. | Correct the value, or omit it to use the default. Every numeric preference must be finite and `> 0`; a retry count may also be `0`. A `solver.seed` must lie within the `seed_min`–`seed_max` range the selected backend declares in its capabilities — each sampler has its own rule, so the range differs per backend (`simulated_annealing`: `0`–`2147483647`; `tabu` and `simulated_bifurcation`: `0`–`4294967295`); a backend that does not support seeding raises the `SEED_IGNORED` warning for any seed instead. |
| `WALL_CLOCK_LIMIT_UNSUPPORTED` | `solver.wall_clock_limit_seconds` is set, but the selected backend's capabilities do not declare `supports_interrupt`: it cannot stop part-way through a solve (`exact` and the four remote backends). Refused rather than ignored, so a limit is never silently exceeded; `validate` reports it too, and `recommend` lists it as blocking that backend. | Remove the field, or choose a backend that declares `supports_interrupt`. A remote backend's own time budget is `time_limit_seconds` in its option block — a run time the vendor spends in full, not a ceiling. |
| `TRIVIALLY_INFEASIBLE` | A hard constraint cannot be satisfied by any assignment within the variables' bounds — for a cardinality constraint over *n* variables, by no count from 0 to *n* (`"==", 5` over three variables). | Correct the rhs, operator or coefficients, or make the constraint soft. |
| `INTEGER_BOUNDS_MISSING` | An integer variable is missing `lower_bound` or `upper_bound`. | Add both bounds, or make the variable binary. |
| `INTEGER_BOUNDS_INVALID` | `upper_bound` is not greater than `lower_bound`. | Equal bounds are a constant — fold it into the objective and constraints instead. |
| `BOUNDS_ON_BINARY` | A binary variable carries bounds. | Remove the bounds, or set `type` to `integer`. |
| `INTEGER_RANGE_TOO_LARGE` | An integer bound lies outside ±(2³¹ − 1). | Tighten the bounds or rescale the variable's unit. |
| `INTEGER_REQUIRES_VERSION_1_1` | The problem uses integer variables but its `version` is `"1.0"`, declared or by default. | Set `version` to `"1.1"`. |
| `FEATURE_REQUIRES_NEWER_VERSION` | The problem uses a field its `version` does not have (path `version`): a non-empty `cardinality_constraints` needs `"1.2"` or later, and a non-empty template field — `index_sets`, `parameters`, `variable_families`, `objective.linear_term_templates`, `objective.quadratic_term_templates`, `constraint_templates`, `cardinality_constraint_templates` — needs `"1.3"`. The message names the version needed and, for templates, every template field used, in that order (`index_sets and variable_families require version "1.3" or later, but version is '1.2'`). It adds that `version` defaults to `"1.0"` when it was left out; for the cardinality case in a `1.0` document with integer variables, that the newer version allows those too (`INTEGER_REQUIRES_VERSION_1_1` is still reported beside it); and for the template case, that `"1.3"` also allows cardinality constraints below `1.2` and integer variables or families in `1.0`. The template case is found while expanding, so the document's other template errors are reported beside it. | Raise the problem's version to the one the message names, or to any newer version listed in schema_versions; every newer version still accepts the older syntax. |
| `TEMPLATE_REFERENCE_INVALID` | A template string or name does not follow the [template grammar](problem-format.md#the-grammar): a name that is not an identifier, too long or the reserved word `in`; more than eight `for_each` items, `where` conditions or `indices`; a syntax error; an unknown family, parameter, index set or index; the wrong number of indices, or an index over the wrong set; a shift on a set without order or inside a `where`; a condition comparing an index with a number, or indices of different sets; a literal element; a number written as a string; or an index that is bound but used by no reference. The path is the field holding the string (`…variable2`, `…for_each[1]`, `…where[0]`) and the message says what was expected. | Rewrite the named field in the template grammar: names are identifiers, a for_each item is "index in set", a reference names a declared family or parameter with one bound index per declared index set (a shift such as p+k only on a linear or cyclic set), and a where condition compares two operands. The message says what was expected. |
| `INDEX_SET_INVALID` | An index set is empty, lists an element twice, mixes strings and integers, has a string element that is too long or uses a character outside `A–Z a–z 0–9 _ . -`, or an integer element outside ±(2³¹ − 1). Path `index_sets[s].elements[k]` (or `.elements` when empty). | List each element once, all strings or all integers; strings use letters, digits, underscore, dot and hyphen only. |
| `PARAMETER_TABLE_INVALID` | A parameter row's `key` has the wrong length, an element that is not in the corresponding index set (or of the other type), or repeats an earlier key; a `value` or `default` is not finite; or a parameter used as a cardinality template's `rhs` holds a value that is not a whole number within ±(2³¹ − 1). Path `parameters[p].values[r].key[d]`, `.key`, `.value` or `parameters[p].default`. | Give one row per combination, with a key listing one element of each index set in the parameter's indices, and a finite value; a parameter used as a cardinality rhs needs whole-number values. |
| `PARAMETER_VALUE_MISSING` | A template used a parameter at a key that has no row, and the parameter has no `default`. Used means: in a `where` condition that was evaluated, or in the `coefficient`, `rhs` or `weight` of an entry that was generated. The path is the field that used it and the message names the parameter and the key. | Add a row for the combination the message names, give the parameter a default, or exclude the combination with a where condition. |
| `DUPLICATE_TEMPLATE_NAME` | Two index sets, parameters or families share a name; a family has the name of an explicit variable; two constraint templates share an `id`, or one has the `id` of an explicit constraint; or an index is bound twice in one scope, or has the name of an index set, parameter or family. | Rename one of the two: index sets, parameters and variable families share one namespace, a family may not take an explicit variable's name, template ids share the constraint id namespace, and an index name must differ from every declared name and from the other indices in scope. |
| `INEQUALITY_MAGNITUDE_TOO_LARGE` | An inequality's coefficients times its variables' bounds exceed 2⁵³, so the slack range cannot be computed exactly. | Rescale the unit of the coefficients or the variables, or tighten the bounds. |
| `COEFFICIENT_MAGNITUDE_TOO_LARGE` | Every number is finite, but the magnitudes add up beyond the floating-point range. Two cases: the sum of the objective's coefficient magnitudes over the variables' ranges is not finite (for example two coefficients of `1e308`), so objective values cannot be compared — raised on every path, by `validate_problem` too, with `path` `objective`; or, on the BQM path only, the objective's range plus the bound on the soft constraints' total penalty is not finite, so no hard penalty can be derived and the model cannot be scaled — `path` `constraints`. `recommend` answers `valid: false` for the first case and lists the BQM-path backends as blocked for the second. | Rescale the unit of the objective, the soft weights or the coefficients so that their magnitudes stay well inside the floating-point range. |
| `COMPILATION_FAILED` | The problem passed validation but could not be compiled; no backend was invoked. | Fix the problem as the message describes, and report the case if the problem looks legitimate — it would indicate a validator/compiler mismatch. |

For a version `1.3` document with [templates](problem-format.md#templates-version-13)
the codes above keep their meaning. The template expander reports some of them
itself, once per template, with a path into the template:
`RESERVED_VARIABLE_NAME` for a family name starting with `__`;
`BOUNDS_ON_BINARY`, `INTEGER_BOUNDS_MISSING`, `INTEGER_BOUNDS_INVALID` and
`INTEGER_RANGE_TOO_LARGE` for a family's type and bounds;
`UNKNOWN_VARIABLE` for a bare name that is no explicit variable;
`CARDINALITY_VARIABLE_NOT_BINARY` for a cardinality member over an integer
family or variable; `SELF_QUADRATIC_TERM` for `variable1` and `variable2`
written as the same reference on a binary family; `HARD_CONSTRAINT_HAS_WEIGHT`,
`SOFT_CONSTRAINT_MISSING_WEIGHT` and `NON_INTEGER_INEQUALITY` for a template's
literal `weight`, coefficients and `rhs` (`NON_INTEGER_INEQUALITY` once for
each non-integer literal, at `constraint_templates[t].rhs` or
`constraint_templates[t].terms[m].coefficient`, without a suggested
multiplier). Everything else is found by the
ordinary validator on the expanded problem, and an error on a generated entry
is mapped back to its template, its message ending with
` (generated by <template path>)`; at most twenty such errors are listed per
template, the rest counted in the last one's message. A non-integer value
taken from a parameter therefore gives one `NON_INTEGER_INEQUALITY` per
generated constraint, at `constraint_templates[t]`, with the rewrite
suggestion described above.

### `backend_unavailable` — the requested backend cannot run

There is never a silent fallback to another backend.

| Code | What it means | Recommended action (summary) |
| --- | --- | --- |
| `UNKNOWN_BACKEND` | The backend name is not registered. | Use one of the backends listed by the capabilities tool. |
| `BACKEND_NOT_INSTALLED` | The backend's optional dependency is missing. | Install the corresponding extra (e.g. `dwave-system`), or choose a local backend. |
| `REMOTE_DISABLED` | Remote solving is off by server policy. | Ask the operator to enable remote backends, or use `simulated_annealing`, `tabu` or `exact`. |
| `REMOTE_CREDENTIALS_MISSING` | The remote solver's credentials are not configured on the server. | Ask the operator to configure them, or use a local backend. |
| `BACKEND_DISABLED_BY_POLICY` | The backend is not in the server's enabled-backends list. | Choose an enabled backend, or ask the operator to enable it. |
| `BACKEND_UNAVAILABLE` | The backend reported itself unavailable with no more specific reason. | See the message, or choose another backend. |

### `resource_limit_exceeded` — a ceiling was hit

Over-limit values are **refused, never silently clamped**, and the refusal
happens before any vendor call, so no quota is consumed. The ceilings come from
`ANNEALBRIDGE_*` settings — see [Configuration](configuration.md).

| Code | What it means | Recommended action (summary) |
| --- | --- | --- |
| `EXACT_VARIABLE_LIMIT` | The compiled problem has more variables than the exhaustive backend's limit; `solve` and `recommend` report it in the same wording. | Reduce the problem size, or use `simulated_annealing` or `tabu`. |
| `SB_VARIABLE_LIMIT` | The compiled problem has more variables than the `simulated_bifurcation` backend's dense-matrix limit (`ANNEALBRIDGE_SB_MAX_VARIABLES`), which sizes the `N × N` coupling matrix it would have to allocate. | Reduce the problem size, or use `simulated_annealing` or `tabu`. |
| `QPU_READS_LIMIT` | `num_reads` exceeds the server's QPU limit. | Lower `num_reads`. |
| `QPU_ANNEALING_TIME_LIMIT` | `annealing_time_us` exceeds the server's limit. | Lower it, or omit it to use the QPU default. |
| `REMOTE_TIME_LIMIT` | `time_limit_seconds` exceeds the server's limit for remote solving. | Lower it, or omit it to use the backend's default. |
| `LOCAL_READS_LIMIT` | `num_reads` exceeds the server's limit for local sampling. | Lower `num_reads`. |
| `SWEEPS_LIMIT` | `num_sweeps` exceeds the server's limit for local sampling. | Lower `num_sweeps`. |
| `RETRY_LIMIT` | `max_retries` exceeds the retry limit for this backend. Remote retries are bounded more tightly because each one is a billed submission. | Lower `max_retries`. |
| `TOP_K_LIMIT` | `top_k` exceeds the server's limit on returned solutions. | Lower `top_k`. |
| `POSTPROCESS_LIMIT` | Post-processing was asked for and would exceed a server ceiling: `postprocess_candidates` is above `ANNEALBRIDGE_MAX_POSTPROCESS_CANDIDATES`, or, with `"postprocess": "repair_local_search"`, setting post-processing up plus a single scan of the moves around one assignment (see [Post-processing](problem-format.md#post-processing)) already exceeds `ANNEALBRIDGE_MAX_POSTPROCESS_EVALUATIONS`. Refused by `solve` before the backend is called and listed as blocking by `recommend`; never raised while post-processing is off or on an exhaustive backend. Under the default `"auto"` only a `postprocess_candidates` raised above its ceiling is refused; whatever else does not fit is skipped with `POSTPROCESS_SKIPPED`. | Lower `postprocess_candidates`, set `postprocess` to `"none"`, or reduce the problem. |
| `PENALTY_OVERFLOW` | The hard penalty left the floating-point range before a feasible solution was found, so the retry ladder stopped. The same code is returned when the overflow happens before the first attempt — the initial penalty is already infinite because `penalty_multiplier` is too large, or the initial penalty is finite but multiplying it by the hard constraints' coefficients yields a non-finite bias in the compiled model; no backend is called and `attempts` is empty. Coefficients whose own magnitudes add up beyond the range are `COEFFICIENT_MAGNITUDE_TOO_LARGE` (`invalid_problem`) instead. | Lower `penalty_multiplier` or `max_retries`, or rescale the problem's coefficients. |
| `TEMPLATE_EXPANSION_LIMIT` | Expanding a version `1.3` document's templates would exceed `ANNEALBRIDGE_MAX_TEMPLATE_BINDINGS`: either the bindings the templates would iterate, counted before anything is generated, or the work while generating, which also counts every pair of terms or members in a generated constraint (see [Size ceiling](problem-format.md#size-ceiling-and-concurrency)). The one error reported, at the template being expanded; nothing is generated or kept. `resource_limit_exceeded` from `solve`; `validate` and `recommend` answer `valid: false` with it. | Shrink the index sets or split the problem: templates are expanded in full or not at all, and the server's ceiling is max_template_bindings in the capabilities limits. |
| `CONCURRENCY_LIMIT` | Too many solves are running concurrently on this server — or, for a document with templates, too many are being expanded and validated at once (`Too many concurrent template expansions`), which `validate` and `recommend` report as `valid: false`. **Retryable.** | Retry after the current solves finish. |

### `configuration_error` — the server is misconfigured

The problem is fine; the operator has to act.

| Code | What it means | Recommended action (summary) |
| --- | --- | --- |
| `BACKEND_CONFIG_INVALID` | The backend's configuration is present but invalid (for example `FUJITSU_DA_URL` not using `https://`, or a vendor rejecting the request headers). | Fix or remove it on the server, or use a local backend. |
| `DWAVE_CONFIG_INVALID` | The D-Wave configuration cannot be parsed, or a value such as region, endpoint, profile, timeout or solver selection is rejected. | Fix or remove the config on the server, or use a local backend. |
| `NO_COMPILER_FOR_MODEL_TYPE` | The server has no compiler for any model type this backend accepts. | Report it — it is a server configuration error — or choose another backend. |

### `solver_error` — the backend failed while executing

| Code | What it means | Recommended action (summary) |
| --- | --- | --- |
| `SOLVER_ERROR` | The solver failed during execution, with no more specific mapping. | Check the message, adjust the problem or solver options, or try another backend. |
| `EMBEDDING_FAILED` | Minor-embedding onto the QPU topology failed. | Reduce variables/constraints, or use `leap_hybrid_bqm`, `simulated_annealing` or `tabu`. |
| `REMOTE_AUTH_FAILED` | The vendor rejected the configured credentials (HTTP 401/403). | Verify the remote solver's credentials on the server, or use a local backend. |
| `REMOTE_TIMEOUT` | The remote solve timed out. **Retryable.** | Retry later, reduce the problem size, or use a local backend. |
| `REMOTE_SOLVER_ERROR` | The vendor reported an error (the fallback for HTTP 400 / 413 / 5xx). **Retryable.** | Retry later, or use a local backend such as `simulated_annealing` or `tabu`. |
| `REMOTE_QUOTA_EXCEEDED` | The vendor's usage quota for this billing period is exhausted. | Wait for the next period, or use a local backend. |
| `REMOTE_BUSY` | The vendor has too many pending jobs for this account (HTTP 429). **Retryable.** | Retry later, or delete finished job results on the vendor portal. |

### Retryable codes

`retryable: true` means the identical request may succeed later without any
change to the problem or the server's configuration. Exactly four codes carry
it:

```text
CONCURRENCY_LIMIT   REMOTE_TIMEOUT   REMOTE_SOLVER_ERROR   REMOTE_BUSY
```

Every other error is deterministic: resubmitting it unchanged will fail the
same way. No warning is ever retryable.

### Cancellation

Cancelling a solve adds no code. A cancelled solve returns no `SolveResult`
at all: an MCP client that cancels `solve_optimization` gets no response to
that request, and a library caller of `OptimizationService.solve(problem,
cancel=token)` gets the `SolveCancelled` exception — deliberately not an
`OptimizerError`, because it is not a domain failure. A request that fails
before its attempts begin (an invalid problem, an unavailable backend, a full
server) returns its result as usual even with a cancelled token. See
[MCP](mcp.md#cancellation) and [Architecture](architecture.md#library-use-without-the-interfaces).

## Schema errors

Before the validator can check a problem, the submitted document has to parse
into the problem model. A document that does not — a field the schema does not
declare, a missing required field, a value of the wrong type or outside the
allowed values, or a problem that is not a JSON object at all — is reported
with the three schema codes `UNKNOWN_FIELD`, `MISSING_FIELD` and
`INVALID_FIELD_VALUE`. The CLI and the MCP server parse the document the same
way, so they report the same codes for the same document.

- **All at once.** Every schema error in the document is listed in one
  answer, each with its own `path` in the validator's notation
  (`constraints[0].terms[1].coefficient`); the path is `null` only when the
  problem itself is not an object. The name of an undeclared field that is
  not a plain identifier is written as a JSON string in brackets
  (`solver[""]`, `["a.b"]`), so it cannot pose as further path segments.
- **Schema before semantics.** Schema errors and semantic errors are never
  reported together: until the document fits the schema there is no problem
  for the validator to check. Fix the schema errors and resubmit; a semantic
  error such as `UNKNOWN_VARIABLE` then shows up on the next call.
- **No input values.** Unlike most messages on this page, a schema error's
  message is only a short description of what was expected
  (`coefficient must be a number, not a string`,
  `Input should be '==', '<=' or '>='`). It never echoes the submitted value
  and never links to external documentation, since a document can carry
  anything a user typed.
- **Operator hints.** An `operator` of `<`, `>`, `!=` or `=` — in a
  constraint, a cardinality constraint or either template — is still an
  `INVALID_FIELD_VALUE` whose message opens with
  `Input should be '==', '<=' or '>='`, followed by a fixed hint chosen by the
  symbol (the hint is fixed text, so the submitted value is still not
  echoed):
  - `<`: there is no strict `<`; every variable takes integer values and an
    inequality needs integer coefficients and rhs, so `lhs < n` is the same
    as `lhs <= n - 1` (`< 10` becomes `<= 9`).
  - `>`: likewise, `lhs > n` is the same as `lhs >= n + 1` (`> 3` becomes
    `>= 4`).
  - `!=`: there is no direct form; `lhs != n` means `lhs <= n - 1` or
    `lhs >= n + 1`, an either-or one linear constraint cannot express. Model
    it with an extra binary variable that selects the side, or restate the
    requirement.
  - `=`: write equality as `==`.

  Any other value outside the three symbols gets the plain
  `Input should be '==', '<=' or '>='`. In full, the message for `<` reads:

  ```text
  Input should be '==', '<=' or '>='; there is no strict '<': every variable takes integer values and an inequality needs integer coefficients and rhs, so lhs < n is the same as lhs <= n - 1 (for example, < 10 becomes <= 9)
  ```
- **Missing `constraints`.** A missing field is reported as
  `Field required`; for the top-level `constraints` the message adds
  `; write "constraints": [] when the problem has none`. The field stays
  required even when a problem has no constraints.

Over MCP, `validate_optimization_problem`, `recommend_backend` and
`solve_optimization` return schema errors as a structured result, not as a
tool error: `solve_optimization` answers `status: "invalid_problem"` with no
backend, no solutions and the first error's text as `message`, exactly the
shape of any other `invalid_problem` result; the other two answer
`valid: false` with the errors and nothing estimated or ranked. An invented
`objective.cubic_terms` block, for example, comes back as this entry of
`errors`:

```json
{
  "code": "UNKNOWN_FIELD",
  "path": "objective.cubic_terms",
  "message": "unknown field, not in the problem schema",
  "retryable": false,
  "recommended_action": "The field is not part of the problem schema and unknown fields are never ignored; remove it, or use the field the schema declares for that purpose. Read the schema before inventing a field: get_optimization_capabilities with include_schema true, the annealbridge://schema resource, or annealbridge export-schema."
}
```

Three kinds of call are tool errors (`isError: true`) rather than structured
results. Two are refused by the MCP SDK before the tool runs: a call that
carries no `problem` argument at all, and an argument whose type cannot be
converted to the declared one. The third is refused by the server: a call that
carries an argument the tool does not declare (`"backend": "exact"` beside
`problem`, for example). The message names the argument and, when it is a field
of the problem document, where it belongs (`problem.solver.backend`); it is
never ignored.

On the CLI, `solve`, `validate` and `recommend` exit `2` and print the schema
errors to stderr in the same `[CODE] path: message` layout as every other error
block, each followed by its recommended action:

```console
$ annealbridge validate broken.json
Error: 'broken.json' is not a valid optimization problem.

Schema errors (3):
  [MISSING_FIELD] objective: Field required
    recommended action: A field the problem schema requires is absent; add it at the reported path (...)
  [INVALID_FIELD_VALUE] constraints[0].operator: Input should be '==', '<=' or '>='
    recommended action: The value at the reported path has the wrong type or is not one of the allowed values, ...
  [UNKNOWN_FIELD] foo: unknown field, not in the problem schema
    recommended action: The field is not part of the problem schema and unknown fields are never ignored; ...
```

With `--json` they print the same errors as their own result model on stdout
instead — the result the MCP tool returns for the same document — and nothing
on stderr, still with exit `2` (see [Exit codes](cli.md#exit-codes)).

## Warning codes

Warnings never block. They appear in `ProblemValidationResult.warnings` and in
`SolveResult.warnings`, use the same [SolveError](output-format.md#solveerror)
structure, and always carry `retryable: false`. `valid` is decided by errors
alone. `validate` and `solve` run the same advisory pass for the same backend,
so a solve result carries exactly the warnings a validate call would have
given — whatever its `status`, except `invalid_problem` — followed by the
five warnings only a run can raise, `REMOTE_RETRIES_DISABLED`,
`POSTPROCESS_LIMIT_REACHED`, `POSTPROCESS_RECOMMENDED`,
`POSTPROCESS_SKIPPED` and
`WALL_CLOCK_LIMIT_REACHED`. The two advisories
`validate` alone reports, `UNKNOWN_BACKEND` and `NO_COMPILER_FOR_MODEL_TYPE`,
are errors on `solve`.

Warnings are only produced for a problem with no errors — an erroneous problem
has to be fixed first anyway, and the no-error gate is what makes the size
estimates well-defined. The backend-dependent ones (`EXACT_*`, `DENSE_FOR_QPU`,
`SEED_IGNORED`, `PARAMETER_IGNORED`) additionally require a backend to be
known. For a document with templates the expansion's own warnings come
first, and a warning the validator raises on generated entries is reported
once per code and template path, its message ending with how many generated
entries it applies to; `recommend` carries them in every backend's
`warnings`.

| Code | When it is raised |
| --- | --- |
| `SOFT_WEIGHT_SMALL` | A soft constraint's weight is tiny compared with the objective's scale, so it will barely influence solutions. |
| `LARGE_SLACK_RANGE` | An inequality needs many slack bits on a BQM backend, enlarging the compiled model. Never raised for a hard cardinality at-most-one, which needs none. |
| `EXACT_NEAR_LIMIT` | The estimated compiled size is close to the exhaustive backend's variable limit; expect noticeable run time and memory. |
| `EXACT_OVER_LIMIT` | The estimated compiled size already exceeds the exhaustive backend's limit; a solve would be refused with `EXACT_VARIABLE_LIMIT`. |
| `DENSE_FOR_QPU` | The problem is likely too dense or too large to minor-embed on a backend that requires embedding. |
| `SEED_IGNORED` | `solver.seed` was given but the selected backend does not support seeding. |
| `PARAMETER_IGNORED` | A preference has no effect on the selected backend or model path — for example `num_sweeps` on a backend that takes no sweeps, `penalty_multiplier` or `max_retries` on the CQM path, `max_retries` on an exhaustive backend such as `exact` (a retry can never surface new samples), `"postprocess": "repair_local_search"` on an exhaustive backend (it already returns every assignment), `postprocess_candidates` when post-processing does not run, or an option block belonging to a different backend. Only non-default values raise it. |
| `DUPLICATE_TERM_MERGED` | The objective repeats a term; the compiler sums the duplicates rather than rejecting them. |
| `REDUNDANT_CONSTRAINT` | An inequality is always satisfied over the declared bounds and adds nothing to the model. For a cardinality constraint the message speaks in counts (`counts 3 variables, so between 0 and 3 are chosen, and requires <= 3, which always holds`). |
| `CARDINALITY_FORM_AVAILABLE` | Version `1.2` or later, BQM backend only: a hard linear constraint in `constraints` is an at-most-one that could be declared in `cardinality_constraints` — operator `"<="`, `rhs` 1, every coefficient exactly 1, two or more distinct binary variables. Declared there it compiles without a slack variable; as written it keeps its slack encoding, and nothing is changed for you. `path` names the constraint (`constraints[i]`). Never raised for a `1.0` or `1.1` document or on the CQM path. How much the slack-free form helps depends on the backend; see the `simulated_bifurcation` caveat in [Limitations](limitations.md). Recommended action: *Declare this constraint in cardinality_constraints with operator "<=" and rhs one to let a BQM backend encode it without a slack variable; the meaning is unchanged.* |
| `FRACTIONAL_HARD_EQUALITY` | BQM path only, for a backend that is not exhaustive (or when no backend is known): a hard equality in `constraints` has a non-integer coefficient or `rhs` such that the common spacing of its coefficients and `rhs` — their greatest common divisor taken as exact rationals — is below 1, so the constraint can be violated by less than one unit. The hard penalty is derived for violations of at least one unit, so it may be too weak to rule out such a violation: a heuristic backend can then return no feasible sample and the solve ends `infeasible`. Advisory only; the compiled model is unchanged. `path` names the constraint (`constraints[i]`), or the constraint template that generated it. Never raised on the CQM path, for an exhaustive backend such as `exact`, for a soft equality, an inequality or a cardinality constraint, or when every coefficient and the `rhs` are integers or their common spacing is at least 1 (as in `2.5x + 2.5y == 5`). Recommended action: *Multiply both sides of the equality by a common factor so that every coefficient and the rhs become integers; the meaning is unchanged. Alternatively use a backend that takes hard constraints natively (model type cqm).* |
| `LARGE_INTEGER_RANGE` | An integer variable needs more than 10 encoding bits on a BQM backend. |
| `INTEGER_QUADRATIC_BLOWUP` | Binary-encoding the integer variables yields more than 2000 quadratic interactions on a BQM backend. |
| `SOFT_ALWAYS_VIOLATED` | A soft constraint can never be satisfied within the variables' bounds: every solution pays its weight. The hard counterpart is the `TRIVIALLY_INFEASIBLE` error. A cardinality constraint is judged over the count range 0 to *n* for its *n* variables. |
| `EMPTY_TEMPLATE_EXPANSION` | A version `1.3` template generated nothing at all — every binding filtered out by `where`, or left out at a boundary. `path` is the template. Recommended action: *The template produced nothing; check its where conditions and index sets, or remove it.* |
| `TEMPLATE_BOUNDARY_SKIPPED` | Entries of a template were left out because a shifted index ran past the end of a `linear` index set: single objective terms, or whole constraints (see [Boundaries](problem-format.md#how-templates-expand)). One per template, with the count. Leaving a constraint out relaxes the rule at the boundary. Recommended action: *Items whose shifted index runs past the end of a linear index set are left out, which relaxes a constraint template at the boundary; declare the set cyclic if it should wrap around, or ignore this if leaving them out is intended.* |
| `TEMPLATE_TERMS_MERGED` | Constraints generated by a template name the same variable more than once — typically a cyclic shift wrapping onto itself; the terms are kept and the compiler sums them. One per template, with the count and the first example. Never raised for an explicit constraint. Recommended action: *A generated linear constraint names the same variable more than once and the compiler sums the coefficients; check shifts on cyclic sets and term templates that reach the same variable.* |
| `UNUSED_TEMPLATE_VARIABLES` | Variables a family generated appear in no objective term and no constraint, so they were left out of the problem and of its solutions (see [Unused generated variables](problem-format.md#unused-generated-variables-are-left-out)). One per family, `path` `variable_families[f]`, with the count and the first five names. Recommended action: *The listed generated variables appear in no objective term or constraint, so they were left out of the problem and of its solutions; narrow the family's index sets if they were not meant to exist, or reference them if they were.* |
| `REMOTE_RETRIES_DISABLED` | Emitted during a solve, not validation: a remote solve on the BQM path found nothing feasible, the problem asked for retries (`max_retries > 0`), and server policy disables automatic remote retries, so only one attempt was made. With `max_retries: 0` nothing was blocked and no warning is emitted. |
| `POSTPROCESS_LIMIT_REACHED` | Emitted during a solve, not validation: post-processing stopped at a ceiling before finishing — the per-attempt evaluation budget (`ANNEALBRIDGE_MAX_POSTPROCESS_EVALUATIONS`) or the per-assignment step cap. At most one per solve, naming each affected attempt and ceiling; the same names are in `attempts[].postprocess.limit_reached`. The `status` is unaffected and every returned solution is still re-validated, but more search might have improved them. |
| `POSTPROCESS_RECOMMENDED` | Emitted during a solve, not validation: the run itself gives reason to doubt the answer and post-processing was switched off. Raised only when `solver.postprocess` is `"none"`, the backend is not exhaustive (decided by its declared capabilities), the problem has at least one hard constraint and the wall-clock limit did not cut the solve, and one of three things is seen in the attempt the result comes from: the result is `infeasible` although candidates came back (none was feasible and none was repaired); the result is `success` but at least 20 samples came back and 95% or more of them are different assignments — hardly any two reads agree, so nothing shows the search converged and rank 1 may be far from the best feasible solution; or the result is `success` but changing a single variable of rank 1 by one already gives a better solution that satisfies every hard constraint, so rank 1 is not even a local optimum however well the reads agree. The share of feasible samples is deliberately not the signal: a penalty model can return almost only feasible assignments and still be far from the optimum. At most one per solve. Advisory only: `status`, the solutions and their ranking are unchanged and post-processing is never switched on for you. Leaving `postprocess` at its default `"auto"`, or setting `"repair_local_search"`, removes the warning; how much the answer improves depends on the problem — single-variable and swap moves help a knapsack or a roster a great deal and a tour (a permutation) much less, where more reads or sweeps, or another backend, are the better lever. Never raised on an exhaustive backend or with post-processing on. |
| `POSTPROCESS_SKIPPED` | Emitted during a solve, not validation: `solver.postprocess` is `"auto"` and would have run, but the problem does not fit the server's ceilings — setting it up plus a single scan exceeds `ANNEALBRIDGE_MAX_POSTPROCESS_EVALUATIONS`, or `ANNEALBRIDGE_MAX_POSTPROCESS_CANDIDATES` is below the default `postprocess_candidates`. The problem was solved without post-processing, so the solutions are the backend's own samples and may be far from the best. At most one per solve, naming the ceiling. When it is the candidates ceiling, lower `postprocess_candidates` to it; otherwise raise `num_reads` or `num_sweeps`, reduce the problem, or ask the operator to raise the ceiling; `"postprocess": "none"` leaves it out without the warning. |
| `WALL_CLOCK_LIMIT_REACHED` | Emitted during a solve, not validation: `solver.wall_clock_limit_seconds` ran out while work was left — an attempt was cut short (the backend skipped reads, or post-processing stopped with work left) or a retry was not started. At most one per solve, naming the attempts that were cut and whether a retry was skipped; `wall_clock_limit_reached` is `true` on the result and on those attempts. Every returned solution is still re-validated and ranked, and the status follows them (`success`, or `infeasible` when none is feasible); but the result comes from a partial search that depends on timing, so it can differ between runs even with a seed. Never raised when only the uninterruptible stages ran past the limit. See [Output format](output-format.md#wall-clock-limit-and-reproducibility). |

Four of these — `LARGE_INTEGER_RANGE`, `INTEGER_QUADRATIC_BLOWUP`,
`PARAMETER_IGNORED` and `SEED_IGNORED` — are warnings, not errors. They never
appear in `SolveResult.errors` and never stop a solve.

## Recommendation reason codes

`recommend_backend` / `annealbridge recommend` attaches these to each ranked
backend in `BackendRecommendation.reasons`, in the order they were applied.
They are a separate vocabulary from the error catalog: they explain a ranking,
they never describe a failure.

| Code | Meaning |
| --- | --- |
| `R_UNUSABLE` | A solve on this backend would fail right now; see `blocking`. |
| `R_EXACT_FITS` | The estimated compiled variables fit the exhaustive backend limit, so it can prove optimality and infeasibility. |
| `R_EXACT_NEAR_LIMIT` | Within the exhaustive backend limit but close to it; expect noticeable run time and memory. |
| `R_EXACT_OVER_LIMIT` | The estimated compiled variables exceed the exhaustive backend limit; a solve would be refused. |
| `R_LOCAL_HEURISTIC` | Local heuristic: free and retryable, but optimality is not guaranteed. |
| `R_NATIVE_CONSTRAINTS` | Hard constraints are expressed natively in the model, with no penalty or slack variables. |
| `R_REMOTE` | Remote backend; consumes quota. |
| `R_SINGLE_SAMPLE` | Usually returns a single sample, so the effective `top_k` is at most 1. |
| `R_DENSE_FOR_QPU` | The problem is likely too dense or too large for minor-embedding. |
| `R_INTEGER_NATIVE` | Integer variables are passed to the model natively, with no binary encoding. |
| `R_INTEGER_ENCODED` | Integer variables are binary-encoded; the compiled size grows with the range. |
| `R_INTEGER_BLOWUP` | Binary-encoding the integer variables yields many quadratic interactions on this backend; a backend that takes integers natively ranks ahead of it. |
| `R_DENSE_STRENGTH` | Declares that on large dense unconstrained models it reaches the same energy as its peers in a fraction of the time, and this problem is one; ranked ahead of the other backends in its tier. |
| `R_EXACT_COUNT_STRENGTH` | Declares measured better answers on problems of moderate size whose hard constraints only count variables and put every variable under an "exactly N" rule, and this problem is one; ranked ahead of the other backends in its tier. Expect a longer solve, and a slice of reads that has started cannot be stopped part-way. |
| `R_PENALTY_WEAKNESS` | Declares a measured lower hit rate on models whose hard constraints compile to penalties, and this problem has an effective hard constraint on the bqm path; ranked behind the other backends in its tier. |

`R_INTEGER_NATIVE` and `R_INTEGER_ENCODED` are informational and do not change
the order. Of the integer codes only `R_INTEGER_BLOWUP` does, and only by
moving that backend behind the others. `R_DENSE_STRENGTH`,
`R_EXACT_COUNT_STRENGTH` and `R_PENALTY_WEAKNESS` also change the order, but only *within* a tier: they
reorder backends that already rank together — the local heuristics, in
practice — and never move one past a fitting `exact` or past a backend of a
different kind. The ranking never rewrites
`problem.solver.backend`.

## CLI exit codes

`annealbridge solve`, `validate`, `recommend` and `expand` share one convention.

| Exit code | Meaning |
| --- | --- |
| `0` | Success: `solve` produced a `success` result, `validate` found the problem valid, `recommend` produced a ranking, `expand` printed the expanded problem. |
| `1` | A domain answer that is not success: a non-`success` `SolveResult`, an invalid problem for `validate` or `recommend`, expansion errors for `expand`. The structured errors are printed either way. |
| `2` | The request never reached the service. |

Exit code `2` covers five situations:

- the input file cannot be read, is not valid JSON (a document nested too
  deeply or holding an integer too long to parse included), or is not a valid
  optimization problem document (a schema error, as opposed to a semantic
  one — a wrong type, a missing required field, or a field the schema does
  not declare, each listed as `[CODE] path: message` with the codes of
  [Schema errors](#schema-errors));
- `--backend` (available on `solve` and `validate` only) names a backend
  that is not one of the known names;
- `--wall-clock-limit` (on `solve` and `validate` only) is not a finite
  number (`nan`, `inf`). A finite value that is zero or negative, or a limit
  on a backend that cannot honour it, is a semantic error instead, reported
  in the command's result (`INVALID_SOLVER_PREFERENCE`,
  `WALL_CLOCK_LIMIT_UNSUPPORTED`) with exit code `1`;
- `annealbridge example` names an example that does not exist;
- an `ANNEALBRIDGE_*` environment variable holds an illegal value. The message
  names the variable only — values are never echoed back, in case one holds a
  secret. An `ANNEALBRIDGE_*` variable that is not recognised at all is *not*
  fatal: the setting keeps its default and the server logs one `WARNING` naming
  it.

`annealbridge capabilities` and `annealbridge export-schema` exit `0`; neither
performs any network I/O.

See [CLI](cli.md) for the commands themselves, and [Security](security.md) for
why limits are refused rather than clamped.
