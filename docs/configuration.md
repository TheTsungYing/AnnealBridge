[← Back to README](../README.md) · [Documentation index](README.md)

# Configuration

This page is the complete reference for AnnealBridge's configuration. Every
server setting is an environment variable with the `ANNEALBRIDGE_` prefix;
vendor credentials deliberately are **not**. The same variables configure the
CLI and the MCP server, because both build the service through the same
composition root.

Settings are read when the process wires up its service, turned into an
`ExecutionPolicy`, and enforced on every solve. Nothing here is read per
request, and no setting can be changed by a problem JSON.

## Server settings (`ANNEALBRIDGE_*`)

| Variable | Type | Default | Meaning |
| --- | --- | --- | --- |
| `ANNEALBRIDGE_ALLOW_REMOTE` | bool | `false` | Enable the remote backends (D-Wave and Fujitsu). While `false`, a request for one returns `backend_unavailable` / `REMOTE_DISABLED` and nothing touches the network |
| `ANNEALBRIDGE_ALLOW_REMOTE_RETRIES` | bool | `false` | Allow penalty retries on remote backends. Still bounded by `MAX_REMOTE_RETRIES` |
| `ANNEALBRIDGE_EXACT_MAX_VARIABLES` | int ≥ 1 | `24` | Compiled-variable ceiling for the `exact` backend, slack and integer-encoding bits included (`EXACT_VARIABLE_LIMIT`) |
| `ANNEALBRIDGE_MAX_QPU_READS` | int ≥ 1 | `1000` | Upper bound on `num_reads` for `dwave_qpu` (`QPU_READS_LIMIT`) |
| `ANNEALBRIDGE_MAX_QPU_ANNEALING_TIME_US` | float > 0 | `2000.0` | Upper bound on `dwave_qpu.annealing_time_us`, in microseconds (`QPU_ANNEALING_TIME_LIMIT`) |
| `ANNEALBRIDGE_MAX_REMOTE_TIME_SECONDS` | int ≥ 1 | `300` | Upper bound on the effective remote time limit; shared by `leap_hybrid_bqm`, `leap_hybrid_cqm` and `fujitsu_da` (`REMOTE_TIME_LIMIT`) |
| `ANNEALBRIDGE_MAX_CONCURRENT_SOLVES` | int ≥ 1 | `4` | Concurrent solves allowed (`CONCURRENCY_LIMIT`, retryable). It also sizes a separate gate on how many documents with [templates](problem-format.md#size-ceiling-and-concurrency) may be expanded and validated at once, in `validate`, `recommend` and `solve` alike (`CONCURRENCY_LIMIT` too; a document without templates never takes it). Multiplied by the larger of `ANNEALBRIDGE_SA_WORKERS` and `ANNEALBRIDGE_TABU_WORKERS` it bounds how many sampling threads can run at once (concurrent solves may use different local backends), so tune them together under a container CPU quota — see [Recommended production settings](#recommended-production-settings) |
| `ANNEALBRIDGE_MAX_LOCAL_READS` | int ≥ 1 | `100000` | Upper bound on `num_reads` for `simulated_annealing`, `tabu` and `simulated_bifurcation` (`LOCAL_READS_LIMIT`) |
| `ANNEALBRIDGE_MAX_SWEEPS` | int ≥ 1 | `100000` | Upper bound on `num_sweeps` for `simulated_annealing` and for `simulated_bifurcation`, where sweeps are integration steps; `tabu` takes no sweeps (`SWEEPS_LIMIT`) |
| `ANNEALBRIDGE_MAX_LOCAL_RETRIES` | int ≥ 0 | `10` | Upper bound on `max_retries` for the local backends (`RETRY_LIMIT`) |
| `ANNEALBRIDGE_MAX_REMOTE_RETRIES` | int ≥ 0 | `3` | Upper bound on `max_retries` for remote backends, enforced even when remote retries are enabled (`RETRY_LIMIT`) |
| `ANNEALBRIDGE_MAX_TOP_K` | int ≥ 1 | `1000` | Upper bound on `top_k` (`TOP_K_LIMIT`) |
| `ANNEALBRIDGE_MAX_POSTPROCESS_CANDIDATES` | int ≥ 1 | `100` | Upper bound on `postprocess_candidates` when post-processing runs (`POSTPROCESS_LIMIT`). Not checked while it is off, nor on an exhaustive backend, where it never runs. Below the default count of `10`, `solver.postprocess: "auto"` skips post-processing with the `POSTPROCESS_SKIPPED` warning instead, until the problem lowers `postprocess_candidates` to it |
| `ANNEALBRIDGE_MAX_POSTPROCESS_EVALUATIONS` | int ≥ 1 | `20000000` | Move evaluations post-processing may spend per attempt, each scan around one assignment charged the evaluations it performs, `2·(n + z) + 4·(p + s)` (`n` variables, `z` non-zero constraint coefficients, `p` variable pairs sharing a hard constraint, `s` the sum over constraints of `k·(k−1)/2`), plus a one-off setup charge per attempt (see [Post-processing](problem-format.md#post-processing)), so it bounds time and scratch memory alike — the default is a few seconds of CPU per attempt. A problem whose setup plus a single scan exceeds it is solved without post-processing under the default `"auto"` (`POSTPROCESS_SKIPPED` warning) and refused before solving when `"repair_local_search"` is asked for by name (`POSTPROCESS_LIMIT`); running out part-way stops post-processing with the `POSTPROCESS_LIMIT_REACHED` warning. A count, not a time, so results stay reproducible. Checked only when post-processing runs |
| `ANNEALBRIDGE_MAX_TEMPLATE_BINDINGS` | int ≥ 1 | `250000` | Ceiling on expanding a version `1.3` document's [templates](problem-format.md#size-ceiling-and-concurrency) (`TEMPLATE_EXPANSION_LIMIT`: `resource_limit_exceeded` from `solve`, `valid: false` from `validate` and `recommend`). It bounds two counts: U, the bindings the templates would iterate, computed before anything is generated; and W, the work while generating — one unit per generated entry plus one per pair of terms or members within each generated constraint. A document is expanded in full or refused, never truncated. Each unit of W costs roughly 0.6–1 KB of memory while the problem is held (plus about 0.5 KB per cardinality member for the lowered view kept with it), so the default allows a single request a few hundred MB — a 49-city TSP written as templates fits, a 50-city one does not. Applies to every backend alike, and to documents without templates not at all |
| `ANNEALBRIDGE_SA_WORKERS` | int ≥ 1 | unset (auto-detect) | Threads the `simulated_annealing` backend samples with. Changes wall time only, never a result: the same seed gives the same answer for any value — except when a `solver.wall_clock_limit_seconds` fires, where more workers complete more reads before the limit. Unset uses the CPUs available to the process; a container CPU quota is not detected, so set it there. Its product with `ANNEALBRIDGE_MAX_CONCURRENT_SOLVES` is the ceiling on simultaneous sampling threads, so tune the two together — see [Recommended production settings](#recommended-production-settings) |
| `ANNEALBRIDGE_TABU_WORKERS` | int ≥ 1 | unset (auto-detect) | The same setting for the `tabu` backend: threads it samples with, wall time only, never a result (again except when a wall-clock limit fires). The two backends have their own variable because they are tuned independently; whichever one a solve uses, its product with `ANNEALBRIDGE_MAX_CONCURRENT_SOLVES` is the ceiling on simultaneous sampling threads |
| `ANNEALBRIDGE_SB_DEVICE` | `cpu` \| `cuda` | `cpu` | Where the `simulated_bifurcation` backend runs its dynamics: `cpu` (`numpy`, part of the core install) or `cuda` (PyTorch, from the `[gpu]` extra, imported lazily and only on this setting). A `cuda` setting without a usable CUDA device makes the backend report itself unavailable; it is never substituted by the CPU. This backend has no worker variable — its threads are the BLAS ones, bound by `OPENBLAS_NUM_THREADS` / `MKL_NUM_THREADS` — see [Backends](backends.md#running-it-on-a-gpu) |
| `ANNEALBRIDGE_SB_MAX_VARIABLES` | int ≥ 1 | `10000` | Compiled-variable ceiling for the `simulated_bifurcation` backend, slack and integer-encoding bits included (`SB_VARIABLE_LIMIT`). It holds the couplings as a dense single-precision `N × N` matrix (`4 N²` bytes, about 400 MB at the default), so this sizes the machine's memory rather than its time. A problem above it is refused before anything is allocated, never clamped |
| `ANNEALBRIDGE_ENABLED_BACKENDS` | comma-separated names | unset | Registry names allowed to run. Unset or empty means every registered backend |
| `ANNEALBRIDGE_LIMITS` | JSON object | `{}` | Generic policy limits for backends that declare custom limit keys. Not needed by the built-in backends |
| `ANNEALBRIDGE_HTTP_HOST` | non-empty str, no whitespace | `127.0.0.1` | Default bind host for the MCP streamable-http transport. An empty or blank value is a configuration error, never a request to bind every interface |
| `ANNEALBRIDGE_HTTP_PORT` | int 1–65535 | `8000` | Default port for the MCP streamable-http transport. `0` is refused: an ephemeral port no host can be pointed at |

The two retry ceilings allow `0`, which still admits `max_retries: 0`. Every
other ceiling must be positive: a zero or negative limit would reject every
solve (or, for `MAX_CONCURRENT_SOLVES`, break the semaphore the service builds
from it), so such a value is a configuration error.

**Limits are enforced as errors, never silently clamped.** A request above a
ceiling is refused with `resource_limit_exceeded` and the code named above,
before anything is submitted — so an over-limit remote request costs zero
vendor calls and zero quota. The one number that is *raised* rather than
refused is a hybrid solver's time limit below the sampler's own minimum; that
floor comes from the vendor, not from this configuration, and the effective
value is reported in `metadata.effective_time_limit_seconds`.

`annealbridge capabilities` prints the limits each backend is actually checked
against under the current environment — the same values an agent reads from
`get_optimization_capabilities`. A backend's own declared ceiling appears there
too: `simulated_bifurcation` reports `ANNEALBRIDGE_SB_MAX_VARIABLES` as
`max_variables`, the same key the exhaustive backend's policy ceiling uses.
The two post-processing ceilings, `max_postprocess_candidates` and
`max_postprocess_evaluations`, are listed for every backend except an
exhaustive one, on which post-processing never runs.
`max_template_bindings` is listed for every backend, always as the last key:
templates are expanded before any backend is involved.
See [CLI](cli.md#capabilities).

### `ANNEALBRIDGE_ENABLED_BACKENDS`

A comma-separated allow-list of **registry names** — the same names that
appear in `solver.backend`, in `annealbridge capabilities`, and in
`get_optimization_capabilities`. Only the eight built-in names are accepted
there: `solver.backend` is a closed schema, so a backend must be registered
under its own `capabilities.name` for any request to name it:

```bash
export ANNEALBRIDGE_ENABLED_BACKENDS="exact,simulated_annealing"
```

- Whitespace around each name is stripped and blank entries are dropped.
- Unset, or a value that reduces to nothing, means **every registered
  backend** — the variable is not a way to disable everything.
- A backend outside the list is refused with `backend_unavailable` /
  `BACKEND_DISABLED_BY_POLICY`, and is reported as not enabled in the
  capabilities view, so an agent is not steered towards it.
- A name that matches no registered backend is not an error, but it enables
  nothing; such names are listed in a WARNING log at startup.

Note that a remote backend the policy will not call is reported as *not
enabled* regardless of this list: with `ANNEALBRIDGE_ALLOW_REMOTE=false`, all
four remote backends show `Enabled: no`.

### `ANNEALBRIDGE_LIMITS`

A JSON object of *generic* limit keys, for third-party backends that declare
custom limit keys in their `SolverCapabilities.parameter_limits`:

```bash
export ANNEALBRIDGE_LIMITS='{"iterations": 100000}'
```

- Every value must be a finite number greater than 0. A non-finite or
  non-positive value would either reject every solve or defeat the
  `value > limit` comparison, so it is rejected here.
- The eight built-in backends need none of this: they use the dedicated
  variables above. (`fujitsu_da` shares
  `ANNEALBRIDGE_MAX_REMOTE_TIME_SECONDS` with the hybrid solvers and declares
  no limit key of its own.)
- A key that already has a dedicated variable is **rejected**, so every limit
  has exactly one source. The twelve rejected keys, and the variable to use
  instead:

  | Rejected key | Configure with |
  | --- | --- |
  | `variables` | `ANNEALBRIDGE_EXACT_MAX_VARIABLES` |
  | `reads` | `ANNEALBRIDGE_MAX_QPU_READS` |
  | `annealing_time_us` | `ANNEALBRIDGE_MAX_QPU_ANNEALING_TIME_US` |
  | `time_seconds` | `ANNEALBRIDGE_MAX_REMOTE_TIME_SECONDS` |
  | `local_reads` | `ANNEALBRIDGE_MAX_LOCAL_READS` |
  | `sweeps` | `ANNEALBRIDGE_MAX_SWEEPS` |
  | `local_retries` | `ANNEALBRIDGE_MAX_LOCAL_RETRIES` |
  | `remote_retries` | `ANNEALBRIDGE_MAX_REMOTE_RETRIES` |
  | `top_k` | `ANNEALBRIDGE_MAX_TOP_K` |
  | `postprocess_candidates` | `ANNEALBRIDGE_MAX_POSTPROCESS_CANDIDATES` |
  | `postprocess_evaluations` | `ANNEALBRIDGE_MAX_POSTPROCESS_EVALUATIONS` |
  | `template_bindings` | `ANNEALBRIDGE_MAX_TEMPLATE_BINDINGS` |

If a registered backend declares a limit key the policy has no value for, the
service refuses to start and the failure is reported as a settings error — the
same way a bad value is. See [Adding a backend](backends.md#adding-a-backend).

### Unknown and invalid variables

The two failure modes are deliberately different:

- **An unknown `ANNEALBRIDGE_*` variable is not fatal.** A typo such as
  `ANNEALBRIDGE_MAX_QPU_READ`, or a leftover from an older release, is
  ignored: the setting keeps its default and the process logs one `WARNING`
  naming the variable(s) at startup. So a misspelt ceiling cannot silently
  look like it took effect, and a harmless leftover cannot stop the server
  from starting. The prefix and the suffix are compared case-insensitively,
  exactly as the settings lookup itself is.
- **An invalid *value* is fatal.** The process prints an operator-readable
  message and exits with code `2` (both `annealbridge` and
  `annealbridge-mcp`). The message names the variable and the reason —
  **never the value**, in case one holds a credential mis-set into an
  `ANNEALBRIDGE_*` variable.

## Vendor credentials

Vendor credentials are deliberately **not** `ANNEALBRIDGE_*` settings. They
never enter `ServerSettings`, the execution policy, or any model.

| Variable | Default | Meaning |
| --- | --- | --- |
| `FUJITSU_DA_API_KEY` | unset | Fujitsu Digital Annealer API key, required by `fujitsu_da`; sent only as the `X-Api-Key` request header |
| `FUJITSU_DA_URL` | `https://api.aispf.global.fujitsu.com/da` | Fujitsu DA base URL; must start with `https://`, or the backend is unavailable with `configuration_error` / `BACKEND_CONFIG_INVALID` |
| `DWAVE_API_TOKEN` | unset | Read by **Ocean**, not by AnnealBridge; one of the ways to give Leap credentials |

The two Fujitsu variables are read by the `fujitsu_da` backend alone, live on
every call, and are never cached.

D-Wave credentials belong to Ocean's own configuration — `dwave config create`
writes a config file, or set `DWAVE_API_TOKEN` — so AnnealBridge never has to
read, store, or pass a token itself. Full steps for both vendors are in
[Backends](backends.md#d-wave-setup).

Whatever the vendor, credential values are masked wherever they might be
echoed: results, error messages, logs and metadata all pass through redaction,
and a backend opts in purely by declaring its credential environment variables
and header names. See [Security](security.md).

## Configuring an MCP host

An MCP host launches the server as a subprocess, so the settings go in the
host's own `env` block rather than your shell. For Claude Desktop
(`claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "annealbridge": {
      "command": "/path/to/venv/bin/annealbridge-mcp",
      "env": {
        "ANNEALBRIDGE_ALLOW_REMOTE": "false",
        "ANNEALBRIDGE_ENABLED_BACKENDS": "exact,simulated_annealing",
        "ANNEALBRIDGE_MAX_CONCURRENT_SOLVES": "2"
      }
    }
  }
}
```

Every value in an `env` block is a string, including booleans and numbers.
Restart the host after editing the file. See [MCP server](mcp.md) for the rest
of the host configuration.

## Recommended production settings

- **Keep `ANNEALBRIDGE_ALLOW_REMOTE=false` unless you need a remote
  backend.** It is the default, and it is the single switch that keeps the
  process off the network and off any vendor quota. Turn it on deliberately,
  for a deployment that has credentials and a budget.
- **Leave `ANNEALBRIDGE_ALLOW_REMOTE_RETRIES=false`** unless infeasible
  results on a remote backend are genuinely costing you more than the retries
  would. With it off, a `max_retries: 3` problem cannot turn into multiple
  billed submissions.
- **Set `ANNEALBRIDGE_ENABLED_BACKENDS` to an explicit allow-list.** Naming
  the backends a deployment is meant to use makes the intent legible, keeps an
  agent from being offered anything else, and survives a future backend being
  added to the registry.
- **Bind the HTTP transport to `127.0.0.1`.** That is the default for
  `ANNEALBRIDGE_HTTP_HOST` — an empty or blank value is refused rather than
  falling back to every interface — and the server has no authentication of
  any kind: do not bind it to `0.0.0.0` or expose it to a public network. If
  remote access is genuinely needed, put it behind an authenticating reverse
  proxy or on a private network. See [Security](security.md).
- **Tune the ceilings to the host.** `ANNEALBRIDGE_MAX_CONCURRENT_SOLVES`,
  `ANNEALBRIDGE_MAX_LOCAL_READS`, `ANNEALBRIDGE_MAX_SWEEPS` and
  `ANNEALBRIDGE_MAX_TOP_K` together bound how long one request can hold a
  concurrency slot; `ANNEALBRIDGE_EXACT_MAX_VARIABLES` bounds how much memory
  an exhaustive solve may ask for. `ANNEALBRIDGE_SA_WORKERS` and
  `ANNEALBRIDGE_TABU_WORKERS` are the CPU budget of one local solve on their
  respective backend: up to `max(SA_WORKERS, TABU_WORKERS) ×
  MAX_CONCURRENT_SOLVES` threads can be sampling at once (concurrent solves
  may use different local backends), so on a shared host keep that product
  near the core count (it only affects speed, never results).
  `simulated_bifurcation` is not in that product: its parallelism is the BLAS
  thread pool behind `numpy.matmul`, so on a shared host bound it with
  `OPENBLAS_NUM_THREADS` / `MKL_NUM_THREADS` instead (that too only affects
  speed, never results). Its memory, not its CPU, is what
  `ANNEALBRIDGE_SB_MAX_VARIABLES` bounds.
- **Size the post-processing budget to the time a slot may be held.**
  Post-processing runs by default for a problem with a hard constraint on a
  backend that is not exhaustive, single-threaded on this machine
  (for a remote backend too) and holds the concurrency slot while it runs.
  `ANNEALBRIDGE_MAX_POSTPROCESS_EVALUATIONS` is what bounds that time: it
  applies to each attempt, so a solve with retries can spend up to
  `attempts × budget` evaluations. Lower it on a shared host; raise it only if
  results carry `POSTPROCESS_LIMIT_REACHED` and the extra CPU time is worth
  it — a larger problem also makes every scan more expensive, and one whose
  single scan exceeds the budget is not post-processed at all.
  `ANNEALBRIDGE_MAX_POSTPROCESS_CANDIDATES` rarely needs changing: in the
  measurements behind the feature, the default of ten candidates per attempt
  captured the gains, while processing every sample made a TSP-like problem
  worse for the same time budget.
- **Size the template ceiling to memory.** A version `1.3` document of a few
  hundred bytes can ask for hundreds of thousands of entries, and
  `ANNEALBRIDGE_MAX_TEMPLATE_BINDINGS` is what keeps one request from taking
  the machine's memory: at roughly 0.6–1 KB per unit, the default `250000`
  means a few hundred MB for the largest request it admits. Up to
  `ANNEALBRIDGE_MAX_CONCURRENT_SOLVES` such documents can be expanding and
  validating at once, and each running solve holds its expanded problem too,
  so budget for about twice that many. Raise the ceiling only where the memory
  is there; lower it on a small host. The ceiling does not bound what follows
  from a large expanded problem — the solve time, and a response with
  `top_k` solutions over all its variables — which the read, sweep and
  `top_k` ceilings above still govern.
- **There is no server-side wall-clock limit.** `solver.wall_clock_limit_seconds`
  is a per-request ceiling the caller sets (see
  [Wall-clock limit](problem-format.md#wall-clock-limit)); no
  `ANNEALBRIDGE_*` variable sets a default or a maximum for it, and
  `ANNEALBRIDGE_LIMITS` has no key for it. What bounds how long one request
  can hold a slot is still the ceilings above.
- **Watch the startup log for the unknown-variable `WARNING`.** It is the only
  signal that a setting you thought you configured is still at its default.
