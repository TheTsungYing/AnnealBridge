"""CLI tests for the spec §30 commands (capabilities, export-schema, solve errors)."""

import itertools
import json
import re
import time
from importlib import metadata

import pytest
from typer.testing import CliRunner

import annealbridge.interfaces.capabilities as capabilities_module
import annealbridge.interfaces.composition as composition_module
from annealbridge.interfaces.cli.main import (
    _natural_key,
    _render_human,
    _variable_lines,
    app,
)
from annealbridge.interfaces.composition import build_state_from_policy
from annealbridge.interfaces.problem_input import (
    invalid_recommendation_result,
    invalid_solve_result,
    invalid_validation_result,
    parse_problem,
)
from annealbridge.models import (
    AvailabilityStatus,
    ClosestCandidate,
    HardViolationRate,
    InfeasibilityDiagnostics,
    OptimizationProblem,
    PostprocessStats,
    Solution,
    SolveAttempt,
    SolveError,
    SolveResult,
)
from annealbridge.orchestration import ExecutionPolicy
from annealbridge.solvers import ExactSolverBackend, SolverRegistry
from tests.conftest import EXAMPLES_DIR
from tests.unit.test_limits import FAKE_TOKEN, SpyBackend, make_capabilities

runner = CliRunner()


_SGR = re.compile(r"\x1b\[[0-9;]*m")


def _plain(text: str) -> str:
    """``text`` without the colour escapes rich adds when colour is enabled.

    Typer renders its help through rich, which highlights a switch as two
    separately styled spans — ``-`` and then ``-version`` — so a literal
    ``"--version"`` is *absent* from the raw output whenever colour is on.
    It is on under CI (``FORCE_COLOR``) and off in a plain local run, which
    is why an assertion on the raw text passes here and fails there. What
    the reader sees is the same either way, so tests that look for an
    option name strip the escapes first.
    """
    return _SGR.sub("", text)


def _output(result) -> str:
    """Combined stdout+stderr regardless of the installed click version."""
    text = result.output
    try:
        text += result.stderr
    except ValueError:
        pass  # older click mixes stderr into output
    return text


class TestCapabilities:
    def test_table_with_default_policy(self):
        result = runner.invoke(app, ["capabilities"])
        assert result.exit_code == 0
        lines = result.output.splitlines()
        assert lines[0].split() == ["Backend", "Available", "Enabled", "Remote", "Limits"]

        rows = {line.split()[0]: line for line in lines[1:]}
        assert set(rows) == {
            "exact",
            "simulated_annealing",
            "tabu",
            "simulated_bifurcation",
            "dwave_qpu",
            "leap_hybrid_bqm",
            "leap_hybrid_cqm",
            "fujitsu_da",
        }
        # 3a §17.7: rows follow the fixed registry order.
        assert [line.split()[0] for line in lines[1:]] == [
            "exact",
            "simulated_annealing",
            "tabu",
            "simulated_bifurcation",
            "dwave_qpu",
            "leap_hybrid_bqm",
            "leap_hybrid_cqm",
            "fujitsu_da",
        ]
        # Local backends: available, enabled, not remote.
        assert rows["exact"].split()[1:4] == ["yes", "yes", "no"]
        assert "max_variables=24" in rows["exact"]
        assert rows["simulated_annealing"].split()[1:4] == ["yes", "yes", "no"]
        assert rows["tabu"].split()[1:4] == ["yes", "yes", "no"]
        # tabu takes no sweeps, so its row carries no sweep ceiling.
        assert "max_local_reads=100000" in rows["tabu"]
        assert "max_sweeps" not in rows["tabu"]
        assert rows["simulated_bifurcation"].split()[1:4] == ["yes", "yes", "no"]
        # Its sweeps are integration steps, so the sweep ceiling is shown.
        assert "max_local_reads=100000" in rows["simulated_bifurcation"]
        assert "max_sweeps=100000" in rows["simulated_bifurcation"]
        # Remote backends are not enabled while allow_remote is off (default).
        assert rows["dwave_qpu"].split()[2] == "no"
        assert rows["leap_hybrid_bqm"].split()[2] == "no"
        assert rows["leap_hybrid_cqm"].split()[2] == "no"
        assert rows["fujitsu_da"].split()[2] == "no"
        # Limits come from the policy, same source as MCP capabilities.
        assert "max_reads=1000" in rows["dwave_qpu"]
        assert "max_annealing_time_us=2000" in rows["dwave_qpu"]
        assert "max_time=300s" in rows["leap_hybrid_bqm"]
        assert "max_time=300s" in rows["leap_hybrid_cqm"]
        assert "max_time=300s" in rows["fujitsu_da"]

    def test_the_cli_view_still_asks_for_the_full_schema(self, monkeypatch):
        """``include_schema`` is an MCP-side economy, not a CLI change.

        The table never prints the schema, but ``build_capabilities`` keeps
        its default, so a caller reading the CLI's source is not misled into
        thinking the full view is gone.
        """
        recorded: list[dict] = []
        views = []
        original = capabilities_module.build_capabilities

        def spy(*args, **kwargs):
            recorded.append(kwargs)
            views.append(original(*args, **kwargs))
            return views[-1]

        monkeypatch.setattr(capabilities_module, "build_capabilities", spy)

        result = runner.invoke(app, ["capabilities"])

        assert result.exit_code == 0
        assert len(recorded) == 1
        # The CLI relies on the default rather than opting out, and the view
        # it renders from really does carry the schema.
        assert "include_schema" not in recorded[0]
        assert views[0].problem_json_schema is not None

    def test_remote_backends_enabled_when_policy_allows(self, monkeypatch):
        monkeypatch.setenv("ANNEALBRIDGE_ALLOW_REMOTE", "true")
        result = runner.invoke(app, ["capabilities"])
        assert result.exit_code == 0
        rows = {
            line.split()[0]: line for line in result.output.splitlines()[1:]
        }
        assert rows["dwave_qpu"].split()[2] == "yes"
        assert rows["leap_hybrid_bqm"].split()[2] == "yes"
        assert rows["leap_hybrid_cqm"].split()[2] == "yes"
        assert rows["fujitsu_da"].split()[2] == "yes"

    def test_unavailable_reason_shown_in_parentheses(self):
        # In an environment without configured D-Wave or Fujitsu access the
        # remote rows must carry a parenthesised reason; either classified
        # reason is valid depending on whether dwave-system is installed.
        result = runner.invoke(app, ["capabilities"])
        rows = {
            line.split()[0]: line for line in result.output.splitlines()[1:]
        }
        for name in (
            "dwave_qpu",
            "leap_hybrid_bqm",
            "leap_hybrid_cqm",
            "fujitsu_da",
        ):
            if rows[name].split()[1] == "no":
                assert "(" in rows[name] and rows[name].endswith(")")

    def test_no_config_values_leak(self, monkeypatch):
        monkeypatch.setenv("DWAVE_API_TOKEN", "DEV-FAKE-TOKEN-1234567890abcdefghij")
        result = runner.invoke(app, ["capabilities"])
        assert "DEV-FAKE-TOKEN" not in result.output
        assert "127.0.0.1" not in result.output
        assert "8000" not in result.output

    @staticmethod
    def _invoke_with_registry(monkeypatch, backends: dict):
        """Run ``capabilities`` against a custom registry and default policy."""
        state = build_state_from_policy(ExecutionPolicy(), SolverRegistry(backends))
        monkeypatch.setattr(composition_module, "build_state", lambda: state)
        return runner.invoke(app, ["capabilities"])

    def test_a_raising_availability_check_only_marks_its_own_row(self, monkeypatch):
        # 2026-09-15: one backend's broken check must not fail the command.
        result = self._invoke_with_registry(
            monkeypatch,
            {
                "broken_backend": SpyBackend(
                    make_capabilities(name="fake_broken", remote=False),
                    raise_on_available=RuntimeError(f"vendor blew up token={FAKE_TOKEN}"),
                ),
                "exact": ExactSolverBackend(),
            },
        )

        assert result.exit_code == 0
        # The table is on stdout; the operator WARNING goes to stderr.
        rows = {line.split()[0]: line for line in result.stdout.splitlines()[1:]}
        assert list(rows) == ["broken_backend", "exact"]
        assert rows["broken_backend"].split()[1] == "no"
        assert "(availability check failed: unexpected RuntimeError: " in rows["broken_backend"]
        assert rows["broken_backend"].endswith(")")
        assert rows["exact"].split()[1:4] == ["yes", "yes", "no"]
        assert FAKE_TOKEN not in _output(result)

    def test_an_unknown_availability_category_is_shown_with_its_reason(self, monkeypatch):
        def weird(name: str, detail: str | None) -> SpyBackend:
            return SpyBackend(
                make_capabilities(name=name, remote=False),
                AvailabilityStatus.model_construct(
                    category="weird", detail=detail, error_code=None
                ),
            )

        result = self._invoke_with_registry(
            monkeypatch,
            {
                "weird_silent": weird("fake_silent", None),
                "weird_detailed": weird("fake_detailed", "scheduled maintenance"),
                "exact": ExactSolverBackend(),
            },
        )

        assert result.exit_code == 0
        # The table is on stdout; the operator WARNING goes to stderr.
        rows = {line.split()[0]: line for line in result.stdout.splitlines()[1:]}
        assert list(rows) == ["weird_silent", "weird_detailed", "exact"]
        category = "(unknown availability category 'weird')"
        assert rows["weird_silent"].split()[1] == "no"
        assert rows["weird_silent"].endswith(f"(no reason reported {category})")
        assert rows["weird_detailed"].split()[1] == "no"
        assert rows["weird_detailed"].endswith(f"(scheduled maintenance {category})")
        assert rows["exact"].split()[1:4] == ["yes", "yes", "no"]


class TestSolveErrors:
    def test_remote_backend_disabled_message(self):
        result = runner.invoke(
            app,
            ["solve", str(EXAMPLES_DIR / "knapsack.json"), "--backend", "dwave_qpu"],
        )
        assert result.exit_code == 1
        assert "Status:    backend_unavailable" in result.output
        assert "[REMOTE_DISABLED]" in result.output
        assert "remote solving is disabled" in result.output
        assert "recommended action:" in result.output

    def test_unknown_backend_lists_all_known_backends(self):
        result = runner.invoke(
            app,
            ["solve", str(EXAMPLES_DIR / "knapsack.json"), "--backend", "nosuch"],
        )
        assert result.exit_code == 2
        text = _output(result)
        for name in (
            "simulated_annealing",
            "exact",
            "tabu",
            "simulated_bifurcation",
            "dwave_qpu",
            "leap_hybrid_bqm",
            "leap_hybrid_cqm",
            "fujitsu_da",
        ):
            assert name in text


class TestValidate:
    """``annealbridge validate`` (3a §10): a one-line delegation to
    ``service.validate()`` with exit codes valid 0 / invalid 1 / load 2."""

    def test_valid_example_exits_0_with_report(self):
        result = runner.invoke(app, ["validate", str(EXAMPLES_DIR / "knapsack.json")])
        assert result.exit_code == 0
        lines = result.output.splitlines()
        assert lines[0] == "Problem:   knapsack"
        assert lines[1].startswith("Backend:   ")
        assert "(model type: bqm)" in lines[1]
        assert lines[2] == "Valid:     yes"
        assert lines[3].startswith("Estimated compiled variables: ")
        assert lines[4].startswith("Objective scale: ")

    def test_backend_override_and_warning_block(self):
        # exact + seed -> SEED_IGNORED (3a §9.3 drift 2), still valid.
        result = runner.invoke(
            app,
            [
                "validate",
                str(EXAMPLES_DIR / "knapsack.json"),
                "--backend",
                "exact",
            ],
        )
        assert result.exit_code == 0
        assert "Backend:   exact  (model type: bqm)" in result.output

    def test_warning_is_rendered_with_recommended_action(self, tmp_path):
        problem = json.loads((EXAMPLES_DIR / "knapsack.json").read_text())
        problem["solver"] = {"backend": "exact", "seed": 42}
        path = tmp_path / "seeded.json"
        path.write_text(json.dumps(problem))

        result = runner.invoke(app, ["validate", str(path)])

        assert result.exit_code == 0
        assert "Warnings (1):" in result.output
        assert "[SEED_IGNORED] solver.seed:" in result.output
        assert "recommended action:" in result.output

    def test_invalid_problem_exits_1_with_errors(self, tmp_path):
        problem = json.loads((EXAMPLES_DIR / "knapsack.json").read_text())
        problem["constraints"][0]["terms"][0]["variable"] = "ghost"
        path = tmp_path / "broken.json"
        path.write_text(json.dumps(problem))

        result = runner.invoke(app, ["validate", str(path)])

        assert result.exit_code == 1
        assert "Valid:     no" in result.output
        assert "Errors (1):" in result.output
        assert "[UNKNOWN_VARIABLE]" in result.output
        assert "Estimated compiled variables" not in result.output

    def test_missing_file_exits_2(self, tmp_path):
        result = runner.invoke(app, ["validate", str(tmp_path / "nope.json")])
        assert result.exit_code == 2
        assert "cannot read" in _output(result)

    def test_schema_error_exits_2(self, tmp_path):
        path = tmp_path / "bad.json"
        path.write_text(json.dumps({"name": "no variables here"}))
        result = runner.invoke(app, ["validate", str(path)])
        assert result.exit_code == 2
        assert "not a valid optimization problem" in _output(result)

    @pytest.mark.parametrize("command", ["validate", "solve", "recommend"])
    def test_unknown_field_exits_2_naming_the_path(self, tmp_path, command):
        # models/strict.py: an invented field is refused on the type layer,
        # never dropped; the message names the path in the problem's own
        # words and points at the schema.
        problem = json.loads(
            (EXAMPLES_DIR / "knapsack.json").read_text(encoding="utf-8-sig")
        )
        problem["objective"]["cubic_terms"] = [{"coefficient": 100}]
        path = tmp_path / "unknown_field.json"
        path.write_text(json.dumps(problem))

        result = runner.invoke(app, [command, str(path)])

        assert result.exit_code == 2
        output = _output(result)
        assert "not a valid optimization problem" in output
        assert "[UNKNOWN_FIELD] objective.cubic_terms: unknown field" in output
        # The catalog's recommended action points at the schema.
        assert "recommended action:" in output
        assert "export-schema" in output

    @pytest.mark.parametrize("command", ["validate", "solve", "recommend"])
    def test_every_schema_error_is_listed_at_once_with_its_code(
        self, tmp_path, command
    ):
        # interfaces/problem_input.py: the same catalog codes the MCP tools
        # return, every schema error at once, each with its recommended action.
        problem = json.loads(
            (EXAMPLES_DIR / "knapsack.json").read_text(encoding="utf-8-sig")
        )
        del problem["objective"]
        problem["constraints"][0]["operator"] = "<"
        problem["foo"] = 1
        path = tmp_path / "schema_errors.json"
        path.write_text(json.dumps(problem))

        result = runner.invoke(app, [command, str(path)])

        assert result.exit_code == 2
        output = _output(result)
        assert f"Error: '{path}' is not a valid optimization problem." in output
        assert "Schema errors (3):" in output
        assert "[MISSING_FIELD] objective: Field required" in output
        assert (
            "[INVALID_FIELD_VALUE] constraints[0].operator: "
            "Input should be '==', '<=' or '>='"
        ) in output
        assert "[UNKNOWN_FIELD] foo: unknown field, not in the problem schema" in output
        # One action per error, on stderr (``_output`` may repeat stderr):
        # the three codes differ, so no action is shared.
        assert result.stderr.count("recommended action:") == 3
        assert result.stdout == ""
        # pydantic's own rendering never reaches the user.
        assert "input_value" not in output
        assert "pydantic.dev" not in output

    @pytest.mark.parametrize("command", ["validate", "solve", "recommend"])
    def test_a_shared_recommended_action_is_printed_once(self, tmp_path, command):
        """The reproduction from the 2026-12-15 user test report: three
        ``MISSING_FIELD`` errors carry the same action, shown under the
        first of them only."""
        path = tmp_path / "missing_fields.json"
        path.write_text('{"version":"1.0","variables":[{"name":"a","type":"binary"}]}')

        result = runner.invoke(app, [command, str(path)])

        assert result.exit_code == 2
        lines = result.stderr.splitlines()
        start = lines.index("Schema errors (3):")
        block = lines[start + 1 :]
        assert block[0] == "  [MISSING_FIELD] name: Field required"
        assert block[1].startswith("    recommended action: A field the problem schema")
        assert block[2:] == [
            "  [MISSING_FIELD] objective: Field required",
            "  [MISSING_FIELD] constraints: Field required; "
            'write "constraints": [] when the problem has none',
        ]

    def test_schema_error_never_echoes_the_submitted_value(self, tmp_path):
        problem = json.loads(
            (EXAMPLES_DIR / "knapsack.json").read_text(encoding="utf-8-sig")
        )
        problem["objective"]["linear_terms"][0]["coefficient"] = "SECRET_SENTINEL_123"
        path = tmp_path / "leaky.json"
        path.write_text(json.dumps(problem))

        result = runner.invoke(app, ["validate", str(path)])

        assert result.exit_code == 2
        output = _output(result)
        assert (
            "[INVALID_FIELD_VALUE] objective.linear_terms[0].coefficient: "
            "coefficient must be a number, not a string"
        ) in output
        assert "SECRET_SENTINEL_123" not in output

    def test_a_document_that_is_not_an_object_exits_2_without_a_path(self, tmp_path):
        path = tmp_path / "list.json"
        path.write_text("[]")

        result = runner.invoke(app, ["validate", str(path)])

        assert result.exit_code == 2
        assert (
            "[INVALID_FIELD_VALUE]: the problem must be a JSON object"
            in _output(result)
        )

    @pytest.mark.parametrize("command", ["validate", "solve", "recommend"])
    def test_json_mode_prints_the_result_model_on_a_schema_error(
        self, tmp_path, command
    ):
        # With --json a document that does not fit the schema is answered on
        # stdout with the command's own result model, built by the function
        # the MCP tool uses for the same document, and nothing on stderr.
        # The exit code stays 2, as without --json.
        path = tmp_path / "unknown_field.json"
        problem = json.loads(
            (EXAMPLES_DIR / "knapsack.json").read_text(encoding="utf-8-sig")
        )
        problem["foo"] = 1
        path.write_text(json.dumps(problem))

        result = runner.invoke(app, [command, str(path), "--json"])

        assert result.exit_code == 2
        assert result.stderr == ""
        payload = json.loads(result.stdout)
        errors = parse_problem(problem)
        assert [(error.code, error.path) for error in errors] == [
            ("UNKNOWN_FIELD", "foo")
        ]
        expected = {
            "validate": lambda: invalid_validation_result(errors),
            "recommend": lambda: invalid_recommendation_result(errors),
            "solve": lambda: invalid_solve_result(errors, time.perf_counter()),
        }[command]().model_dump(mode="json")
        if command == "solve":
            # The one field that is a measurement, not a function of the input.
            assert payload.pop("elapsed_ms") >= 0
            del expected["elapsed_ms"]
            assert payload["status"] == "invalid_problem"
        else:
            assert payload["valid"] is False
        assert payload == expected

    @pytest.mark.parametrize("command", ["validate", "solve", "recommend"])
    def test_json_mode_reports_every_schema_error(self, tmp_path, command):
        """The reproduction from the 2026-12-15 user test report: three
        missing fields come back as three structured errors, not as text."""
        path = tmp_path / "missing_fields.json"
        path.write_text('{"version":"1.0","variables":[{"name":"a","type":"binary"}]}')

        result = runner.invoke(app, [command, str(path), "--json"])

        assert result.exit_code == 2
        assert result.stderr == ""
        payload = json.loads(result.stdout)
        assert [(error["code"], error["path"]) for error in payload["errors"]] == [
            ("MISSING_FIELD", "name"),
            ("MISSING_FIELD", "objective"),
            ("MISSING_FIELD", "constraints"),
        ]
        assert all(error["recommended_action"] for error in payload["errors"])

    @pytest.mark.parametrize("command", ["validate", "solve", "recommend"])
    def test_json_mode_schema_error_wins_over_a_bad_backend_option(
        self, tmp_path, command
    ):
        # The document is checked before any option is applied, in both modes.
        path = tmp_path / "missing_fields.json"
        path.write_text('{"version":"1.0","variables":[]}')
        options = [] if command == "recommend" else ["--backend", "nope"]

        result = runner.invoke(app, [command, str(path), "--json", *options])

        assert result.exit_code == 2
        assert result.stderr == ""
        assert json.loads(result.stdout)["errors"]

    @pytest.mark.parametrize("command", ["validate", "solve", "recommend"])
    @pytest.mark.parametrize(
        ("content", "expected"),
        [
            (None, "cannot read"),
            (b'{"version": ', "is not valid JSON"),
            (b"\xff\xfe{\x00}\x00", "is not valid UTF-8"),
        ],
        ids=["missing-file", "invalid-json", "not-utf8"],
    )
    def test_json_mode_keeps_stdout_empty_when_there_is_no_document(
        self, tmp_path, command, content, expected
    ):
        # Unchanged by --json: with no document to report on there is no
        # result model to print, so it is one stderr line and exit 2.
        path = tmp_path / "input.json"
        if content is not None:
            path.write_bytes(content)

        result = runner.invoke(app, [command, str(path), "--json"])

        assert result.exit_code == 2
        assert result.stdout == ""
        assert result.stderr.startswith("Error: ")
        assert expected in result.stderr
        assert len(result.stderr.splitlines()) == 1

    @pytest.mark.parametrize("command", ["validate", "solve"])
    def test_json_mode_keeps_stdout_empty_on_an_unknown_backend(self, command):
        result = runner.invoke(
            app,
            [command, str(EXAMPLES_DIR / "knapsack.json"), "--json", "--backend", "nope"],
        )

        assert result.exit_code == 2
        assert result.stdout == ""
        assert result.stderr.startswith("Error: unknown backend 'nope'")

    def test_unknown_backend_override_exits_2(self):
        result = runner.invoke(
            app,
            ["validate", str(EXAMPLES_DIR / "knapsack.json"), "--backend", "nosuch"],
        )
        assert result.exit_code == 2

    def test_json_output_is_a_problem_validation_result(self):
        from annealbridge.validation import ProblemValidationResult

        result = runner.invoke(
            app,
            [
                "validate",
                str(EXAMPLES_DIR / "knapsack.json"),
                "--backend",
                "exact",
                "--json",
            ],
        )
        assert result.exit_code == 0
        parsed = ProblemValidationResult.model_validate_json(result.output)
        assert parsed.valid is True
        assert parsed.model_type == "bqm"
        assert isinstance(parsed.estimated_compiled_variables, int)

    def test_json_output_for_invalid_problem_exits_1(self, tmp_path):
        problem = json.loads((EXAMPLES_DIR / "knapsack.json").read_text())
        problem["variables"] = []
        path = tmp_path / "empty.json"
        path.write_text(json.dumps(problem))

        result = runner.invoke(app, ["validate", str(path), "--json"])

        assert result.exit_code == 1
        parsed = json.loads(result.output)
        assert parsed["valid"] is False
        assert "NO_VARIABLES" in [e["code"] for e in parsed["errors"]]

    def test_invalid_settings_exit_2(self, monkeypatch):
        monkeypatch.setenv("ANNEALBRIDGE_MAX_CONCURRENT_SOLVES", "-1")
        result = runner.invoke(app, ["validate", str(EXAMPLES_DIR / "knapsack.json")])
        assert result.exit_code == 2
        assert "Error: Invalid server settings" in _output(result)


class TestWallClockLimitOverride:
    """``--wall-clock-limit`` on ``solve`` and ``validate`` (batch 6 J, spec
    §2.2): it replaces ``solver.wall_clock_limit_seconds`` and the result goes
    through the same validation as the value written in the JSON. Only a
    value the schema refuses (``nan``, ``inf``) stops the CLI itself."""

    KNAPSACK = EXAMPLES_DIR / "knapsack.json"

    def _seeded(self, tmp_path, **solver) -> str:
        problem = json.loads(self.KNAPSACK.read_text())
        problem["solver"] = {
            "backend": "simulated_annealing",
            "seed": 7,
            "num_reads": 50,
            **solver,
        }
        path = tmp_path / "seeded.json"
        path.write_text(json.dumps(problem))
        return str(path)

    @pytest.mark.parametrize("command", ["solve", "validate"])
    def test_help_lists_the_option(self, command):
        result = runner.invoke(app, [command, "--help"])
        assert result.exit_code == 0
        text = _plain(result.output)
        assert "--wall-clock-limit" in text
        assert "SECONDS" in text

    def test_a_limit_that_is_not_reached_leaves_the_result_unchanged(self, tmp_path):
        path = self._seeded(tmp_path)

        plain = runner.invoke(app, ["solve", path, "--json"])
        limited = runner.invoke(
            app, ["solve", path, "--wall-clock-limit", "5", "--json"]
        )

        assert plain.exit_code == 0
        assert limited.exit_code == 0
        before = json.loads(plain.stdout)
        after = json.loads(limited.stdout)
        assert after["status"] == "success"
        assert after["solutions"] == before["solutions"]
        assert after["solutions"][0]["objective_value"] == 17
        assert after["wall_clock_limit_reached"] is False
        assert "WALL_CLOCK_LIMIT_REACHED" not in [w["code"] for w in after["warnings"]]

    @pytest.mark.parametrize("backend", ["simulated_annealing", "tabu"])
    def test_validate_accepts_it_on_an_interruptible_backend(self, backend):
        result = runner.invoke(
            app,
            [
                "validate",
                str(self.KNAPSACK),
                "--backend",
                backend,
                "--wall-clock-limit",
                "5",
                "--json",
            ],
        )
        assert result.exit_code == 0
        assert json.loads(result.stdout)["valid"] is True

    def test_the_option_replaces_the_value_in_the_json(self, tmp_path):
        # 0 in the file is refused; the override is what gets validated.
        path = self._seeded(tmp_path, wall_clock_limit_seconds=0)

        from_file = runner.invoke(app, ["validate", path, "--json"])
        overridden = runner.invoke(
            app, ["validate", path, "--wall-clock-limit", "2.5", "--json"]
        )

        assert from_file.exit_code == 1
        assert overridden.exit_code == 0
        assert json.loads(overridden.stdout)["valid"] is True

    @pytest.mark.parametrize("command", ["solve", "validate"])
    def test_a_backend_without_interrupt_is_refused_by_the_validator(self, command):
        # knapsack.json names exact, which declares supports_interrupt=False.
        result = runner.invoke(
            app, [command, str(self.KNAPSACK), "--wall-clock-limit", "5", "--json"]
        )

        assert result.exit_code == 1
        errors = json.loads(result.stdout)["errors"]
        assert [e["code"] for e in errors] == ["WALL_CLOCK_LIMIT_UNSUPPORTED"]
        assert errors[0]["path"] == "solver.wall_clock_limit_seconds"

    def test_the_human_report_shows_the_unsupported_error(self):
        result = runner.invoke(
            app, ["solve", str(self.KNAPSACK), "--wall-clock-limit", "5"]
        )

        assert result.exit_code == 1
        assert "Status:    invalid_problem" in result.output
        assert "[WALL_CLOCK_LIMIT_UNSUPPORTED] solver.wall_clock_limit_seconds:" in (
            result.output
        )

    @pytest.mark.parametrize("command", ["solve", "validate"])
    @pytest.mark.parametrize("value", ["0", "-1"])
    def test_zero_or_negative_reaches_the_validator(self, command, value):
        result = runner.invoke(
            app,
            [
                command,
                str(self.KNAPSACK),
                "--backend",
                "simulated_annealing",
                f"--wall-clock-limit={value}",
                "--json",
            ],
        )

        assert result.exit_code == 1
        errors = json.loads(result.stdout)["errors"]
        assert [e["code"] for e in errors] == ["INVALID_SOLVER_PREFERENCE"]
        assert errors[0]["path"] == "solver.wall_clock_limit_seconds"

    @pytest.mark.parametrize("command", ["solve", "validate"])
    @pytest.mark.parametrize("value", ["inf", "-inf", "nan"])
    @pytest.mark.parametrize("json_flag", [[], ["--json"]])
    def test_a_non_finite_value_names_the_option_and_exits_2(
        self, command, value, json_flag
    ):
        result = runner.invoke(
            app,
            [
                command,
                str(self.KNAPSACK),
                "--backend",
                "simulated_annealing",
                f"--wall-clock-limit={value}",
                *json_flag,
            ],
        )

        assert result.exit_code == 2
        # Like the other override and load errors: stderr only, even in
        # --json mode, and never mistaken for an unknown backend.
        assert result.stdout == ""
        text = _output(result)
        assert (
            f"Error: invalid --wall-clock-limit '{value}' "
            "(expected a finite number of seconds)"
        ) in text
        assert "unknown backend" not in text

    def test_a_non_number_is_a_usage_error(self):
        result = runner.invoke(
            app, ["solve", str(self.KNAPSACK), "--wall-clock-limit", "soon"]
        )
        assert result.exit_code == 2
        assert result.stdout == ""

    def test_recommend_has_no_such_option(self):
        # recommend ranks every backend and takes no --backend either.
        result = runner.invoke(
            app, ["recommend", str(self.KNAPSACK), "--wall-clock-limit", "5"]
        )
        assert result.exit_code == 2


class TestRecommend:
    """``annealbridge recommend`` (3a §25): a one-line delegation to
    ``service.recommend()``; exit 0 unless the problem itself is invalid."""

    def test_knapsack_table_matches_the_spec_example(self):
        result = runner.invoke(app, ["recommend", str(EXAMPLES_DIR / "knapsack.json")])

        assert result.exit_code == 0
        lines = result.output.splitlines()
        assert lines[0] == "Problem:   knapsack"
        assert lines[1] == (
            "Advisory:  recommendations only; `solve` uses solver.backend as given"
        )
        assert lines[2] == ""
        assert lines[3].split() == ["Rank", "Backend", "Usable", "Model", "Reasons"]
        rows = [line.split() for line in lines[4:12]]
        assert [row[1] for row in rows] == [
            "exact",
            "simulated_annealing",
            "tabu",
            "simulated_bifurcation",
            "leap_hybrid_cqm",
            "dwave_qpu",
            "leap_hybrid_bqm",
            "fujitsu_da",
        ]
        assert [row[0] for row in rows] == ["1", "2", "3", "4", "5", "6", "7", "8"]
        assert [row[2] for row in rows] == [
            "yes",
            "yes",
            "yes",
            "yes",
            "no",
            "no",
            "no",
            "no",
        ]
        assert [row[3] for row in rows] == [
            "bqm",
            "bqm",
            "bqm",
            "bqm",
            "cqm",
            "bqm",
            "bqm",
            "bqm",
        ]
        assert lines[4].endswith("R_EXACT_FITS")
        assert lines[5].endswith("R_LOCAL_HEURISTIC")
        # Same tier as the other local heuristics; the knapsack has a hard
        # constraint on the bqm path, so the declared penalty weakness of the
        # dense-matrix backend (2026-09-17 structure fit) is what puts it
        # last of the three, with the reason spelled out.
        assert lines[6].endswith("R_LOCAL_HEURISTIC")
        assert lines[7].endswith("R_LOCAL_HEURISTIC, R_PENALTY_WEAKNESS")
        assert "R_UNUSABLE, R_NATIVE_CONSTRAINTS   [REMOTE_DISABLED]" in lines[8]
        assert "R_UNUSABLE, R_REMOTE   [REMOTE_DISABLED]" in lines[9]
        assert "R_UNUSABLE, R_REMOTE, R_SINGLE_SAMPLE   [REMOTE_DISABLED]" in lines[10]
        assert "R_UNUSABLE, R_REMOTE   [REMOTE_DISABLED]" in lines[11]
        assert len(lines) == 12

    def test_json_output_is_a_recommendation_result(self):
        from annealbridge.validation import BackendRecommendationResult

        result = runner.invoke(
            app, ["recommend", str(EXAMPLES_DIR / "knapsack.json"), "--json"]
        )

        assert result.exit_code == 0
        parsed = BackendRecommendationResult.model_validate_json(result.output)
        assert parsed.valid is True
        assert parsed.recommendations[0].backend == "exact"
        assert [e.rank for e in parsed.recommendations] == [1, 2, 3, 4, 5, 6, 7, 8]

    def test_invalid_problem_exits_1_with_errors(self, tmp_path):
        problem = json.loads((EXAMPLES_DIR / "knapsack.json").read_text())
        problem["constraints"][0]["terms"][0]["variable"] = "ghost"
        path = tmp_path / "broken.json"
        path.write_text(json.dumps(problem))

        result = runner.invoke(app, ["recommend", str(path)])

        assert result.exit_code == 1
        assert "Valid:     no" in result.output
        assert "[UNKNOWN_VARIABLE]" in result.output
        assert "Rank" not in result.output

    def test_invalid_problem_json_exits_1(self, tmp_path):
        problem = json.loads((EXAMPLES_DIR / "knapsack.json").read_text())
        problem["variables"] = []
        path = tmp_path / "empty.json"
        path.write_text(json.dumps(problem))

        result = runner.invoke(app, ["recommend", str(path), "--json"])

        assert result.exit_code == 1
        parsed = json.loads(result.output)
        assert parsed["valid"] is False
        assert parsed["recommendations"] == []

    def test_missing_file_exits_2(self, tmp_path):
        result = runner.invoke(app, ["recommend", str(tmp_path / "nope.json")])
        assert result.exit_code == 2
        assert "cannot read" in _output(result)


class TestExportSchema:
    def test_outputs_problem_json_schema(self):
        result = runner.invoke(app, ["export-schema"])
        assert result.exit_code == 0
        schema = json.loads(result.output)
        assert "properties" in schema
        assert "variables" in schema["properties"]


class TestInvalidSettings:
    """A bad ANNEALBRIDGE_* value is a configuration error: a clear message
    on stderr and exit code 2, never a traceback."""

    @pytest.mark.parametrize(
        "args",
        [
            ["capabilities"],
            ["solve", str(EXAMPLES_DIR / "knapsack.json")],
        ],
        ids=["capabilities", "solve"],
    )
    def test_reports_the_variable_and_exits_2(self, monkeypatch, args):
        monkeypatch.setenv("ANNEALBRIDGE_MAX_CONCURRENT_SOLVES", "-1")

        result = runner.invoke(app, args)

        assert result.exit_code == 2
        text = _output(result)
        assert "Error: Invalid server settings" in text
        assert "ANNEALBRIDGE_MAX_CONCURRENT_SOLVES" in text
        assert "Traceback" not in text
        assert result.exception is None or isinstance(result.exception, SystemExit)

    @pytest.mark.parametrize(
        "args",
        [
            ["capabilities", "--json"],
            ["solve", str(EXAMPLES_DIR / "knapsack.json"), "--json"],
            ["validate", str(EXAMPLES_DIR / "knapsack.json"), "--json"],
            ["recommend", str(EXAMPLES_DIR / "knapsack.json"), "--json"],
        ],
        ids=["capabilities", "solve", "validate", "recommend"],
    )
    def test_json_mode_keeps_stdout_empty(self, monkeypatch, args):
        # Unchanged by --json: invalid settings are not a result about the
        # problem, so the message stays on stderr and stdout carries nothing.
        monkeypatch.setenv("ANNEALBRIDGE_MAX_CONCURRENT_SOLVES", "-1")

        result = runner.invoke(app, args)

        assert result.exit_code == 2
        assert result.stdout == ""
        assert result.stderr.startswith("Error: Invalid server settings")

    def test_export_schema_does_not_need_settings(self, monkeypatch):
        monkeypatch.setenv("ANNEALBRIDGE_MAX_CONCURRENT_SOLVES", "-1")

        result = runner.invoke(app, ["export-schema"])

        assert result.exit_code == 0


class TestVersion:
    """2026-09-15 consolidation: ``annealbridge --version`` prints the
    installed version and exits 0 before any command body, so no setting is
    ever read."""

    EXPECTED = f"annealbridge {metadata.version('annealbridge')}\n"

    def test_prints_the_installed_version(self):
        result = runner.invoke(app, ["--version"])

        assert result.exit_code == 0
        assert result.output == self.EXPECTED

    def test_works_even_with_invalid_settings(self, monkeypatch):
        monkeypatch.setenv("ANNEALBRIDGE_MAX_CONCURRENT_SOLVES", "0")

        result = runner.invoke(app, ["--version"])

        assert result.exit_code == 0
        assert result.output == self.EXPECTED

    def test_top_level_help_lists_it_and_keeps_the_description(self):
        result = runner.invoke(app, ["--help"])

        assert result.exit_code == 0
        help_text = _plain(result.output)
        assert "--version" in help_text
        assert "Show the version and exit." in help_text
        assert "Optimization Tool Middleware CLI" in help_text

    def test_no_command_is_still_an_error(self):
        result = runner.invoke(app, [])

        assert result.exit_code == 2
        assert "Missing command" in _output(result)


class TestMcpSubcommand:
    """``annealbridge mcp`` runs the MCP server through the same shim the
    ``annealbridge-mcp`` console script uses (2026-09-16 MCP Registry entry).

    The registry composes a package command as
    ``<runtimeHint> <runtimeArguments> <identifier> <packageArguments>``, and
    ``identifier`` must be the PyPI project name, so the server needs an entry
    point reachable as ``annealbridge mcp``.
    """

    def test_top_level_help_lists_it(self):
        result = runner.invoke(app, ["--help"])

        assert result.exit_code == 0
        assert "mcp" in _plain(result.output)

    def test_every_argument_reaches_the_server_parser(self, monkeypatch):
        """Typer consumes none of them: unknown options, ``--help`` and
        ``--version`` included, are handed over verbatim."""
        calls: list[tuple] = []
        monkeypatch.setattr(
            "annealbridge.interfaces.mcp_entrypoint.run",
            lambda argv, prog: calls.append((list(argv), prog)),
        )

        result = runner.invoke(
            app, ["mcp", "--transport", "streamable-http", "--port", "9000"]
        )

        assert result.exit_code == 0
        assert calls == [
            (["--transport", "streamable-http", "--port", "9000"], "annealbridge mcp")
        ]

    def test_no_arguments_delegates_with_an_empty_list(self, monkeypatch):
        calls: list[tuple] = []
        monkeypatch.setattr(
            "annealbridge.interfaces.mcp_entrypoint.run",
            lambda argv, prog: calls.append((list(argv), prog)),
        )

        result = runner.invoke(app, ["mcp"])

        assert result.exit_code == 0
        assert calls == [([], "annealbridge mcp")]

    def test_help_comes_from_the_server_and_lists_its_options(self):
        """Not Typer's help: the subcommand must document the same
        ``--transport`` / ``--host`` / ``--port`` as ``annealbridge-mcp``."""
        result = runner.invoke(app, ["mcp", "--help"])

        assert result.exit_code == 0
        text = _plain(result.output)
        assert "annealbridge mcp" in text
        for option in ("--transport", "--host", "--port"):
            assert option in text

    def test_version_is_answered_by_the_server(self):
        result = runner.invoke(app, ["mcp", "--version"])

        assert result.exit_code == 0
        assert result.output == TestVersion.EXPECTED


class TestRenderInfeasibleAttempts:
    """3a §16.4: an attempt without a hard penalty prints ``penalty=-``."""

    def _render(self, penalty, infeasibility=None):
        problem = OptimizationProblem.model_validate_json(
            (EXAMPLES_DIR / "knapsack.json").read_text(encoding="utf-8")
        )
        result = SolveResult(
            status="infeasible",
            backend="simulated_annealing",
            objective_direction="maximize",
            solutions=[],
            attempts=[
                SolveAttempt(
                    attempt=1,
                    penalty=penalty,
                    samples_received=10,
                    unique_samples=4,
                    feasible_samples=0,
                )
            ],
            infeasibility=infeasibility,
            message="No feasible solution found",
        )
        return _render_human(problem, result)

    @staticmethod
    def _diagnostics() -> InfeasibilityDiagnostics:
        return InfeasibilityDiagnostics(
            closest_candidate=ClosestCandidate(
                variables={"x2": 0, "x1": 0, "x3": 1},  # deliberately unsorted
                hard_violation_total=2.0,
                constraint_evaluations=[],
            ),
            hard_violation_rates=[
                HardViolationRate(
                    constraint_id="all_three",
                    violated_candidates=7,
                    candidates=8,
                    violated_fraction=0.875,
                ),
                HardViolationRate(
                    constraint_id="budget",
                    violated_candidates=6,
                    candidates=8,
                    violated_fraction=0.75,
                ),
            ],
        )

    def test_none_penalty_prints_a_dash(self):
        text = self._render(None)

        assert "attempt 1: penalty=-, samples=10, unique=4, feasible=0" in text

    def test_float_penalty_still_prints_the_number(self):
        text = self._render(62.0)

        assert "attempt 1: penalty=62, samples=10, unique=4, feasible=0" in text

    def test_diagnostics_print_the_closest_candidate_and_the_rates(self):
        text = self._render(None, self._diagnostics())
        lines = text.splitlines()
        header = "Closest candidate (hard violation total 2):"

        assert header in lines
        # Name-sorted, like the success block's variable listing.
        start = lines.index(header) + 1
        assert lines[start : start + 3] == ["  x1 = 0", "  x2 = 0", "  x3 = 1"]
        assert lines[start + 3] == "Hard constraint violation rates:"
        # 0.875 and 0.75 through _format_number: no trailing ".0" on 75.
        assert lines[start + 4 : start + 6] == [
            "  all_three: 7 / 8 (87.5%)",
            "  budget: 6 / 8 (75%)",
        ]
        # Between the proven line and the message, as spec'd.
        assert lines[lines.index(header) - 1] == "Infeasibility proven: no"
        assert lines[start + 6] == "No feasible solution found"

    def test_without_diagnostics_nothing_extra_is_printed(self):
        text = self._render(None)

        assert "Closest candidate" not in text
        assert "Hard constraint violation rates" not in text


class TestRenderHumanErrorsAndWarnings:
    """Review F-13d / F-22: every human-mode status renders its structured
    errors through the single ``_render_errors`` helper, and warnings are
    never silently dropped."""

    @staticmethod
    def _problem() -> OptimizationProblem:
        return OptimizationProblem.model_validate_json(
            (EXAMPLES_DIR / "knapsack.json").read_text(encoding="utf-8")
        )

    def _render(self, **overrides) -> str:
        fields = {
            "backend": "simulated_annealing",
            "objective_direction": "maximize",
            "solutions": [],
            "attempts": [],
        }
        fields.update(overrides)
        return _render_human(self._problem(), SolveResult(**fields))

    def test_solver_error_renders_code_and_recommended_action(self):
        text = self._render(
            status="solver_error",
            message="sampler exploded",
            errors=[
                SolveError(
                    code="SOLVER_ERROR",
                    message="sampler exploded",
                    recommended_action="retry with fewer reads",
                )
            ],
        )

        assert "Solver error (1):" in text
        assert "[SOLVER_ERROR]: sampler exploded" in text
        assert "recommended action: retry with fewer reads" in text

    def test_repeated_recommended_action_is_printed_under_its_first_item_only(
        self,
    ):
        # A, B, A again, then one with no action: every item keeps its line
        # and its order; A's action is not repeated, B's is unaffected.
        text = self._render(
            status="invalid_problem",
            errors=[
                SolveError(code="A", path="x", message="one", recommended_action="fix a"),
                SolveError(code="B", path="y", message="two", recommended_action="fix b"),
                SolveError(code="A", path="z", message="three", recommended_action="fix a"),
                SolveError(code="C", message="four"),
            ],
        )

        lines = text.splitlines()
        start = lines.index("Validation errors (4):")
        assert lines[start + 1 :] == [
            "  [A] x: one",
            "    recommended action: fix a",
            "  [B] y: two",
            "    recommended action: fix b",
            "  [A] z: three",
            "  [C]: four",
        ]

    def test_recommended_action_is_deduplicated_per_block_not_across_blocks(self):
        # Errors and warnings are separate blocks: each prints the action it
        # carries even when the other block already did.
        shared = "do the same thing"
        text = self._render(
            status="invalid_problem",
            errors=[SolveError(code="A", message="one", recommended_action=shared)],
            warnings=[
                SolveError(code="W", message="two", recommended_action=shared),
                SolveError(code="W", message="three", recommended_action=shared),
            ],
        )

        assert text.count(f"    recommended action: {shared}") == 2
        lines = text.splitlines()
        start = lines.index("Warnings (2):")
        assert lines[start + 1 :] == [
            "  [W]: two",
            f"    recommended action: {shared}",
            "  [W]: three",
        ]

    def test_solver_error_without_errors_keeps_the_message_fallback(self):
        text = self._render(status="solver_error", message="sampler exploded")

        assert "Solver error: sampler exploded" in text
        assert "Solver error (" not in text

    def test_solver_error_without_errors_or_message_says_unknown(self):
        text = self._render(status="solver_error")

        assert "Solver error: unknown error" in text

    def test_invalid_problem_renders_the_recommended_action(self):
        text = self._render(
            status="invalid_problem",
            backend=None,
            errors=[
                SolveError(
                    code="UNKNOWN_VARIABLE",
                    path="constraints[0].terms[0].variable",
                    message="unknown variable 'ghost'",
                    recommended_action="declare the variable or fix the name",
                )
            ],
        )

        assert "Validation errors (1):" in text
        assert (
            "[UNKNOWN_VARIABLE] constraints[0].terms[0].variable: "
            "unknown variable 'ghost'" in text
        )
        assert "recommended action: declare the variable or fix the name" in text

    def test_resource_limit_exceeded_keeps_its_own_title(self):
        text = self._render(
            status="resource_limit_exceeded",
            errors=[
                SolveError(code="TOO_MANY_VARIABLES", message="24 variables max")
            ],
        )

        assert "Resource limit errors (1):" in text
        assert "[TOO_MANY_VARIABLES]: 24 variables max" in text

    def test_warnings_are_rendered_after_a_successful_solve(self):
        text = self._render(
            status="success",
            backend="exact",
            solutions=[
                Solution(
                    rank=1,
                    variables={"x": 1},
                    objective_value=3.0,
                    soft_violation_score=0.0,
                    ranking_score=3.0,
                    energy=None,
                    sample_count=1,
                    hard_constraints_satisfied=True,
                    constraint_evaluations=[],
                )
            ],
            warnings=[
                SolveError(
                    code="SEED_IGNORED",
                    path="solver.seed",
                    message="seed is ignored",
                    recommended_action="drop solver.seed",
                )
            ],
        )

        assert "Warnings (1):" in text
        assert "[SEED_IGNORED] solver.seed: seed is ignored" in text
        assert "recommended action: drop solver.seed" in text

    def test_warnings_are_rendered_for_an_infeasible_result(self):
        text = self._render(
            status="infeasible",
            message="No feasible solution found",
            warnings=[
                SolveError(code="PENALTY_CAPPED", message="penalty hit the ceiling")
            ],
        )

        assert "Warnings (1):" in text
        assert "[PENALTY_CAPPED]: penalty hit the ceiling" in text


class TestRenderPostprocess:
    """Postprocess spec 2026-09-23: the report names a post-processed rank 1
    and summarises each infeasible attempt's post-processing; a solve that
    leaves it off reads exactly as before."""

    @staticmethod
    def _problem() -> OptimizationProblem:
        return OptimizationProblem.model_validate_json(
            (EXAMPLES_DIR / "knapsack.json").read_text(encoding="utf-8")
        )

    def _success(self, source: str) -> str:
        result = SolveResult(
            status="success",
            backend="simulated_annealing",
            objective_direction="maximize",
            solutions=[
                Solution(
                    rank=1,
                    variables={"x": 1},
                    objective_value=3.0,
                    soft_violation_score=0.0,
                    ranking_score=3.0,
                    energy=None,
                    sample_count=0,
                    source=source,
                    hard_constraints_satisfied=True,
                    constraint_evaluations=[],
                )
            ],
            attempts=[],
        )
        return _render_human(self._problem(), result)

    def _infeasible(self, postprocess: PostprocessStats | None) -> str:
        result = SolveResult(
            status="infeasible",
            backend="simulated_annealing",
            objective_direction="maximize",
            solutions=[],
            attempts=[
                SolveAttempt(
                    attempt=1,
                    penalty=62.0,
                    samples_received=10,
                    unique_samples=4,
                    feasible_samples=0,
                    postprocess=postprocess,
                    postprocess_ms=None if postprocess is None else 1.5,
                )
            ],
            message="No feasible solution found",
        )
        return _render_human(self._problem(), result)

    @staticmethod
    def _stats(limit_reached: list[str]) -> PostprocessStats:
        return PostprocessStats(
            candidates_selected=4,
            repair_attempted=4,
            repair_succeeded=0,
            local_search_started=0,
            local_search_improved=0,
            new_candidates=0,
            feasible_added=0,
            limit_reached=limit_reached,
        )

    @pytest.mark.parametrize(
        "source", ["repaired", "local_search", "repaired_local_search"]
    )
    def test_a_post_processed_rank_1_names_its_source(self, source):
        lines = self._success(source).splitlines()

        line = f"  source:  {source} (post-processing)"
        assert line in lines
        # Right after the scores, before the variable listing.
        assert lines[lines.index(line) - 1] == "  soft violation score:  0"
        assert lines[lines.index(line) + 1] == "  x = 1"

    def test_a_solver_rank_1_prints_no_source_line(self):
        text = self._success("solver")

        assert "source:" not in text
        assert "post-processing" not in text

    def test_an_infeasible_attempt_summarises_its_post_processing(self):
        lines = self._infeasible(self._stats([])).splitlines()
        attempt = "  attempt 1: penalty=62, samples=10, unique=4, feasible=0"

        assert lines[lines.index(attempt) + 1] == (
            "    post-processing: selected=4, repaired=0/4, improved=0/0"
        )

    def test_the_summary_names_the_ceilings_it_stopped_at(self):
        text = self._infeasible(self._stats(["evaluations", "steps"]))

        assert (
            "    post-processing: selected=4, repaired=0/4, improved=0/0, "
            "stopped at: evaluations, steps"
        ) in text.splitlines()

    def test_without_post_processing_the_attempt_line_stands_alone(self):
        lines = self._infeasible(None).splitlines()
        attempt = "  attempt 1: penalty=62, samples=10, unique=4, feasible=0"

        assert not any("post-processing" in line for line in lines)
        assert lines[lines.index(attempt) + 1] == "Infeasibility proven: no"


class TestRenderVariables:
    """CLI UX 2026-12: the report lists variables in natural name order, and
    ``solve --nonzero`` leaves out the zero-valued ones with a count; the
    ``--json`` output is untouched by either."""

    # The timing fields a solve measures, which differ between two runs of
    # the same problem: the result's own wall clock and each attempt's
    # per-phase timings.
    _TIMING_KEYS = frozenset(
        {"elapsed_ms", "validate_ms", "compile_ms", "solve_ms", "postprocess_ms"}
    )

    @staticmethod
    def _problem() -> OptimizationProblem:
        return OptimizationProblem.model_validate_json(
            (EXAMPLES_DIR / "knapsack.json").read_text(encoding="utf-8")
        )

    def _success(self, variables: dict[str, int], **kwargs) -> str:
        result = SolveResult(
            status="success",
            backend="exact",
            objective_direction="maximize",
            solutions=[
                Solution(
                    rank=1,
                    variables=variables,
                    objective_value=3.0,
                    soft_violation_score=0.0,
                    ranking_score=3.0,
                    energy=None,
                    sample_count=1,
                    hard_constraints_satisfied=True,
                    constraint_evaluations=[],
                )
            ],
            attempts=[],
        )
        return _render_human(self._problem(), result, **kwargs)

    def _infeasible(self, variables: dict[str, int], **kwargs) -> str:
        result = SolveResult(
            status="infeasible",
            backend="simulated_annealing",
            objective_direction="maximize",
            solutions=[],
            attempts=[
                SolveAttempt(
                    attempt=1,
                    penalty=62.0,
                    samples_received=10,
                    unique_samples=4,
                    feasible_samples=0,
                )
            ],
            infeasibility=InfeasibilityDiagnostics(
                closest_candidate=ClosestCandidate(
                    variables=variables,
                    hard_violation_total=2.0,
                    constraint_evaluations=[],
                ),
                hard_violation_rates=[
                    HardViolationRate(
                        constraint_id="budget",
                        violated_candidates=6,
                        candidates=8,
                        violated_fraction=0.75,
                    )
                ],
            ),
            message="No feasible solution found",
        )
        return _render_human(self._problem(), result, **kwargs)

    @staticmethod
    def _success_listing(text: str) -> list[str]:
        """The lines between the scores and the blank line before the
        hard-constraint summary: the variable listing."""
        lines = text.splitlines()
        start = lines.index("  soft violation score:  0") + 1
        end = lines.index("Hard constraints: 0 / 0 satisfied")
        assert lines[end - 1] == ""
        return lines[start : end - 1]

    @staticmethod
    def _closest_listing(text: str) -> list[str]:
        lines = text.splitlines()
        start = lines.index("Closest candidate (hard violation total 2):") + 1
        end = lines.index("Hard constraint violation rates:")
        return lines[start:end]

    # --- natural order -------------------------------------------------

    def test_digit_runs_compare_by_value(self):
        text = self._success({"p0_s10": 0, "p0_s2": 1, "p0_s1": 0, "p1_s0": 1})

        assert self._success_listing(text) == [
            "  p0_s1 = 0",
            "  p0_s2 = 1",
            "  p0_s10 = 0",
            "  p1_s0 = 1",
        ]

    def test_every_digit_run_compares_by_value(self):
        text = self._success({"x10_2": 1, "x2_10": 1, "x2_9": 1, "x1_1": 1})

        assert self._success_listing(text) == [
            "  x1_1 = 1",
            "  x2_9 = 1",
            "  x2_10 = 1",
            "  x10_2 = 1",
        ]

    def test_text_names_keep_the_case_sensitive_string_order(self):
        text = self._success({"b": 1, "a": 1, "B": 1})

        assert self._success_listing(text) == ["  B = 1", "  a = 1", "  b = 1"]

    def test_equal_keys_are_ordered_by_name_whatever_the_input_order(self):
        names = ("x01", "x1", "x001")
        for order in itertools.permutations(names):
            text = self._success({name: 1 for name in order})

            assert self._success_listing(text) == [
                "  x001 = 1",
                "  x01 = 1",
                "  x1 = 1",
            ]

    def test_natural_key_and_variable_lines_directly(self):
        assert sorted(["p0_s10", "p0_s2"], key=_natural_key) == ["p0_s2", "p0_s10"]
        assert _natural_key("x01") == (("x", 1, ""), "x01")
        assert _variable_lines({"b": 0, "a": 2}, nonzero=False) == [
            "  a = 2",
            "  b = 0",
        ]
        assert _variable_lines({"b": 0, "a": 2}, nonzero=True) == [
            "  a = 2",
            "  (1 variable with value 0 not shown)",
        ]

    # --- --nonzero -----------------------------------------------------

    def test_by_default_every_variable_is_listed(self):
        text = self._success({"x1": 0, "x2": 1, "x3": 0})

        assert self._success_listing(text) == ["  x1 = 0", "  x2 = 1", "  x3 = 0"]
        assert "not shown" not in text

    def test_nonzero_lists_only_non_zero_values_and_counts_the_rest(self):
        text = self._success(
            {"x1": 0, "x2": 1, "n3": 3, "neg": -2, "x4": 0, "x5": 0},
            nonzero=True,
        )

        # The count line closes the listing, right before the blank line
        # and the hard-constraint summary (checked by _success_listing).
        assert self._success_listing(text) == [
            "  n3 = 3",
            "  neg = -2",
            "  x2 = 1",
            "  (3 variables with value 0 not shown)",
        ]

    def test_one_hidden_variable_is_counted_in_the_singular(self):
        text = self._success({"x1": 0, "x2": 1}, nonzero=True)

        assert self._success_listing(text) == [
            "  x2 = 1",
            "  (1 variable with value 0 not shown)",
        ]

    def test_nonzero_without_zeros_reads_exactly_as_the_default(self):
        variables = {"x1": 1, "x2": 2}
        text = self._success(variables, nonzero=True)

        assert "not shown" not in text
        assert text == self._success(variables)
        assert text == self._success(variables, nonzero=False)

    def test_nonzero_with_only_zeros_prints_just_the_count(self):
        text = self._success({"x1": 0, "x2": 0, "x3": 0}, nonzero=True)

        assert self._success_listing(text) == ["  (3 variables with value 0 not shown)"]

    def test_the_closest_candidate_follows_the_same_rules(self):
        variables = {"x10": 1, "x2": 0, "x1": 1, "x3": 0}

        assert self._closest_listing(self._infeasible(variables)) == [
            "  x1 = 1",
            "  x2 = 0",
            "  x3 = 0",
            "  x10 = 1",
        ]
        text = self._infeasible(variables, nonzero=True)
        # The count line comes right before the violation rates.
        assert self._closest_listing(text) == [
            "  x1 = 1",
            "  x10 = 1",
            "  (2 variables with value 0 not shown)",
        ]
        assert "  budget: 6 / 8 (75%)" in text.splitlines()

    # --- end to end ----------------------------------------------------

    def test_solve_lists_every_variable_by_default(self):
        result = runner.invoke(app, ["solve", str(EXAMPLES_DIR / "knapsack.json")])

        assert result.exit_code == 0, _output(result)
        lines = result.output.splitlines()
        for line in ("  item_a = 1", "  item_b = 0", "  item_c = 1", "  item_d = 0"):
            assert line in lines
        assert "not shown" not in result.output

    def test_solve_nonzero_hides_the_zero_valued_variables(self):
        result = runner.invoke(
            app, ["solve", str(EXAMPLES_DIR / "knapsack.json"), "--nonzero"]
        )

        assert result.exit_code == 0, _output(result)
        lines = result.output.splitlines()
        assert "  item_a = 1" in lines
        assert "  item_c = 1" in lines
        assert not any(line.startswith(("  item_b =", "  item_d =")) for line in lines)
        assert "  (2 variables with value 0 not shown)" in lines

    @classmethod
    def _without_timings(cls, value):
        """``value`` with every measured timing field removed, at any depth."""
        if isinstance(value, dict):
            return {
                key: cls._without_timings(item)
                for key, item in value.items()
                if key not in cls._TIMING_KEYS
            }
        if isinstance(value, list):
            return [cls._without_timings(item) for item in value]
        return value

    def test_nonzero_has_no_effect_on_the_json_output(self):
        path = str(EXAMPLES_DIR / "knapsack.json")
        plain = runner.invoke(app, ["solve", path, "--json"])
        flagged = runner.invoke(app, ["solve", path, "--json", "--nonzero"])

        assert plain.exit_code == 0, _output(plain)
        assert flagged.exit_code == 0, _output(flagged)
        plain_payload = json.loads(plain.stdout)
        flagged_payload = json.loads(flagged.stdout)
        # The timing fields really are there, so removing them is not vacuous.
        assert "elapsed_ms" in plain_payload
        assert "solve_ms" in plain_payload["attempts"][0]
        assert self._without_timings(plain_payload) == self._without_timings(
            flagged_payload
        )
        # The variables keep the order the result model gives them: the
        # natural order of the human report does not reach the JSON.
        order = list(plain_payload["solutions"][0]["variables"])
        assert list(flagged_payload["solutions"][0]["variables"]) == order
        assert order == ["item_a", "item_b", "item_c", "item_d"]

    def test_the_json_output_keeps_the_declared_variable_order(self, tmp_path):
        # Declared as x10 then x2: the report reorders them, the JSON does not.
        problem = {
            "version": "1.0",
            "name": "order",
            "variables": [
                {"name": "x10", "type": "binary"},
                {"name": "x2", "type": "binary"},
            ],
            "objective": {
                "direction": "maximize",
                "linear_terms": [
                    {"variable": "x10", "coefficient": 1},
                    {"variable": "x2", "coefficient": 1},
                ],
            },
            "constraints": [],
            "solver": {"backend": "exact"},
        }
        path = tmp_path / "order.json"
        path.write_text(json.dumps(problem))

        report = runner.invoke(app, ["solve", str(path)])
        as_json = runner.invoke(app, ["solve", str(path), "--json"])

        assert report.exit_code == 0, _output(report)
        lines = report.output.splitlines()
        assert lines.index("  x2 = 1") < lines.index("  x10 = 1")
        assert as_json.exit_code == 0, _output(as_json)
        solution = json.loads(as_json.stdout)["solutions"][0]
        assert list(solution["variables"]) == ["x10", "x2"]

    def test_only_solve_offers_the_flag(self):
        assert "--nonzero" in _plain(runner.invoke(app, ["solve", "--help"]).output)
        for command in ("validate", "recommend"):
            help_text = _plain(runner.invoke(app, [command, "--help"]).output)

            assert "--nonzero" not in help_text
