"""Mock tests for FujitsuDABackend (Phase 3b spec §20, §26.5).

Never talks to the real Digital Annealer: a scripted
:class:`~tests.fakes.FakeDATransport` is injected through the backend's
only network seam, and ``clock`` / ``sleep`` are injected so the polling
loop is exercised without waiting. Every request the backend makes is
recorded, so the tests assert on the exact wire shape (URL, headers,
``binary_polynomial`` terms) as well as on the classification of every
row of the §20.8 failure table.

``FUJITSU_DA_API_KEY`` is deliberately a value that no redaction *pattern*
matches (see :data:`FAKE_KEY`), so "the key never leaks" can only pass
because ``redact`` masks the live environment value.
"""

import http.client
import json
import logging
import sys
import traceback
import urllib.error
import urllib.parse

import numpy as np
import pydantic
import pytest

import annealbridge.solvers.fujitsu_da as fujitsu_da
import annealbridge.solvers.metadata as metadata_module
from annealbridge.compiler import BQMCompiler
from annealbridge.exceptions import SolverExecutionError
from annealbridge.models import (
    CompiledProblem,
    FujitsuDAOptions,
    OptimizationProblem,
    SolveResult,
    SolverExecutionMetadata,
    SolverPreferences,
)
from annealbridge.models.error_catalog import RETRYABLE_CODES
from annealbridge.orchestration import OptimizationService
from annealbridge.solvers import (
    AvailabilityStatus,
    ExactSolverBackend,
    FujitsuDABackend,
    SolverCapabilities,
)
from annealbridge.solvers.fujitsu_da import (
    DEFAULT_BASE_URL,
    REASON_API_KEY_MISSING,
    REASON_URL_NOT_HTTPS,
    SOLVER_ID,
)
from annealbridge.solvers.metadata import redact
from tests.fakes import (
    FAKE_JOB_ID,
    FakeDATransport,
    FakeSolution,
    bits_solution,
    json_response,
)
from tests.remote_mock.conftest import make_problem
from tests.remote_mock.test_credential_leak import assert_no_key_fragment
from tests.remote_mock.test_service_remote_flow import (
    assert_actions_present,
    make_service,
    make_zero_infeasible_problem,
)

# Not matched by any pattern in ``_REDACTION_PATTERNS``: masking it can only
# come from the live environment-variable candidate. Never a real key.
FAKE_KEY = "fujitsu-fake-api-key-Z9Z9-0001"

SUBMIT_PATH = "/v4/async/qubo/solve"
RESULT_PATH = f"/v4/async/jobs/result/{FAKE_JOB_ID}"
CANCEL_PATH = "/v4/async/jobs/cancel"

PROBLEM_NAME = "remote mock problem"


def set_key(monkeypatch, key: str = FAKE_KEY) -> str:
    monkeypatch.setenv("FUJITSU_DA_API_KEY", key)
    return key


def make_compiled(**solver_overrides) -> CompiledProblem:
    """The shared 0/1 problem compiled for the DA backend (adds slack)."""
    return BQMCompiler().compile(
        make_problem(backend="fujitsu_da", **solver_overrides), hard_penalty=100.0
    )


def make_preferences(**options) -> SolverPreferences:
    """Preferences for the DA backend; no kwargs means no option block at all."""
    return SolverPreferences(
        backend="fujitsu_da",
        fujitsu_da=FujitsuDAOptions(**options) if options else None,
    )


def zero_rows(compiled: CompiledProblem, count: int = 1) -> list[FakeSolution]:
    """``count`` well-formed all-zero solutions with energies 0, 1, 2 …"""
    width = len(compiled.model.variables)
    return [bits_solution([0] * width, float(index)) for index in range(count)]


def make_backend(fake: FakeDATransport, **kwargs) -> tuple[FujitsuDABackend, list[float]]:
    """A backend wired to ``fake`` plus the list its ``sleep`` records into.

    ``clock`` is frozen at 0 so the polling deadline is never reached
    unless a test injects its own clock.
    """
    sleeps: list[float] = []
    kwargs.setdefault("clock", lambda: 0.0)
    backend = FujitsuDABackend(transport=fake, sleep=sleeps.append, **kwargs)
    return backend, sleeps


def solve(
    monkeypatch,
    fake: FakeDATransport,
    preferences: SolverPreferences | None = None,
    compiled: CompiledProblem | None = None,
    **kwargs,
):
    """Run one direct ``backend.solve()`` against the scripted transport."""
    set_key(monkeypatch)
    compiled = compiled if compiled is not None else make_compiled()
    backend, sleeps = make_backend(fake, **kwargs)
    return backend.solve(compiled, preferences or make_preferences()), sleeps


def expect_failure(monkeypatch, fake: FakeDATransport, **kwargs) -> SolverExecutionError:
    """Run a solve that must fail and return the raised error."""
    with pytest.raises(SolverExecutionError) as exc_info:
        solve(monkeypatch, fake, **kwargs)
    return exc_info.value


def expected_terms(bqm) -> list[dict]:
    """The ``binary_polynomial.terms`` the spec (§20.7 step 2) prescribes."""
    index_of = {variable: index for index, variable in enumerate(bqm.variables)}
    terms = [
        {"coefficient": float(bqm.linear[variable]), "polynomials": [index_of[variable]]}
        for variable in bqm.variables
    ]
    terms += [
        {"coefficient": float(bias), "polynomials": [index_of[u], index_of[v]]}
        for (u, v), bias in bqm.quadratic.items()
    ]
    terms.append({"coefficient": float(bqm.offset), "polynomials": []})
    return terms


def make_da_service(fake: FakeDATransport, **policy_kwargs) -> OptimizationService:
    """A service holding exactly one DA backend wired to ``fake``."""
    backend, _ = make_backend(fake)
    policy_kwargs.setdefault("allow_remote", True)
    return make_service(backend, "fujitsu_da", **policy_kwargs)


class TestCapabilities:
    """§20.1: what the backend declares about itself."""

    def test_capability_fields(self):
        capabilities = FujitsuDABackend().capabilities

        assert isinstance(capabilities, SolverCapabilities)
        assert capabilities.name == "fujitsu_da"
        assert capabilities.remote is True
        assert capabilities.heuristic is True
        assert capabilities.exhaustive is False
        assert capabilities.supports_seed is False
        assert capabilities.supports_num_reads is False
        assert capabilities.supports_time_limit is True
        assert capabilities.supported_model_types == ["bqm"]
        assert capabilities.returns_multiple_samples is True
        assert capabilities.requires_embedding is False
        assert capabilities.supports_num_sweeps is False

    def test_declared_parameter_limits(self):
        capabilities = FujitsuDABackend().capabilities

        assert [
            (limit.preference, limit.limit, limit.error_code)
            for limit in capabilities.parameter_limits
        ] == [("fujitsu_da.time_limit_seconds", "time_seconds", "REMOTE_TIME_LIMIT")]

    def test_description_names_the_credential(self):
        assert "API key" in FujitsuDABackend().capabilities.description

    def test_properties_alias_capabilities(self):
        backend = FujitsuDABackend()

        assert backend.name == backend.capabilities.name
        assert backend.is_exhaustive == backend.capabilities.exhaustive

    def test_no_third_party_http_package_is_imported(self):
        # §20.4: HTTP goes through the standard library only. The backend
        # module is imported at the top of this file, so by the time this
        # runs the import has happened.
        assert "annealbridge.solvers.fujitsu_da" in sys.modules
        assert "requests" not in sys.modules
        assert "httpx" not in sys.modules


class TestRequestShape:
    """§20.7 step 2 / §26.5: the exact bytes that go on the wire."""

    def test_default_base_url_and_submit_path(self, monkeypatch):
        fake = FakeDATransport(solutions=zero_rows(make_compiled()))

        solve(monkeypatch, fake)

        assert fake.submit_request.url == f"{DEFAULT_BASE_URL}{SUBMIT_PATH}"

    def test_url_env_overrides_the_base_and_loses_its_trailing_slash(self, monkeypatch):
        monkeypatch.setenv("FUJITSU_DA_URL", "https://example.test/da/")
        fake = FakeDATransport(solutions=zero_rows(make_compiled()))

        solve(monkeypatch, fake)

        assert fake.submit_request.url == f"https://example.test/da{SUBMIT_PATH}"

    def test_headers_are_exactly_the_three_declared_ones(self, monkeypatch):
        fake = FakeDATransport(solutions=zero_rows(make_compiled()))

        solve(monkeypatch, fake)

        headers = fake.submit_request.headers
        assert set(headers) == {"X-Api-Key", "Content-Type", "Accept"}
        assert "X-Access-Token" not in headers
        assert headers["X-Api-Key"] == FAKE_KEY
        assert headers["Content-Type"] == "application/json"
        assert headers["Accept"] == "application/json"

    def test_every_request_carries_the_same_headers(self, monkeypatch):
        fake = FakeDATransport(solutions=zero_rows(make_compiled()))

        solve(monkeypatch, fake)

        assert fake.requests
        for recorded in fake.requests:
            assert set(recorded.headers) == {"X-Api-Key", "Content-Type", "Accept"}

    def test_binary_polynomial_matches_the_bqm_term_by_term(self, monkeypatch):
        compiled = make_compiled()
        fake = FakeDATransport(solutions=zero_rows(compiled))

        solve(monkeypatch, fake, compiled=compiled)

        terms = fake.submit_request.json["binary_polynomial"]["terms"]
        assert terms == expected_terms(compiled.model)

    def test_zero_bias_variables_and_the_offset_are_still_sent(self, monkeypatch):
        compiled = make_compiled()
        fake = FakeDATransport(solutions=zero_rows(compiled))

        solve(monkeypatch, fake, compiled=compiled)

        terms = fake.submit_request.json["binary_polynomial"]["terms"]
        linear = [term for term in terms if len(term["polynomials"]) == 1]
        constant = [term for term in terms if term["polynomials"] == []]
        # One linear term per variable, zero biases included, plus exactly
        # one constant term even when the offset is 0.
        assert len(linear) == len(compiled.model.variables)
        assert [term["polynomials"][0] for term in linear] == list(
            range(len(compiled.model.variables))
        )
        assert len(constant) == 1
        assert constant[0]["coefficient"] == float(compiled.model.offset)

    def test_time_limit_sec_is_the_resolved_value(self, monkeypatch):
        compiled = make_compiled()
        preferences = make_preferences(time_limit_seconds=42)
        fake = FakeDATransport(solutions=zero_rows(compiled))
        set_key(monkeypatch)
        backend, _ = make_backend(fake)

        backend.solve(compiled, preferences)

        expected = backend.resolve_time_limit(compiled, preferences)
        assert fake.submit_request.json["fujitsuDA3"]["time_limit_sec"] == int(expected)
        assert expected == 42.0

    def test_unset_options_are_omitted_and_only_the_default_time_limit_is_sent(
        self, monkeypatch
    ):
        fake = FakeDATransport(solutions=zero_rows(make_compiled()))

        solve(monkeypatch, fake)

        assert fake.submit_request.json["fujitsuDA3"] == {"time_limit_sec": 10}

    def test_given_options_are_all_forwarded(self, monkeypatch):
        fake = FakeDATransport(solutions=zero_rows(make_compiled()))

        solve(
            monkeypatch,
            fake,
            make_preferences(num_run=8, num_group=2, num_output_solution=3),
        )

        assert fake.submit_request.json["fujitsuDA3"] == {
            "time_limit_sec": 10,
            "num_run": 8,
            "num_group": 2,
            "num_output_solution": 3,
        }

    def test_body_is_exactly_the_solver_block_and_the_polynomial(self, monkeypatch):
        fake = FakeDATransport(solutions=zero_rows(make_compiled()))

        solve(monkeypatch, fake)

        assert set(fake.submit_request.json) == {"fujitsuDA3", "binary_polynomial"}

    def test_no_business_strings_are_sent(self, monkeypatch):
        # §24: the vendor sees numbers, never the problem's own text.
        fake = FakeDATransport(solutions=zero_rows(make_compiled()))

        solve(monkeypatch, fake)

        body = fake.submit_request.body.decode("utf-8")
        assert PROBLEM_NAME not in body
        assert "description" not in body
        assert "at_most_one" not in body

    def test_request_timeout_is_forwarded_to_the_transport(self, monkeypatch):
        fake = FakeDATransport(solutions=zero_rows(make_compiled()))

        solve(monkeypatch, fake, request_timeout_seconds=7.5)

        assert [recorded.timeout for recorded in fake.requests] == [7.5] * len(
            fake.requests
        )


class TestResolveTimeLimit:
    """§20.6: the service must learn the submitted value before submission."""

    @pytest.mark.parametrize(
        ("options", "expected"),
        [({}, 10.0), ({"time_limit_seconds": 30}, 30.0)],
        ids=["default", "user-value"],
    )
    def test_resolved_value(self, options, expected):
        fake = FakeDATransport()
        backend, _ = make_backend(fake)

        resolved = backend.resolve_time_limit(make_compiled(), make_preferences(**options))

        assert resolved == expected
        assert isinstance(resolved, float)
        assert fake.requests == []


class TestPolling:
    """§20.7 steps 3–5: poll until Done, then release the job slot."""

    def test_default_script_polls_three_times_and_sleeps_twice(self, monkeypatch):
        fake = FakeDATransport(solutions=zero_rows(make_compiled()))

        _, sleeps = solve(monkeypatch, fake, poll_interval_seconds=1.5)

        assert fake.poll_calls == 3
        assert len(fake.requests_for("GET", RESULT_PATH)) == 3
        assert sleeps == [1.5, 1.5]

    def test_immediate_done_never_sleeps(self, monkeypatch):
        fake = FakeDATransport(
            solutions=zero_rows(make_compiled()), poll_statuses=("Done",)
        )

        _, sleeps = solve(monkeypatch, fake)

        assert fake.poll_calls == 1
        assert sleeps == []

    def test_result_is_deleted_exactly_once_after_done(self, monkeypatch):
        fake = FakeDATransport(solutions=zero_rows(make_compiled()))

        solve(monkeypatch, fake)

        assert fake.delete_calls == 1
        deletes = fake.requests_for("DELETE")
        assert len(deletes) == 1
        assert deletes[0].url == f"{DEFAULT_BASE_URL}{RESULT_PATH}"
        assert deletes[0].body is None

    def test_delete_http_failure_is_only_a_warning(self, monkeypatch, caplog):
        fake = FakeDATransport(
            solutions=zero_rows(make_compiled()),
            delete_response=(500, b"internal error"),
        )

        with caplog.at_level(logging.WARNING, logger="annealbridge.solvers.fujitsu_da"):
            result, _ = solve(monkeypatch, fake)

        assert result.num_samples == 1
        assert fake.delete_calls == 1
        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert warnings
        assert "could not be deleted" in warnings[0].getMessage()

    def test_delete_exception_is_only_a_warning(self, monkeypatch, caplog):
        fake = FakeDATransport(
            solutions=zero_rows(make_compiled()), delete_response=OSError("boom")
        )

        with caplog.at_level(logging.WARNING, logger="annealbridge.solvers.fujitsu_da"):
            result, _ = solve(monkeypatch, fake)

        assert result.num_samples == 1
        assert fake.delete_calls == 1
        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert warnings
        assert "could not be deleted" in warnings[0].getMessage()
        assert "OSError" in warnings[0].getMessage()

    def test_result_url_is_polled(self, monkeypatch):
        fake = FakeDATransport(solutions=zero_rows(make_compiled()))

        solve(monkeypatch, fake)

        for recorded in fake.requests_for("GET"):
            assert recorded.url == f"{DEFAULT_BASE_URL}{RESULT_PATH}"
            assert recorded.body is None


class TestResultConversion:
    """§20.7 step 6: configuration → int8 rows, energies, metadata."""

    def test_samples_are_int8_rows_in_solution_order(self, monkeypatch):
        compiled = make_compiled()
        width = len(compiled.model.variables)
        first = [0] * width
        second = [1] + [0] * (width - 1)
        fake = FakeDATransport(
            solutions=[bits_solution(first, -1.0), bits_solution(second, -2.0)]
        )

        result, _ = solve(monkeypatch, fake, compiled=compiled)

        assert result.samples.dtype == np.int8
        assert result.samples.tolist() == [first, second]
        assert result.variables == [str(v) for v in compiled.model.variables]
        assert result.backend == "fujitsu_da"

    def test_energies_come_from_the_solutions(self, monkeypatch):
        compiled = make_compiled()
        width = len(compiled.model.variables)
        fake = FakeDATransport(
            solutions=[
                bits_solution([0] * width, -1.5),
                bits_solution([0] * width, 2.0),
                bits_solution([0] * width, 0.0),
            ]
        )

        result, _ = solve(monkeypatch, fake, compiled=compiled)

        assert result.energies.tolist() == [-1.5, 2.0, 0.0]

    def test_frequency_is_not_expanded_into_repeated_rows(self, monkeypatch):
        compiled = make_compiled()
        width = len(compiled.model.variables)
        fake = FakeDATransport(
            solutions=[bits_solution([0] * width, 0.0, frequency=4.0)]
        )

        result, _ = solve(monkeypatch, fake, compiled=compiled)

        assert result.num_samples == 1

    def test_empty_solution_list_is_zero_samples_not_an_error(self, monkeypatch):
        compiled = make_compiled()
        fake = FakeDATransport(solutions=[])

        result, _ = solve(monkeypatch, fake, compiled=compiled)

        assert result.num_samples == 0
        assert result.samples.shape == (0, len(compiled.model.variables))
        assert result.energies.tolist() == []

    def test_missing_variable_index_is_a_solver_error(self, monkeypatch):
        compiled = make_compiled()
        width = len(compiled.model.variables)
        solution = bits_solution([0] * width, 0.0)
        del solution.configuration[str(width - 1)]
        fake = FakeDATransport(solutions=[solution])

        error = expect_failure(monkeypatch, fake, compiled=compiled)

        assert error.code == "REMOTE_SOLVER_ERROR"
        assert "variable index" in str(error)

    @pytest.mark.parametrize(
        "value", [1, "true", 1.0, None], ids=["int", "string", "float", "null"]
    )
    def test_non_boolean_configuration_value_is_a_solver_error(
        self, monkeypatch, value
    ):
        compiled = make_compiled()
        width = len(compiled.model.variables)
        solution = bits_solution([0] * width, 0.0)
        solution.configuration["0"] = value
        fake = FakeDATransport(solutions=[solution])

        error = expect_failure(monkeypatch, fake, compiled=compiled)

        assert error.code == "REMOTE_SOLVER_ERROR"
        assert "variable index 0" in str(error)

    def test_metadata_timing_solver_id_and_time_limit(self, monkeypatch):
        fake = FakeDATransport(solutions=zero_rows(make_compiled()))

        result, _ = solve(monkeypatch, fake, make_preferences(time_limit_seconds=12))

        metadata = result.metadata
        assert metadata is not None
        # The vendor reports milliseconds as strings; metadata is µs floats.
        assert metadata.timing_us == {
            "solve_time": 5041 * 1000.0,
            "total_elapsed_time": 5050 * 1000.0,
        }
        assert metadata.solver_id == SOLVER_ID == "fujitsuDA3/v4"
        assert metadata.effective_time_limit_seconds == 12.0
        assert metadata.backend == "fujitsu_da"
        assert metadata.remote is True

    def test_timing_keeps_only_the_two_da_timing_facts(self, monkeypatch):
        # The backend reads only ``solve_time`` and ``total_elapsed_time``
        # from the vendor's ``timing``, so any other key is dropped even when
        # it parses, and one of the two whose value does not parse is dropped
        # on its own. The spec §17 whitelist itself is pinned by
        # tests/unit/test_metadata.py::TestRemoteMetadata.
        fake = FakeDATransport(
            solutions=zero_rows(make_compiled()),
            timing={
                "solve_time": "5041",
                "total_elapsed_time": "abc",
                "cpu_time": "4900",
                "queue_time": "12",
            },
        )

        result, _ = solve(monkeypatch, fake)

        timing_us = result.metadata.timing_us
        assert timing_us == {"solve_time": 5041000.0}
        for value in timing_us.values():
            assert type(value) is float

    @pytest.mark.parametrize(
        "value",
        [
            "",
            "abc",
            True,
            None,
            {"x": 1},
            [1],
            # Parse as floats but are not finite: kept, they would serialize
            # as ``null`` and break the ``number`` type of ``timing_us``.
            "NaN",
            "nan",
            "inf",
            "-inf",
            "Infinity",
            "1e400",
            float("nan"),
            float("inf"),
            # Finite milliseconds whose microseconds overflow to inf.
            "1e306",
            # A JSON integer no float can hold: float() raises OverflowError.
            10**400,
        ],
        ids=[
            "empty_string",
            "text",
            "bool",
            "null",
            "object",
            "list",
            "nan_string",
            "lower_nan_string",
            "inf_string",
            "negative_inf_string",
            "infinity_string",
            "overflowing_string",
            "nan_float",
            "inf_float",
            "overflow_after_scaling",
            "int_too_large_for_float",
        ],
    )
    @pytest.mark.parametrize("key", ["solve_time", "total_elapsed_time"])
    def test_unparsable_timing_value_drops_only_that_key(self, monkeypatch, key, value):
        other = "total_elapsed_time" if key == "solve_time" else "solve_time"
        fake = FakeDATransport(
            solutions=zero_rows(make_compiled()),
            timing={key: value, other: "7"},
        )

        result, _ = solve(monkeypatch, fake)

        timing_us = result.metadata.timing_us
        assert key not in timing_us
        assert timing_us == {other: 7000.0}
        assert type(timing_us[other]) is float

    @staticmethod
    def non_finite_timing_body(literal: str) -> bytes:
        """A ``Done`` body whose ``solve_time`` is the bare JSON ``literal``.

        ``json.loads`` accepts ``NaN`` / ``Infinity`` / ``-Infinity`` and
        turns them into float nan / inf, so the backend sees a *number*,
        not a string it would have to parse.
        """
        payload = FakeDATransport(solutions=zero_rows(make_compiled())).done_payload()
        payload["qubo_solution"]["timing"] = {
            "solve_time": "__LITERAL__",
            "total_elapsed_time": "7",
        }
        text = json.dumps(payload).replace('"__LITERAL__"', literal)
        parsed = json.loads(text)["qubo_solution"]["timing"]["solve_time"]
        assert isinstance(parsed, float) and not np.isfinite(parsed)
        return text.encode("utf-8")

    @pytest.mark.parametrize("literal", ["NaN", "Infinity", "-Infinity"])
    def test_non_finite_json_literal_in_the_body_is_dropped(self, monkeypatch, literal):
        fake = FakeDATransport(solutions=zero_rows(make_compiled()))
        fake.result_response = (200, self.non_finite_timing_body(literal))

        result, _ = solve(monkeypatch, fake)

        metadata = result.metadata
        assert metadata.timing_us == {"total_elapsed_time": 7000.0}
        dumped = metadata.model_dump_json()
        assert None not in json.loads(dumped)["timing_us"].values()
        assert SolverExecutionMetadata.model_validate_json(dumped) == metadata

    def test_non_finite_timing_keeps_the_solve_result_json_round_trip(self, monkeypatch):
        set_key(monkeypatch)
        fake = FakeDATransport(solutions=zero_rows(make_compiled()))
        fake.result_response = (200, self.non_finite_timing_body("NaN"))

        result = make_da_service(fake).solve(make_problem(backend="fujitsu_da"))

        assert result.status == "success", (result.status, result.errors)
        # A NaN that reached the result would be dumped as ``null`` and fail
        # to validate against the ``float`` it came from.
        restored = SolveResult.model_validate_json(result.model_dump_json())
        assert restored == result
        assert result.metadata.timing_us == {"total_elapsed_time": 7000.0}

    def test_vendor_extras_in_the_result_never_reach_metadata(self, monkeypatch):
        # Metadata is built from named facts only: nothing else in the Done
        # body — inside ``qubo_solution`` or next to it — may pass through.
        fake = FakeDATransport(solutions=zero_rows(make_compiled()))
        payload = fake.done_payload()
        payload["qubo_solution"].update(
            {
                "progress": [{"energy": -1.0, "penalty_energy": 0.0, "time": 1.25}],
                "result_status": True,
                "extra_vendor_blob": {"secret_field": "fake-vendor-blob-value"},
            }
        )
        payload["extra_vendor_blob"] = {"secret_field": "fake-vendor-blob-value"}
        fake.result_response = json_response(200, payload)

        result, _ = solve(monkeypatch, fake)

        metadata = result.metadata
        dumped = metadata.model_dump_json()
        for vendor_only in (
            "progress",
            "result_status",
            "extra_vendor_blob",
            "secret_field",
            "fake-vendor-blob-value",
        ):
            assert vendor_only not in dumped
        assert set(metadata.model_dump()) == set(SolverExecutionMetadata.model_fields)

    def test_missing_timing_block_yields_no_timing(self, monkeypatch):
        fake = FakeDATransport(solutions=zero_rows(make_compiled()), timing=None)

        result, _ = solve(monkeypatch, fake)

        assert result.metadata.timing_us == {}

    def test_num_reads_requested_defaults_to_the_vendor_defaults(self, monkeypatch):
        fake = FakeDATransport(solutions=zero_rows(make_compiled()))

        result, _ = solve(monkeypatch, fake)

        assert result.metadata.num_reads_requested == 5

    def test_num_reads_requested_multiplies_outputs_by_groups(self, monkeypatch):
        fake = FakeDATransport(solutions=zero_rows(make_compiled()))

        result, _ = solve(
            monkeypatch, fake, make_preferences(num_output_solution=3, num_group=2)
        )

        assert result.metadata.num_reads_requested == 6


class TestPolicyLimits:
    """§26.5: preferences over a policy ceiling are refused, never clamped."""

    def test_time_limit_over_policy_is_refused_before_submission(self, monkeypatch):
        set_key(monkeypatch)
        fake = FakeDATransport(solutions=zero_rows(make_compiled()))
        service = make_da_service(fake)

        result = service.solve(
            make_problem(backend="fujitsu_da", fujitsu_da={"time_limit_seconds": 400})
        )

        assert result.status == "resource_limit_exceeded"
        assert result.backend == "fujitsu_da"
        assert result.solutions == []
        assert [error.code for error in result.errors] == ["REMOTE_TIME_LIMIT"]
        assert "400" in result.errors[0].message
        assert fake.submit_calls == 0
        assert fake.requests == []
        assert_actions_present(result)

    def test_time_limit_at_the_ceiling_still_submits(self, monkeypatch):
        set_key(monkeypatch)
        fake = FakeDATransport(solutions=zero_rows(make_compiled()))
        service = make_da_service(fake)

        result = service.solve(
            make_problem(backend="fujitsu_da", fujitsu_da={"time_limit_seconds": 300})
        )

        assert result.status == "success"
        assert fake.submit_calls == 1
        assert fake.submit_request.json["fujitsuDA3"]["time_limit_sec"] == 300

    def test_num_run_over_the_schema_range_is_rejected_at_model_build(self):
        # Schema-level range (§20.2): the request never reaches the service.
        with pytest.raises(pydantic.ValidationError):
            make_problem(backend="fujitsu_da", fujitsu_da={"num_run": 2000})


class TestTransportExceptionClassification:
    """§20.8: exceptions the transport *raises*."""

    @pytest.mark.parametrize(
        ("exception", "expected_code"),
        [
            (TimeoutError("read timed out"), "REMOTE_TIMEOUT"),
            (urllib.error.URLError(TimeoutError("connect timed out")), "REMOTE_TIMEOUT"),
            (
                urllib.error.URLError(ConnectionRefusedError("refused")),
                "REMOTE_SOLVER_ERROR",
            ),
            (
                http.client.RemoteDisconnected("gone"),
                "REMOTE_SOLVER_ERROR",
            ),
            (OSError("network down"), "REMOTE_SOLVER_ERROR"),
        ],
        ids=["timeout", "url-timeout", "refused", "disconnected", "oserror"],
    )
    def test_submit_exception_maps_to_a_code(
        self, monkeypatch, exception, expected_code
    ):
        fake = FakeDATransport(submit_response=exception)

        error = expect_failure(monkeypatch, fake)

        assert error.code == expected_code
        assert error.status is None
        assert error.__cause__ is None
        assert error.__context__ is None
        assert FAKE_KEY not in str(error)
        assert FAKE_KEY not in "".join(traceback.format_exception(error))

    @pytest.mark.parametrize(
        ("submit_response", "warns"),
        [
            (TimeoutError("read timed out"), True),
            (urllib.error.URLError(TimeoutError("connect timed out")), True),
            (OSError("boom"), False),
        ],
        ids=["timeout", "url-timeout", "oserror"],
    )
    def test_submit_timeout_warns_about_an_orphaned_job(
        self, monkeypatch, submit_response, warns
    ):
        # 2026-09-09 review (F-23): a submit that times out is the one failure
        # the backend cannot clean up after — the vendor may well have created
        # the job, but no job_id came back, so nothing can be cancelled or
        # deleted. The operator is told to look at the account's job list.
        # A submit that failed outright (no request got through) leaves
        # nothing behind, so it must not raise that alarm.
        fake = FakeDATransport(submit_response=submit_response)

        error = expect_failure(monkeypatch, fake)

        assert ("may have created the job" in str(error)) is warns
        assert FAKE_KEY not in str(error)

    def test_poll_exception_is_classified_too(self, monkeypatch):
        fake = FakeDATransport(poll_responses={0: TimeoutError("gone quiet")})

        error = expect_failure(monkeypatch, fake)

        assert error.code == "REMOTE_TIMEOUT"
        assert fake.submit_calls == 1
        assert FAKE_KEY not in str(error)


class TestHttpStatusClassification:
    """§20.8: statuses the transport *returns*."""

    @pytest.mark.parametrize(
        ("status", "body", "expected_code", "expected_status"),
        [
            (401, b'{"message": "Unauthorized"}', "REMOTE_AUTH_FAILED", None),
            (403, b'{"message": "Forbidden"}', "REMOTE_AUTH_FAILED", None),
            (
                400,
                b'{"message": "Monthly usage exceeds specified metering limit."}',
                "REMOTE_QUOTA_EXCEEDED",
                None,
            ),
            (
                400,
                b'{"message": "Invalid request header: X-Access-Token"}',
                "BACKEND_CONFIG_INVALID",
                "configuration_error",
            ),
            (
                400,
                b'{"message": "X-Api-Key is required"}',
                "BACKEND_CONFIG_INVALID",
                "configuration_error",
            ),
            (
                400,
                b'{"message": "the number of variables exceeds the limit (100000)"}',
                "REMOTE_SOLVER_ERROR",
                None,
            ),
            (413, b"Request Entity Too Large", "REMOTE_SOLVER_ERROR", None),
            (429, b'{"message": "Too Many Requests"}', "REMOTE_BUSY", None),
            (500, b'{"message": "Internal Server Error"}', "REMOTE_SOLVER_ERROR", None),
            (503, b'{"message": "Service Unavailable"}', "REMOTE_SOLVER_ERROR", None),
        ],
        ids=[
            "401",
            "403",
            "400-quota",
            "400-access-token-header",
            "400-api-key-header",
            "400-problem-level",
            "413",
            "429",
            "500",
            "503",
        ],
    )
    def test_status_maps_to_a_code(
        self, monkeypatch, status, body, expected_code, expected_status
    ):
        fake = FakeDATransport(submit_response=(status, body))

        error = expect_failure(monkeypatch, fake)

        assert error.code == expected_code
        assert error.status == expected_status
        assert error.__cause__ is None
        assert error.__context__ is None
        assert FAKE_KEY not in str(error)
        assert FAKE_KEY not in "".join(traceback.format_exception(error))

    def test_413_message_names_the_payload_size_not_the_body(self, monkeypatch):
        fake = FakeDATransport(submit_response=(413, b"Request Entity Too Large"))

        error = expect_failure(monkeypatch, fake)

        assert "payload too large" in str(error)

    def test_429_is_retryable_in_the_catalog(self):
        assert "REMOTE_BUSY" in RETRYABLE_CODES

    def test_status_is_also_classified_while_polling(self, monkeypatch):
        fake = FakeDATransport(poll_responses={1: (401, b'{"message": "Unauthorized"}')})

        error = expect_failure(monkeypatch, fake)

        assert error.code == "REMOTE_AUTH_FAILED"
        assert fake.poll_calls == 2


class TestMalformedResponses:
    """§20.8 bottom rows: a 2xx whose body is not what the API promises."""

    def test_non_json_2xx_is_a_solver_error(self, monkeypatch):
        fake = FakeDATransport(submit_response=(200, b"<html>not json</html>"))

        error = expect_failure(monkeypatch, fake)

        assert error.code == "REMOTE_SOLVER_ERROR"
        assert "not valid JSON" in str(error)

    def test_missing_job_id_is_a_solver_error(self, monkeypatch):
        fake = FakeDATransport(submit_response=json_response(200, {"status": "ok"}))

        error = expect_failure(monkeypatch, fake)

        assert error.code == "REMOTE_SOLVER_ERROR"
        assert "no job_id" in str(error)

    def test_done_without_qubo_solution_is_a_solver_error(self, monkeypatch):
        fake = FakeDATransport(result_response=json_response(200, {"status": "Done"}))

        error = expect_failure(monkeypatch, fake)

        assert error.code == "REMOTE_SOLVER_ERROR"
        assert "no qubo_solution" in str(error)

    @pytest.mark.parametrize(
        "qubo_solution",
        [{}, {"solutions": {}}, {"solutions": "x"}],
        ids=["missing", "object", "string"],
    )
    def test_solutions_not_a_list_is_a_solver_error(self, monkeypatch, qubo_solution):
        fake = FakeDATransport(
            result_response=json_response(
                200, {"status": "Done", "qubo_solution": qubo_solution}
            )
        )

        error = expect_failure(monkeypatch, fake)

        assert error.code == "REMOTE_SOLVER_ERROR"
        assert "solutions is missing or not a list" in str(error)

    def test_solution_row_that_is_not_an_object_is_a_solver_error(self, monkeypatch):
        fake = FakeDATransport(
            result_response=json_response(
                200, {"status": "Done", "qubo_solution": {"solutions": [42]}}
            )
        )

        error = expect_failure(monkeypatch, fake)

        assert error.code == "REMOTE_SOLVER_ERROR"
        assert "solution 0 is not an object" in str(error)

    def test_solution_without_configuration_is_a_solver_error(self, monkeypatch):
        fake = FakeDATransport(
            result_response=json_response(
                200,
                {"status": "Done", "qubo_solution": {"solutions": [{"energy": 0.0}]}},
            )
        )

        error = expect_failure(monkeypatch, fake)

        assert error.code == "REMOTE_SOLVER_ERROR"
        assert "solution 0 has no configuration object" in str(error)

    @pytest.mark.parametrize(
        "energy", ["1.5", None, True], ids=["string", "null", "bool"]
    )
    def test_non_numeric_energy_is_a_solver_error(self, monkeypatch, energy):
        compiled = make_compiled()
        width = len(compiled.model.variables)
        solution = bits_solution([0] * width, 0.0)
        solution.energy = energy
        fake = FakeDATransport(solutions=[solution])

        error = expect_failure(monkeypatch, fake, compiled=compiled)

        assert error.code == "REMOTE_SOLVER_ERROR"
        assert "solution 0 has no numeric energy" in str(error)

    def test_job_status_error_reports_the_message_and_frees_the_slot(self, monkeypatch):
        fake = FakeDATransport(
            poll_statuses=("Error",), error_message="the number of variables exceeds"
        )

        error = expect_failure(monkeypatch, fake)

        assert error.code == "REMOTE_SOLVER_ERROR"
        assert "the number of variables exceeds" in str(error)
        # A failed job still occupies a slot, so it is deleted too.
        assert fake.delete_calls == 1
        assert error.__cause__ is None

    def test_unexpected_job_status_is_a_solver_error(self, monkeypatch):
        fake = FakeDATransport(
            poll_responses={0: json_response(200, {"status": "Canceled"})}
        )

        error = expect_failure(monkeypatch, fake)

        assert error.code == "REMOTE_SOLVER_ERROR"
        assert "Canceled" in str(error)
        # Review F-09: a job that reached a terminal status is deleted too.
        assert fake.delete_calls == 1

    # -- code review 2026-11-18, R-12 ----------------------------------------

    SMALL_LIMIT = 64
    BODY_MARKER = "oversized-body-marker"

    def oversized_body(self) -> bytes:
        """Valid JSON longer than :attr:`SMALL_LIMIT`, carrying a marker."""
        body = json.dumps({"job_id": FAKE_JOB_ID, "note": self.BODY_MARKER * 4})
        assert len(body) > self.SMALL_LIMIT
        return body.encode("utf-8")

    def test_oversized_submit_response_is_refused_unquoted(self, monkeypatch):
        monkeypatch.setattr(fujitsu_da, "MAX_RESPONSE_BYTES", self.SMALL_LIMIT)
        fake = FakeDATransport(submit_response=(200, self.oversized_body()))

        error = expect_failure(monkeypatch, fake)

        assert error.code == "REMOTE_SOLVER_ERROR"
        assert self.BODY_MARKER not in str(error)
        assert "HTTP 200" in str(error)
        assert str(self.SMALL_LIMIT) in str(error)
        assert fake.poll_calls == 0

    def test_oversized_poll_response_is_refused_unquoted(self, monkeypatch):
        monkeypatch.setattr(fujitsu_da, "MAX_RESPONSE_BYTES", self.SMALL_LIMIT)
        fake = FakeDATransport(poll_responses={0: (200, self.oversized_body())})

        error = expect_failure(monkeypatch, fake)

        assert error.code == "REMOTE_SOLVER_ERROR"
        assert self.BODY_MARKER not in str(error)
        assert str(self.SMALL_LIMIT) in str(error)
        # The job's state is unknown, so it is released like any poll failure.
        assert fake.cancel_calls == 1
        assert fake.delete_calls == 1

    def test_response_exactly_at_the_limit_is_accepted(self, monkeypatch):
        body = json.dumps({"job_id": FAKE_JOB_ID}).encode("utf-8")
        monkeypatch.setattr(fujitsu_da, "MAX_RESPONSE_BYTES", len(body))
        # The Error poll body (``{"message": "boom", ...}``) stays under it.
        fake = FakeDATransport(
            submit_response=(200, body),
            poll_statuses=("Error",),
            error_message="boom",
        )

        error = expect_failure(monkeypatch, fake)

        # Past the submit: the failure is the scripted job error, not the size.
        assert fake.poll_calls == 1
        assert str(error).endswith("failed: boom")

    def test_deeply_nested_json_is_an_unchained_solver_error(self, monkeypatch):
        fake = FakeDATransport(submit_response=(200, b"[" * 200_000))

        error = expect_failure(monkeypatch, fake)

        assert error.code == "REMOTE_SOLVER_ERROR"
        assert "not valid JSON" in str(error)
        assert error.__cause__ is None
        assert error.__context__ is None


class TestJobIdEscaping:
    """Code review 2026-11-18, R-13: a vendor-supplied ``job_id`` never
    changes the request path."""

    HOSTILE_JOB_ID = "../../v4/async/jobs/cancel?x=1#y"

    def escaped_result_url(self, job_id: str) -> str:
        return (
            f"{DEFAULT_BASE_URL}/v4/async/jobs/result/"
            f"{urllib.parse.quote(job_id, safe='')}"
        )

    def test_successful_solve_escapes_every_result_url(self, monkeypatch):
        fake = FakeDATransport(
            solutions=zero_rows(make_compiled()), job_id=self.HOSTILE_JOB_ID
        )

        result, _ = solve(monkeypatch, fake)

        assert result.num_samples == 1
        result_requests = fake.requests_for(path_part="/v4/async/jobs/result/")
        assert [r.method for r in result_requests] == ["GET", "GET", "GET", "DELETE"]
        expected = self.escaped_result_url(self.HOSTILE_JOB_ID)
        for recorded in result_requests:
            assert recorded.url == expected
            suffix = recorded.url.removeprefix(
                f"{DEFAULT_BASE_URL}/v4/async/jobs/result/"
            )
            assert not any(char in suffix for char in "/?#")
        assert fake.cancel_calls == 0

    def test_failed_job_release_escapes_the_delete_url(self, monkeypatch):
        fake = FakeDATransport(
            job_id=self.HOSTILE_JOB_ID,
            poll_responses={0: json_response(500, {"message": "fake failure"})},
        )

        error = expect_failure(monkeypatch, fake)

        assert error.code == "REMOTE_SOLVER_ERROR"
        cancels = fake.requests_for("POST", CANCEL_PATH)
        assert len(cancels) == 1
        assert cancels[0].url == f"{DEFAULT_BASE_URL}{CANCEL_PATH}"
        # The cancel body carries the ID unescaped: it is JSON, not a path.
        assert cancels[0].json == {"job_id": self.HOSTILE_JOB_ID}
        deletes = fake.requests_for("DELETE")
        assert [r.url for r in deletes] == [
            self.escaped_result_url(self.HOSTILE_JOB_ID)
        ]

    @pytest.mark.parametrize("job_id", [".", ".."])
    def test_dot_segment_job_id_is_refused(self, monkeypatch, job_id):
        fake = FakeDATransport(job_id=job_id)

        error = expect_failure(monkeypatch, fake)

        assert error.code == "REMOTE_SOLVER_ERROR"
        assert "no job_id" in str(error)
        assert fake.poll_calls == 0

    def test_ordinary_job_id_url_is_unchanged(self, monkeypatch):
        fake = FakeDATransport(solutions=zero_rows(make_compiled()))

        solve(monkeypatch, fake)

        for recorded in fake.requests_for(path_part="/v4/async/jobs/result/"):
            assert recorded.url == f"{DEFAULT_BASE_URL}{RESULT_PATH}"


class TestPollTimeout:
    """§20.7: a job that never finishes is cancelled, deleted and reported.

    2026-09-09 review (F-23): the deadline is now checked twice per round —
    once *before* sending the GET and once more after a Waiting/Running
    answer — so a job whose budget is already spent costs no further vendor
    request. The clock is therefore a scripted sequence rather than a
    monotonic step: which reading lands on which check is the behaviour
    under test.
    """

    def make_fake(self, **kwargs) -> FakeDATransport:
        return FakeDATransport(poll_statuses=("Running",), **kwargs)

    def make_clock(self, readings: list[float]):
        """A clock handing out ``readings`` in order; the last one repeats."""
        remaining = list(readings)

        def clock() -> float:
            return remaining.pop(0) if len(remaining) > 1 else remaining[0]

        return clock

    def stepping_clock(self):
        """One poll, then the timeout.

        0.0 is read when the deadline is computed (budget 70 s: the default
        10 s ``time_limit_sec`` plus the 60 s grace), 40.0 by the pre-GET
        check (inside the budget, so the GET goes out) and 120.0 by the
        post-GET check (past it).
        """
        return self.make_clock([0.0, 40.0, 120.0])

    def test_timeout_cancels_the_job(self, monkeypatch):
        fake = self.make_fake()

        error = expect_failure(monkeypatch, fake, clock=self.stepping_clock())

        assert error.code == "REMOTE_TIMEOUT"
        assert fake.poll_calls == 1
        assert fake.cancel_calls == 1
        cancels = fake.requests_for("POST", CANCEL_PATH)
        assert len(cancels) == 1
        assert cancels[0].url == f"{DEFAULT_BASE_URL}{CANCEL_PATH}"
        assert cancels[0].json == {"job_id": FAKE_JOB_ID}

    def test_timeout_message_names_the_budget(self, monkeypatch):
        fake = self.make_fake()

        error = expect_failure(monkeypatch, fake, clock=self.stepping_clock())

        assert fake.poll_calls == 1
        assert "70" in str(error)
        # F-23: the per-request timeout is part of the real worst case, so
        # the operator is told about it in the same sentence.
        assert "30" in str(error)
        assert FAKE_KEY not in str(error)

    def test_cancel_failure_does_not_hide_the_timeout(self, monkeypatch):
        fake = self.make_fake(cancel_response=OSError("cancel refused"))

        error = expect_failure(monkeypatch, fake, clock=self.stepping_clock())

        assert error.code == "REMOTE_TIMEOUT"
        assert fake.poll_calls == 1
        assert fake.cancel_calls == 1

    def test_timeout_cancels_then_deletes(self, monkeypatch):
        # F-23: a timed-out job's state is unknown — it may still be Waiting
        # (cancellable) or may have finished while we gave up (deletable), so
        # the timeout releases it exactly like the "unknown state" exits of
        # F-09 do: cancel first, then DELETE, both best-effort.
        fake = self.make_fake()

        expect_failure(monkeypatch, fake, clock=self.stepping_clock())

        assert fake.poll_calls == 1
        assert fake.cancel_calls == 1
        assert fake.delete_calls == 1
        methods = [(r.method, r.url.rsplit("/", 1)[-1]) for r in fake.requests]
        assert methods.index(("POST", "cancel")) < methods.index(
            ("DELETE", FAKE_JOB_ID)
        )

    def test_deadline_before_first_poll_skips_the_get(self, monkeypatch):
        # F-23: 100 s is already past the 70 s budget when the loop starts,
        # so not even one status request is spent before giving up.
        fake = self.make_fake()

        error = expect_failure(
            monkeypatch, fake, clock=self.make_clock([0.0, 100.0])
        )

        assert error.code == "REMOTE_TIMEOUT"
        assert fake.poll_calls == 0
        assert fake.requests_for("GET", RESULT_PATH) == []
        assert fake.cancel_calls == 1
        assert fake.delete_calls == 1


class TestFailedJobCleanup:
    """Code review 2026-09-08 F-09: every failure after the job id is known
    releases the vendor-side job on a best-effort basis (OVERVIEW principle
    5: no invisible paid side effect).

    The vendor API makes both calls harmless whatever the job's state:
    ``POST .../jobs/cancel`` only cancels a *Waiting* job and answers 200
    with the current status otherwise; ``DELETE .../jobs/result/{id}`` only
    deletes a *completed* job and answers 200 with the current status
    otherwise. So a failure whose job state is unknown (the poll itself
    failed) sends cancel then DELETE, and a failure at a terminal status
    (``Done`` / ``Error`` / ``Canceled`` / anything else) sends DELETE only.
    The poll timeout is an unknown-state exit too and sends both since the
    2026-09-09 review (F-23); see :class:`TestPollTimeout`.
    """

    LOGGER = "annealbridge.solvers.fujitsu_da"

    @staticmethod
    def calls(fake: FakeDATransport) -> list[tuple[str, str]]:
        """``(method, last path segment)`` of every request, in order."""
        return [(r.method, r.url.rsplit("/", 1)[-1]) for r in fake.requests]

    @staticmethod
    def warnings(caplog) -> list[str]:
        return [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]

    # -- terminal status: DELETE only ---------------------------------------

    def test_done_without_qubo_solution_deletes_the_result(self, monkeypatch):
        fake = FakeDATransport(
            poll_statuses=("Done",),
            result_response=json_response(200, {"status": "Done"}),
        )

        error = expect_failure(monkeypatch, fake)

        assert error.code == "REMOTE_SOLVER_ERROR"
        assert "no qubo_solution" in str(error)
        assert fake.delete_calls == 1
        assert fake.cancel_calls == 0
        assert self.calls(fake) == [
            ("POST", "solve"),
            ("GET", FAKE_JOB_ID),
            ("DELETE", FAKE_JOB_ID),
        ]

    def test_canceled_status_deletes_the_result(self, monkeypatch):
        fake = FakeDATransport(
            poll_responses={0: json_response(200, {"status": "Canceled"})}
        )

        error = expect_failure(monkeypatch, fake)

        assert error.code == "REMOTE_SOLVER_ERROR"
        assert "Canceled" in str(error)
        assert fake.delete_calls == 1
        assert fake.cancel_calls == 0
        assert self.calls(fake) == [
            ("POST", "solve"),
            ("GET", FAKE_JOB_ID),
            ("DELETE", FAKE_JOB_ID),
        ]

    def test_error_status_is_deleted_exactly_once(self, monkeypatch):
        fake = FakeDATransport(poll_statuses=("Error",))

        error = expect_failure(monkeypatch, fake)

        assert error.code == "REMOTE_SOLVER_ERROR"
        assert fake.delete_calls == 1
        assert fake.cancel_calls == 0

    # -- unknown state: cancel, then DELETE ---------------------------------

    def test_poll_http_failure_cancels_then_deletes(self, monkeypatch):
        fake = FakeDATransport(poll_responses={0: (500, b"internal error")})

        error = expect_failure(monkeypatch, fake)

        assert error.code == "REMOTE_SOLVER_ERROR"
        assert "HTTP 500" in str(error)
        assert fake.cancel_calls == 1
        assert fake.delete_calls == 1
        assert self.calls(fake) == [
            ("POST", "solve"),
            ("GET", FAKE_JOB_ID),
            ("POST", "cancel"),
            ("DELETE", FAKE_JOB_ID),
        ]
        cancel = fake.requests_for("POST", CANCEL_PATH)[0]
        assert cancel.url == f"{DEFAULT_BASE_URL}{CANCEL_PATH}"
        assert cancel.json == {"job_id": FAKE_JOB_ID}
        delete = fake.requests_for("DELETE")[0]
        assert delete.url == f"{DEFAULT_BASE_URL}{RESULT_PATH}"

    def test_poll_transport_exception_cancels_then_deletes(self, monkeypatch):
        fake = FakeDATransport(poll_responses={0: OSError("boom")})

        error = expect_failure(monkeypatch, fake)

        assert error.code == "REMOTE_SOLVER_ERROR"
        assert "OSError" in str(error)
        assert error.__cause__ is None
        assert error.__context__ is None
        assert fake.cancel_calls == 1
        assert fake.delete_calls == 1

    def test_non_object_payload_cancels_then_deletes(self, monkeypatch):
        fake = FakeDATransport(poll_responses={0: json_response(200, [1, 2])})

        error = expect_failure(monkeypatch, fake)

        assert error.code == "REMOTE_SOLVER_ERROR"
        assert "unexpected status None" in str(error)
        assert fake.cancel_calls == 1
        assert fake.delete_calls == 1

    # -- the cleanup itself failing ----------------------------------------

    def test_delete_failure_keeps_the_original_error_and_warns(self, monkeypatch, caplog):
        fake = FakeDATransport(
            result_response=json_response(200, {"status": "Done"}),
            delete_response=(500, b"internal error"),
        )

        with caplog.at_level(logging.WARNING, logger=self.LOGGER):
            error = expect_failure(monkeypatch, fake)

        assert error.code == "REMOTE_SOLVER_ERROR"
        assert "no qubo_solution" in str(error)
        assert fake.delete_calls == 1
        warnings = self.warnings(caplog)
        assert len(warnings) == 1
        assert FAKE_JOB_ID in warnings[0]
        assert "may still occupy a job slot" in warnings[0]
        assert "HTTP 500" in warnings[0]
        assert FAKE_KEY not in warnings[0]

    def test_both_cleanup_calls_failing_keeps_the_original_error(
        self, monkeypatch, caplog
    ):
        fake = FakeDATransport(
            poll_responses={0: (500, b"internal error")},
            cancel_response=OSError("cancel refused"),
            delete_response=OSError("delete refused"),
        )

        with caplog.at_level(logging.WARNING, logger=self.LOGGER):
            error = expect_failure(monkeypatch, fake)

        assert error.code == "REMOTE_SOLVER_ERROR"
        assert "HTTP 500" in str(error)
        assert error.__cause__ is None
        assert fake.cancel_calls == 1
        assert fake.delete_calls == 1
        warnings = self.warnings(caplog)
        assert len(warnings) == 2
        assert all(FAKE_JOB_ID in text for text in warnings)
        assert all("may still occupy a job slot" in text for text in warnings)
        assert "cancel refused" in warnings[0]
        assert "delete refused" in warnings[1]

    def test_cleanup_response_echoing_the_key_is_masked(self, monkeypatch, caplog):
        body = ('{"message": "rejected ' + FAKE_KEY + '"}').encode()
        fake = FakeDATransport(
            result_response=json_response(200, {"status": "Done"}),
            delete_response=(500, body),
        )

        with caplog.at_level(logging.WARNING, logger=self.LOGGER):
            error = expect_failure(monkeypatch, fake)

        assert FAKE_KEY not in str(error)
        warnings = self.warnings(caplog)
        assert len(warnings) == 1
        assert FAKE_KEY not in warnings[0]
        assert "***" in warnings[0]

    # -- interrupts -----------------------------------------------------------

    def test_interrupt_during_a_poll_request_still_releases_the_job(self, monkeypatch):
        fake = FakeDATransport(poll_responses={0: KeyboardInterrupt()})

        with pytest.raises(KeyboardInterrupt):
            solve(monkeypatch, fake)

        assert fake.cancel_calls == 1
        assert fake.delete_calls == 1

    def test_interrupt_during_sleep_still_releases_the_job(self, monkeypatch):
        fake = FakeDATransport(poll_statuses=("Running",))
        set_key(monkeypatch)

        def interrupted_sleep(_seconds: float) -> None:
            raise KeyboardInterrupt()

        backend = FujitsuDABackend(
            transport=fake, sleep=interrupted_sleep, clock=lambda: 0.0
        )
        with pytest.raises(KeyboardInterrupt):
            backend.solve(make_compiled(), make_preferences())

        assert fake.poll_calls == 1
        assert fake.cancel_calls == 1
        assert fake.delete_calls == 1

    def test_a_second_interrupt_during_cleanup_is_not_swallowed(self, monkeypatch):
        fake = FakeDATransport(
            poll_responses={0: (500, b"internal error")},
            cancel_response=KeyboardInterrupt(),
        )

        with pytest.raises(KeyboardInterrupt):
            solve(monkeypatch, fake)

        assert fake.cancel_calls == 1
        assert fake.delete_calls == 0

    # -- through the service --------------------------------------------------

    def test_service_status_is_unchanged_by_the_cleanup(self, monkeypatch):
        fake = FakeDATransport(poll_responses={0: (500, b"internal error")})
        set_key(monkeypatch)
        service = make_da_service(fake)

        result = service.solve(make_problem(backend="fujitsu_da"))

        assert result.status == "solver_error"
        assert result.errors[0].code == "REMOTE_SOLVER_ERROR"
        assert fake.cancel_calls == 1
        assert fake.delete_calls == 1


class TestServiceStatusMapping:
    """§20.8 / §26.5: the status a failure is reported under by the service."""

    def solve_with(self, monkeypatch, fake: FakeDATransport):
        set_key(monkeypatch)
        service = make_da_service(fake)
        return service.solve(make_problem(backend="fujitsu_da", postprocess="none"))

    def test_header_rejection_is_a_configuration_error(self, monkeypatch):
        fake = FakeDATransport(
            submit_response=(400, b'{"message": "Invalid request header: X-Api-Key"}')
        )

        result = self.solve_with(monkeypatch, fake)

        assert result.status == "configuration_error"
        assert [error.code for error in result.errors] == ["BACKEND_CONFIG_INVALID"]
        assert result.solutions == []
        assert_actions_present(result)

    def test_problem_level_rejection_is_a_solver_error(self, monkeypatch):
        fake = FakeDATransport(
            submit_response=(
                400,
                b'{"message": "the number of variables exceeds the limit (100000)"}',
            )
        )

        result = self.solve_with(monkeypatch, fake)

        assert result.status == "solver_error"
        assert [error.code for error in result.errors] == ["REMOTE_SOLVER_ERROR"]
        assert_actions_present(result)

    def test_busy_is_reported_as_retryable(self, monkeypatch):
        fake = FakeDATransport(submit_response=(429, b'{"message": "Too Many Requests"}'))

        result = self.solve_with(monkeypatch, fake)

        assert result.status == "solver_error"
        assert [error.code for error in result.errors] == ["REMOTE_BUSY"]
        assert result.errors[0].retryable is True
        assert_actions_present(result)

    def test_auth_failure_is_a_solver_error(self, monkeypatch):
        fake = FakeDATransport(submit_response=(401, b'{"message": "Unauthorized"}'))

        result = self.solve_with(monkeypatch, fake)

        assert result.status == "solver_error"
        assert [error.code for error in result.errors] == ["REMOTE_AUTH_FAILED"]
        assert_actions_present(result)

    def test_successful_solve_reaches_success(self, monkeypatch):
        # The all-zero sample satisfies "a + b <= 1", so it is a feasible
        # candidate and the whole flow reaches success.
        fake = FakeDATransport(solutions=zero_rows(make_compiled()))

        result = self.solve_with(monkeypatch, fake)

        assert result.status == "success", (result.status, result.errors)
        assert result.solutions[0].variables == {"a": 0, "b": 0}
        assert result.metadata.solver_id == SOLVER_ID
        assert result.metadata.model_type == "bqm"
        assert result.metadata.backend == "fujitsu_da"


class TestIsAvailable:
    """§20.5: credentials and endpoint sanity, with no network I/O at all."""

    def check(self, fake: FakeDATransport) -> AvailabilityStatus:
        backend, _ = make_backend(fake)
        status = backend.is_available()
        # The answer is local: no request is ever made to decide it.
        assert fake.requests == []
        return status

    def test_missing_key(self):
        fake = FakeDATransport()

        assert self.check(fake) == AvailabilityStatus(
            category="credentials_missing", detail=REASON_API_KEY_MISSING
        )

    def test_empty_key_counts_as_missing(self, monkeypatch):
        monkeypatch.setenv("FUJITSU_DA_API_KEY", "")
        fake = FakeDATransport()

        assert self.check(fake) == AvailabilityStatus(
            category="credentials_missing", detail=REASON_API_KEY_MISSING
        )

    def test_non_https_url_is_a_configuration_error(self, monkeypatch):
        set_key(monkeypatch)
        monkeypatch.setenv("FUJITSU_DA_URL", "http://insecure.test/da")
        fake = FakeDATransport()

        assert self.check(fake) == AvailabilityStatus(
            category="config_invalid",
            detail=REASON_URL_NOT_HTTPS,
            error_code="BACKEND_CONFIG_INVALID",
        )

    def test_available_with_key_and_default_url(self, monkeypatch):
        set_key(monkeypatch)
        fake = FakeDATransport()

        assert self.check(fake) == AvailabilityStatus(category="available")

    def test_detail_never_contains_the_url_or_the_key(self, monkeypatch):
        set_key(monkeypatch)
        monkeypatch.setenv("FUJITSU_DA_URL", "http://insecure.test/da")
        fake = FakeDATransport()

        detail = self.check(fake).detail
        assert "insecure.test" not in detail
        assert FAKE_KEY not in detail

    def test_solve_without_a_key_never_touches_the_transport(self):
        fake = FakeDATransport()
        backend, _ = make_backend(fake)

        with pytest.raises(SolverExecutionError) as exc_info:
            backend.solve(make_compiled(), make_preferences())

        assert exc_info.value.code == "REMOTE_CREDENTIALS_MISSING"
        assert fake.requests == []

    def test_solve_with_a_non_https_url_never_touches_the_transport(self, monkeypatch):
        set_key(monkeypatch)
        monkeypatch.setenv("FUJITSU_DA_URL", "http://insecure.test/da")
        fake = FakeDATransport()
        backend, _ = make_backend(fake)

        with pytest.raises(SolverExecutionError) as exc_info:
            backend.solve(make_compiled(), make_preferences())

        assert exc_info.value.code == "BACKEND_CONFIG_INVALID"
        assert exc_info.value.status == "configuration_error"
        assert fake.requests == []


class TestIntegerProblemThroughTheService:
    """§26.5: bits the DA returns decode back to integer business values."""

    def load(self, examples_dir) -> OptimizationProblem:
        payload = json.loads((examples_dir / "integer_knapsack.json").read_text())
        payload["solver"] = {**payload["solver"], "backend": "fujitsu_da"}
        return OptimizationProblem.model_validate(payload)

    def best_bits(self, problem: OptimizationProblem) -> tuple[list[int], float]:
        """The optimum bit row, found locally by the exhaustive backend."""
        compiled = BQMCompiler().compile(problem, hard_penalty=100.0)
        raw = ExactSolverBackend().solve(compiled, problem.solver)
        index = int(np.argmin(raw.energies))
        return raw.samples[index].tolist(), float(raw.energies[index])

    def solve(self, monkeypatch, examples_dir):
        set_key(monkeypatch)
        problem = self.load(examples_dir)
        bits, energy = self.best_bits(problem)
        fake = FakeDATransport(solutions=[bits_solution(bits, energy)])
        result = make_da_service(fake).solve(problem)
        return fake, bits, result

    def test_status_and_decoded_assignment(self, monkeypatch, examples_dir):
        _, _, result = self.solve(monkeypatch, examples_dir)

        assert result.status == "success", (result.status, result.errors, result.message)
        assert result.backend == "fujitsu_da"
        assert result.solutions
        assert result.solutions[0].variables == {
            "item_a": 0,
            "item_b": 1,
            "item_c": 1,
            "item_d": 3,
        }
        assert result.solutions[0].objective_value == 34

    def test_values_stay_inside_the_declared_bounds(self, monkeypatch, examples_dir):
        _, _, result = self.solve(monkeypatch, examples_dir)

        for solution in result.solutions:
            assert set(solution.variables) == {"item_a", "item_b", "item_c", "item_d"}
            for name, value in solution.variables.items():
                assert isinstance(value, int)
                assert 0 <= value <= 3, name

    def test_no_encoding_variable_leaks_into_the_solution(self, monkeypatch, examples_dir):
        _, _, result = self.solve(monkeypatch, examples_dir)

        for solution in result.solutions:
            assert not any("__" in name for name in solution.variables)

    def test_every_bit_of_the_compiled_model_was_submitted(
        self, monkeypatch, examples_dir
    ):
        fake, bits, _ = self.solve(monkeypatch, examples_dir)

        terms = fake.submit_request.json["binary_polynomial"]["terms"]
        linear = [term for term in terms if len(term["polynomials"]) == 1]
        assert len(linear) == len(bits)


class TestRemoteRetries:
    """§14 step 14: remote retries burn quota, so policy must opt in."""

    def solve(self, monkeypatch, *, allow_remote_retries: bool, max_retries: int = 2):
        set_key(monkeypatch)
        problem = make_zero_infeasible_problem(
            backend="fujitsu_da", max_retries=max_retries
        )
        width = len(BQMCompiler().compile(problem, hard_penalty=100.0).model.variables)
        # The all-zero sample violates "a + b >= 1", so no attempt can ever
        # produce a feasible candidate and every retry is actually taken.
        fake = FakeDATransport(solutions=[bits_solution([0] * width, 0.0)])
        service = make_da_service(fake, allow_remote_retries=allow_remote_retries)
        return fake, service.solve(problem)

    def test_retries_disabled_makes_exactly_one_attempt(self, monkeypatch):
        fake, result = self.solve(monkeypatch, allow_remote_retries=False)

        assert result.status == "infeasible"
        assert len(result.attempts) == 1
        assert fake.submit_calls == 1
        assert fake.delete_calls == 1
        # The infeasible candidate with post-processing off also earns the
        # advisory POSTPROCESS_RECOMMENDED, appended after the run's warning.
        assert [warning.code for warning in result.warnings] == [
            "REMOTE_RETRIES_DISABLED",
            "POSTPROCESS_RECOMMENDED",
        ]
        assert_actions_present(result)

    def test_retries_enabled_uses_one_plus_max_retries(self, monkeypatch):
        fake, result = self.solve(monkeypatch, allow_remote_retries=True)

        assert result.status == "infeasible"
        assert len(result.attempts) == 3
        assert [attempt.attempt for attempt in result.attempts] == [1, 2, 3]
        assert fake.submit_calls == 3
        assert fake.delete_calls == 3
        # No REMOTE_RETRIES_DISABLED: the only warning is the advisory
        # POSTPROCESS_RECOMMENDED (infeasible candidates, post-processing off).
        assert [warning.code for warning in result.warnings] == [
            "POSTPROCESS_RECOMMENDED"
        ]

    def test_over_the_remote_retry_ceiling_submits_nothing(self, monkeypatch):
        # 2026-09-09 review (F-07): opting in to remote retries does not lift
        # the ceiling. max_retries=4 is over the default 3, so the request is
        # refused before any vendor job exists — zero quota burnt.
        fake, result = self.solve(
            monkeypatch, allow_remote_retries=True, max_retries=4
        )

        assert result.status == "resource_limit_exceeded"
        assert [error.code for error in result.errors] == ["RETRY_LIMIT"]
        assert "4" in result.errors[0].message
        assert result.solutions == []
        assert result.attempts == []
        assert fake.submit_calls == 0
        assert fake.delete_calls == 0

    def test_exactly_the_remote_retry_ceiling_is_allowed(self, monkeypatch):
        # The ceiling is inclusive: max_retries == the ceiling still solves.
        fake, result = self.solve(
            monkeypatch, allow_remote_retries=True, max_retries=3
        )

        assert result.status == "infeasible"
        assert len(result.attempts) == 4
        assert fake.submit_calls == 4


class TestRedaction:
    """§20.5: the key never survives into anything that leaves the backend."""

    def test_key_in_a_transport_exception_is_masked(self, monkeypatch):
        fake = FakeDATransport(
            submit_response=OSError(f"TLS handshake failed for X-Api-Key {FAKE_KEY}")
        )

        error = expect_failure(monkeypatch, fake)

        message = str(error)
        assert FAKE_KEY not in message
        assert "***" in message
        assert FAKE_KEY not in "".join(traceback.format_exception(error))

    @pytest.mark.parametrize(
        "body",
        [
            "y" * 190 + " " + FAKE_KEY + " rejected",  # key straddles the 200 cut
            "x" * 180 + "\n" * 60 + FAKE_KEY + "\n   tail",  # collapse moves it onto the cut
        ],
        ids=["straddles_cut", "moved_by_collapse"],
    )
    def test_body_summary_masks_the_key_before_truncating(self, monkeypatch, body):
        # F-01: the summary helper must redact first; truncating or collapsing
        # first leaves a key fragment that no longer equals the env value.
        from annealbridge.solvers.fujitsu_da import _redacted_summary

        set_key(monkeypatch)
        summary = _redacted_summary(body)

        assert "***" in summary
        assert len(summary) <= 201  # the 200-character cap plus the ellipsis
        for start in range(len(FAKE_KEY) - 7):
            assert FAKE_KEY[start : start + 8] not in summary


class TestRedactionWithoutARegistry:
    """F-03 (2026-09-11 review): a *directly constructed* backend must redact.

    ``declare_credentials`` used to have exactly one production caller,
    ``SolverRegistry.__init__``. In a process that builds
    ``FujitsuDABackend(...)`` by hand and calls its public ``solve()`` —
    a supported use — the declaration table was therefore empty and
    ``redact`` did not know the key, so a vendor exception or response body
    quoting it reached the caller verbatim. The whole suite missed it because
    ``tests/conftest.py`` builds ``SolverRegistry.default()`` at import time;
    clearing ``_DECLARATIONS`` reproduces the clean-process state. The fix is
    the backend declaring its own credentials in ``__init__``.
    ``_SECRET_SOURCES`` is not touched: this backend registers none.
    """

    @pytest.fixture(autouse=True)
    def _clean_process(self, monkeypatch):
        monkeypatch.setattr(metadata_module, "_DECLARATIONS", {})
        monkeypatch.setenv("FUJITSU_DA_URL", "https://da.example.invalid")
        set_key(monkeypatch)

    def solve_directly(self, fake: FakeDATransport) -> SolverExecutionError:
        """One direct ``solve()`` on a hand-built backend; returns its error."""
        backend = FujitsuDABackend(transport=fake)
        with pytest.raises(SolverExecutionError) as exc_info:
            backend.solve(make_compiled(), make_preferences())
        return exc_info.value

    def test_the_cleared_table_really_is_the_reproduction(self):
        # Guard for the test itself: with nothing declared and the backend not
        # yet built, the key is not a redaction candidate at all.
        assert metadata_module.credential_env_vars() == []
        assert redact(f"bare={FAKE_KEY}") == f"bare={FAKE_KEY}"

    def test_a_vendor_exception_quoting_the_key_is_masked(self):
        error = self.solve_directly(
            FakeDATransport(submit_response=RuntimeError(f"bare={FAKE_KEY}"))
        )

        message = str(error)
        assert_no_key_fragment(message, FAKE_KEY)
        assert "***" in message
        assert_no_key_fragment("".join(traceback.format_exception(error)), FAKE_KEY)

    def test_a_response_body_quoting_the_key_is_masked(self):
        body = json.dumps({"message": f"Invalid request header: bare={FAKE_KEY}"}).encode()

        error = self.solve_directly(FakeDATransport(submit_response=(400, body)))

        message = str(error)
        assert error.code == "BACKEND_CONFIG_INVALID"
        assert_no_key_fragment(message, FAKE_KEY)
        assert "***" in message

    def test_a_best_effort_cleanup_warning_is_masked_too(self, caplog):
        # The DELETE/cancel path only logs; its warning goes through the same
        # redaction and must not leak either.
        fake = FakeDATransport(
            poll_responses={0: (500, f"bare={FAKE_KEY}".encode())},
            delete_response=(500, f"bare={FAKE_KEY}".encode()),
            cancel_response=(500, f"bare={FAKE_KEY}".encode()),
        )
        caplog.set_level(logging.DEBUG, logger="annealbridge")

        error = self.solve_directly(fake)

        assert_no_key_fragment(str(error), FAKE_KEY)
        assert caplog.records
        for record in caplog.records:
            assert_no_key_fragment(record.getMessage(), FAKE_KEY)
