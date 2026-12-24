"""Architecture test: a fifth backend needs zero core changes (3a spec §13.1).

``FakeDeclaredBackend`` (``tests/fakes/declared_backend.py``) is registered
next to every default backend. The service, the validator and the
capabilities view must handle it purely from its declaration:

* the capabilities view and the service read the same policy limit for
  its custom ``iterations`` key (drift 1 of the 3a plan);
* its declared parameter limit is enforced by the generic check, never
  clamped, under its own (uncatalogued) error code;
* the validator's advisory warnings follow the capability flags;
* a policy that lacks the declared key is refused at construction;
* ``service.recommend()`` lists it as usable, ranked purely from its
  declaration (3a step 9);
* its credential (env var / header declared in ``capabilities.credentials``)
  is masked by the shared redaction the moment it is registered — no edit
  to ``solvers/metadata.py`` (2026-09-09 review F-10);
* and every *shipped* backend that declares a credential env var declares it
  from its own ``__init__`` too, so a directly constructed backend (no
  registry involved) redacts its key as well (2026-09-11 review F-03);
* declaring ``supports_interrupt`` (and taking ``interrupt`` in ``solve``)
  is all it takes to accept ``solver.wall_clock_limit_seconds`` and receive
  the interrupt; without the flag the limit is refused as
  WALL_CLOCK_LIMIT_UNSUPPORTED (batch 6 J).

The proof that none of this needed a code change is
``test_core_sources_never_mention_the_fake``: the files the fake flows
through do not contain its name, its error code or its credential names.
"""

import itertools
import json
import logging
from pathlib import Path

import pytest

import annealbridge.solvers.metadata as metadata_module
import annealbridge.solvers.ocean as ocean_module
from annealbridge.config import SettingsError
from annealbridge.exceptions import SolverExecutionError
from annealbridge.interfaces.capabilities import build_capabilities
from annealbridge.interfaces.composition import build_state_from_policy
from annealbridge.interrupt import CancelToken, Interrupt
from annealbridge.models import OptimizationProblem, SolverPreferences, catalog_error
from annealbridge.orchestration import ExecutionPolicy, OptimizationService
from annealbridge.solvers import SolverRegistry
from annealbridge.solvers.metadata import guarded_call, redact
from tests.conftest import EXAMPLES_DIR
from tests.fakes.declared_backend import (
    FAKE_CREDENTIAL_ENV,
    FAKE_CREDENTIAL_HEADER,
    FAKE_DECLARED_NAME,
    FAKE_LIMIT_ERROR_CODE,
    FAKE_LIMIT_KEY,
    FakeDeclaredBackend,
)
from tests.fakes.declared_interruptible_backend import (
    NOT_PASSED,
    FakeInterruptibleBackend,
)
from tests.fakes.dense_problem import dense_problem

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src" / "annealbridge"
KNAPSACK = EXAMPLES_DIR / "knapsack.json"

ITERATIONS_LIMIT = 1000.0

# The files §13.1 requires to stay untouched when a backend is added.
CORE_FILES_THE_FAKE_FLOWS_THROUGH = [
    "orchestration/optimizer.py",
    "orchestration/candidates.py",
    "orchestration/messages.py",
    "orchestration/postprocess.py",
    "orchestration/limits.py",
    "orchestration/policy.py",
    "orchestration/routing.py",
    "interfaces/capabilities.py",
    "validation/problem_validator.py",
    # Review F-10: the redaction data is declared by the backend, so the
    # shared redaction module is on the zero-change list too.
    "solvers/metadata.py",
    # Batch 6 (J): the interrupt a backend declaring supports_interrupt
    # receives, and the solver protocol that documents it.
    "interrupt.py",
    "solvers/base.py",
]

# Never a real key; hyphenated so no vendor token-shape pattern could match
# it — only the declared env var can mask it.
FAKE_KEY = "sk-7thvendor-SUPERSECRET-0123456789"


def _credential_bearing_backends() -> list:
    """``(backend_class, env_vars)`` for every default backend that declares
    credential environment variables — derived from the registry, never a
    fixed list, so a new backend joins the check by declaring (review F-03)."""
    defaults = SolverRegistry.default()
    params = []
    for name in defaults.names():
        backend = defaults.get(name)
        env_vars = tuple(backend.capabilities.credentials.env_vars)
        if env_vars:
            params.append(pytest.param(type(backend), env_vars, id=name))
    assert params, "the default registry must contain credential-bearing backends"
    return params


CREDENTIAL_BEARING_BACKENDS = _credential_bearing_backends()


def make_registry(fake: FakeDeclaredBackend) -> SolverRegistry:
    """Every default backend (built dynamically, not a fixed count) plus the fake."""
    defaults = SolverRegistry.default()
    backends = {name: defaults.get(name) for name in defaults.names()}
    assert FAKE_DECLARED_NAME not in backends
    backends[FAKE_DECLARED_NAME] = fake
    return SolverRegistry(backends)


def make_policy(**overrides) -> ExecutionPolicy:
    return ExecutionPolicy(
        allow_remote=True, limits={FAKE_LIMIT_KEY: ITERATIONS_LIMIT}, **overrides
    )


def make_knapsack(**preferences) -> OptimizationProblem:
    """``examples/knapsack.json`` routed to the fake backend.

    ``SolverPreferences.backend`` is a Literal of the shipped backend names
    (spec §13.2 allows that list to live in ``models/problem.py``), so a
    test-only backend cannot be named through ``model_validate``. The
    preferences are built with ``model_construct`` instead: everything
    downstream (validator, limits, service) reads the object and never
    re-validates it, which is exactly the path a real fifth backend takes
    once its name is added to the Literal.
    """
    payload = json.loads(KNAPSACK.read_text(encoding="utf-8"))
    problem = OptimizationProblem.model_validate(payload)
    solver = SolverPreferences.model_construct(backend=FAKE_DECLARED_NAME, **preferences)
    return problem.model_copy(update={"solver": solver})


@pytest.fixture
def fake() -> FakeDeclaredBackend:
    return FakeDeclaredBackend()


@pytest.fixture
def registry(fake) -> SolverRegistry:
    return make_registry(fake)


@pytest.fixture
def policy() -> ExecutionPolicy:
    return make_policy()


@pytest.fixture
def service(registry, policy) -> OptimizationService:
    return OptimizationService(registry=registry, policy=policy)


class TestCapabilitiesView:
    def test_limits_come_from_the_policy_custom_key(self, registry, policy):
        capabilities = build_capabilities(registry, policy)
        (entry,) = [b for b in capabilities.backends if b.name == FAKE_DECLARED_NAME]
        # The declared key, then the two service-level ceilings every
        # backend carries (spec §11.4): remote retries by the ``remote``
        # flag, then top_k.
        assert entry.limits == {
            f"max_{FAKE_LIMIT_KEY}": ITERATIONS_LIMIT,
            "max_remote_retries": 3,
            "max_top_k": 1000,
            # Not exhaustive, so the post-processing ceilings follow.
            "max_postprocess_candidates": 100,
            "max_postprocess_evaluations": 20_000_000,
            # Every backend last: the template expansion ceiling (schema
            # 1.3 spec §14.9), applied before any backend runs.
            "max_template_bindings": 250_000,
        }
        assert entry.available is True
        assert entry.enabled is True
        assert entry.remote is True
        assert entry.unavailable_reason is None

    def test_default_backends_are_still_listed(self, registry, policy):
        names = [b.name for b in build_capabilities(registry, policy).backends]
        assert names == registry.names()
        assert names[-1] == FAKE_DECLARED_NAME

    def test_view_and_service_share_one_limit_source(self, registry, policy, fake):
        # The view's number is exactly what the service compares against.
        (entry,) = [
            b
            for b in build_capabilities(registry, policy).backends
            if b.name == FAKE_DECLARED_NAME
        ]
        assert entry.limits[f"max_{FAKE_LIMIT_KEY}"] == policy.limit(FAKE_LIMIT_KEY)
        assert policy.limits_for(fake.capabilities) == entry.limits


class TestSolveThroughTheDeclaredLimit:
    def test_over_limit_is_refused_under_the_declared_code(self, service, fake):
        result = service.solve(make_knapsack(num_reads=5000))

        assert result.status == "resource_limit_exceeded"
        assert result.backend == FAKE_DECLARED_NAME
        assert result.solutions == []
        (error,) = result.errors
        assert error.code == FAKE_LIMIT_ERROR_CODE
        assert "5000" in error.message
        assert "1000" in error.message
        assert error.retryable is False
        # Never clamped: the backend was not called at all.
        assert fake.solve_calls == 0

    def test_uncatalogued_code_has_no_recommended_action(self, service):
        # FAKE_ITERATIONS_LIMIT is not in the catalog; catalog_error's
        # existing behaviour for unknown codes is recommended_action=None.
        assert catalog_error(FAKE_LIMIT_ERROR_CODE, "x").recommended_action is None
        result = service.solve(make_knapsack(num_reads=5000))
        assert result.errors[0].recommended_action is None

    def test_within_limit_solves_successfully(self, service, fake):
        result = service.solve(make_knapsack(num_reads=10))

        assert result.status == "success"
        assert result.backend == FAKE_DECLARED_NAME
        assert result.errors == []
        assert fake.solve_calls == 1
        assert fake.last_preferences is not None
        assert fake.last_preferences.num_reads == 10
        best = result.solutions[0]
        assert best.variables == {"item_a": 1, "item_b": 0, "item_c": 1, "item_d": 0}
        assert best.objective_value == 17
        assert best.hard_constraints_satisfied is True

    def test_exactly_at_limit_is_allowed(self, service, fake):
        result = service.solve(make_knapsack(num_reads=int(ITERATIONS_LIMIT)))
        assert result.status == "success"
        assert fake.solve_calls == 1


class TestValidateFollowsTheDeclaration:
    def test_seed_is_reported_ignored_without_any_name_list(self, service):
        result = service.validate(make_knapsack(seed=7))

        assert result.valid is True
        codes = [warning.code for warning in result.warnings]
        assert "SEED_IGNORED" in codes
        assert "UNKNOWN_BACKEND" not in codes
        (warning,) = [w for w in result.warnings if w.code == "SEED_IGNORED"]
        assert warning.path == "solver.seed"
        assert FAKE_DECLARED_NAME in warning.message

    def test_without_seed_there_is_no_seed_warning(self, service):
        result = service.validate(make_knapsack())
        assert result.valid is True
        assert "SEED_IGNORED" not in [w.code for w in result.warnings]


class TestPolicyMustSupplyTheDeclaredKey:
    def test_service_refuses_to_build_without_the_key(self, registry):
        policy = ExecutionPolicy(allow_remote=True)  # no "iterations"
        with pytest.raises(ValueError) as excinfo:
            OptimizationService(registry=registry, policy=policy)
        message = str(excinfo.value)
        assert FAKE_DECLARED_NAME in message
        assert FAKE_LIMIT_KEY in message

    def test_composition_root_reports_it_as_a_settings_error(self, registry):
        policy = ExecutionPolicy(allow_remote=True)
        with pytest.raises(SettingsError) as excinfo:
            build_state_from_policy(policy, registry)
        message = str(excinfo.value)
        assert FAKE_DECLARED_NAME in message
        assert FAKE_LIMIT_KEY in message

    def test_composition_root_builds_with_the_key(self, registry, policy):
        state = build_state_from_policy(policy, registry)
        assert FAKE_DECLARED_NAME in state.registry.names()
        assert state.service.solve(make_knapsack(num_reads=10)).status == "success"


class TestRecommendFollowsTheDeclaration:
    def test_fake_is_listed_and_usable(self, service, fake):
        result = service.recommend(make_knapsack())

        assert result.valid is True
        (entry,) = [e for e in result.recommendations if e.backend == FAKE_DECLARED_NAME]
        assert entry.usable is True
        assert entry.blocking == []
        assert entry.model_type == "bqm"
        # Remote, BQM, multiple samples: tier 4 with no single-sample note.
        assert entry.reasons == ["R_REMOTE"]
        assert fake.solve_calls == 0

    def test_over_limit_preference_makes_it_unusable(self, service, fake):
        result = service.recommend(make_knapsack(num_reads=5000))

        (entry,) = [e for e in result.recommendations if e.backend == FAKE_DECLARED_NAME]
        assert entry.usable is False
        assert [b.code for b in entry.blocking] == [FAKE_LIMIT_ERROR_CODE]
        assert entry.reasons == ["R_UNUSABLE", "R_REMOTE"]
        assert fake.solve_calls == 0

    def test_declared_structure_strength_is_matched_without_a_name(
        self, monkeypatch, service, fake
    ):
        """2026-09-17: ``strong_on_large_dense`` is read from the declaration
        alone; on a large dense unconstrained problem the fake earns
        R_DENSE_STRENGTH, on the knapsack it does not."""
        declared = fake.capabilities.model_copy(update={"strong_on_large_dense": True})
        monkeypatch.setattr(type(fake), "capabilities", property(lambda self: declared))
        dense = dense_problem(500)

        (entry,) = [
            e
            for e in service.recommend(dense).recommendations
            if e.backend == FAKE_DECLARED_NAME
        ]
        assert entry.reasons == ["R_REMOTE", "R_DENSE_STRENGTH"]
        (entry,) = [
            e
            for e in service.recommend(make_knapsack()).recommendations
            if e.backend == FAKE_DECLARED_NAME
        ]
        assert entry.reasons == ["R_REMOTE"]
        assert fake.solve_calls == 0

    def test_declared_exact_count_strength_moves_it_ahead_without_a_name(
        self, monkeypatch, service, fake
    ):
        """2026-12-24: as a local backend the fake, registered last, ranks
        last among the undeclared heuristics; declaring
        ``strong_on_exact_counts`` is all it takes to pass them on a problem
        whose every variable is under an exactly-N rule."""
        payload = json.loads((EXAMPLES_DIR / "assignment.json").read_text(encoding="utf-8"))
        assignment = OptimizationProblem.model_validate(payload)
        local = fake.capabilities.model_copy(update={"remote": False})

        def ranking(caps):
            monkeypatch.setattr(type(fake), "capabilities", property(lambda self: caps))
            entries = service.recommend(assignment).recommendations
            order = [e.backend for e in entries]
            (entry,) = [e for e in entries if e.backend == FAKE_DECLARED_NAME]
            return order, entry.reasons

        order, reasons = ranking(local)
        assert order.index(FAKE_DECLARED_NAME) > order.index("simulated_annealing")
        assert reasons == ["R_LOCAL_HEURISTIC"]

        order, reasons = ranking(local.model_copy(update={"strong_on_exact_counts": True}))
        assert order.index(FAKE_DECLARED_NAME) < order.index("simulated_annealing")
        assert reasons == ["R_LOCAL_HEURISTIC", "R_EXACT_COUNT_STRENGTH"]
        assert fake.solve_calls == 0

    def test_every_default_backend_is_still_ranked(self, service, registry):
        result = service.recommend(make_knapsack())
        assert sorted(e.backend for e in result.recommendations) == sorted(
            registry.names()
        )
        assert [e.rank for e in result.recommendations] == list(
            range(1, len(registry.names()) + 1)
        )


class TestCredentialsFollowTheDeclaration:
    """Review F-10: the fake's key is masked because it *declared* the env
    var and header, not because ``solvers/metadata.py`` knows the vendor."""

    @pytest.fixture(autouse=True)
    def _key_in_env(self, monkeypatch):
        monkeypatch.setenv(FAKE_CREDENTIAL_ENV, FAKE_KEY)

    def test_declared_env_value_is_masked_once_registered(self, registry):
        assert FAKE_KEY not in redact(f"auth failed for key {FAKE_KEY}")
        assert redact(f"auth failed for key {FAKE_KEY}") == "auth failed for key ***"

    def test_declared_header_line_is_masked_even_for_an_unknown_value(self, registry):
        text = f"400 Bad Request\n{FAKE_CREDENTIAL_HEADER}: some-other-key-value\n"
        assert redact(text) == f"400 Bad Request\n{FAKE_CREDENTIAL_HEADER}: ***\n"
        json_form = f'{{"{FAKE_CREDENTIAL_HEADER}": "some-other-key-value"}}'
        assert redact(json_form) == f'{{"{FAKE_CREDENTIAL_HEADER}": "***"}}'

    def test_guarded_call_never_lets_the_key_out(self, registry):
        def fail():
            raise RuntimeError(f"401 Unauthorized ({FAKE_CREDENTIAL_HEADER} {FAKE_KEY})")

        with pytest.raises(SolverExecutionError) as excinfo:
            guarded_call("Acme solve failed", lambda exc: "REMOTE_SOLVER_ERROR", fail)

        message = str(excinfo.value)
        assert FAKE_KEY not in message
        assert "***" in message
        assert excinfo.value.__cause__ is None

    def test_full_solve_failure_leaks_nothing(self, policy, caplog):
        fake = FakeDeclaredBackend(
            raise_on_solve=RuntimeError(f"vendor rejected key {FAKE_KEY}")
        )
        service = OptimizationService(registry=make_registry(fake), policy=policy)
        caplog.set_level(logging.DEBUG, logger="annealbridge")

        result = service.solve(make_knapsack(num_reads=10))

        assert result.status == "solver_error"
        assert result.backend == FAKE_DECLARED_NAME
        assert fake.solve_calls == 1
        assert FAKE_KEY not in result.model_dump_json()
        assert "***" in result.errors[0].message
        assert caplog.records
        for record in caplog.records:
            assert FAKE_KEY not in record.getMessage()

    def test_masking_really_comes_from_the_declaration(self, monkeypatch):
        # With no declaration at all the value is not a candidate: the
        # protection is the declaration, not something hidden in the core.
        monkeypatch.setattr(metadata_module, "_DECLARATIONS", {})
        assert redact(f"key {FAKE_KEY}") == f"key {FAKE_KEY}"
        SolverRegistry({FAKE_DECLARED_NAME: FakeDeclaredBackend()})
        assert redact(f"key {FAKE_KEY}") == "key ***"

    def test_a_backend_that_declares_nothing_masks_nothing_and_breaks_nothing(
        self, monkeypatch
    ):
        defaults = SolverRegistry.default()
        local = {
            name: defaults.get(name)
            for name in defaults.names()
            if not defaults.get(name).capabilities.remote
        }
        assert local
        # Only *after* the default registry has been built: building one
        # (re)declares every shipped backend.
        monkeypatch.setattr(metadata_module, "_DECLARATIONS", {})
        SolverRegistry(local)
        assert redact(f"key {FAKE_KEY}") == f"key {FAKE_KEY}"
        assert metadata_module.credential_env_vars() == []


class TestEveryCredentialBearingBackendDeclaresOnConstruction:
    """Review F-03: a registry is not the only way a backend is used.

    A caller may build a backend directly (``FujitsuDABackend(...)``,
    ``DWaveQPUBackend(sampler_factory=...)``) and call its public ``solve()``.
    If the credential declaration only reached the redaction layer through
    ``SolverRegistry``, that path would quote vendor response bodies with the
    key unmasked. So every backend that declares credential env vars must
    declare them in its own ``__init__`` as well — generated from
    ``SolverRegistry.default()`` so a new backend is covered the moment
    it declares a credential, with no edit to this test.
    """

    @pytest.fixture(autouse=True)
    def _no_ocean_config_secrets(self, monkeypatch):
        # Clearing ``_SECRET_SOURCES`` does not stop a D-Wave constructor from
        # registering the ``ocean_config`` source again, and with
        # dwave-cloud-client installed that source reads Ocean's merged
        # configuration — where the env token wins — so it would mask FAKE_KEY
        # with no declaration at all. ``register_ocean_config_token`` looks
        # ``_ocean_config_secrets`` up by module-global name when it runs, so
        # the source a constructor registers here yields nothing and the
        # D-Wave proof, like every other, can only come from the declaration.
        monkeypatch.setattr(ocean_module, "_ocean_config_secrets", lambda: ())
        monkeypatch.setattr(ocean_module, "_resolve_ocean_config", lambda: ("ok", None))

    @pytest.mark.parametrize("backend_class, env_vars", CREDENTIAL_BEARING_BACKENDS)
    def test_construction_alone_declares_the_env_vars(
        self, backend_class, env_vars, monkeypatch
    ):
        # Cleared first: what follows can only come from the constructor.
        monkeypatch.setattr(metadata_module, "_DECLARATIONS", {})
        assert metadata_module.credential_env_vars() == []

        # Every constructor argument of a shipped backend is optional.
        backend = backend_class()

        declared = metadata_module.credential_env_vars()
        for env_var in env_vars:
            assert env_var in declared, backend.name

    @pytest.mark.parametrize("backend_class, env_vars", CREDENTIAL_BEARING_BACKENDS)
    def test_the_live_value_is_masked_without_any_registry(
        self, backend_class, env_vars, monkeypatch
    ):
        monkeypatch.setattr(metadata_module, "_DECLARATIONS", {})
        # The secret sources are process-wide too: with dwave-cloud-client
        # installed, the ``ocean_config`` source an earlier constructor
        # registered reads Ocean's merged config — where the env token wins —
        # and would mask FAKE_KEY on its own. Isolate them the same way, so
        # what follows can only come from this constructor.
        monkeypatch.setattr(metadata_module, "_SECRET_SOURCES", {})
        for env_var in env_vars:
            monkeypatch.setenv(env_var, FAKE_KEY)
        # FAKE_KEY matches no vendor value pattern, so only the declared env
        # var can mask it — and nothing is declared yet.
        assert redact(f"key {FAKE_KEY}") == f"key {FAKE_KEY}"

        backend_class()

        assert redact(f"key {FAKE_KEY}") == "key ***"


class TestInterruptFollowsTheDeclaration:
    """Batch 6 (J), time-limit spec §9 item 8: the wall-clock limit and the
    interrupt reach a backend through ``supports_interrupt`` alone.

    ``FakeInterruptibleBackend`` is the declared fake with that one flag set
    and a keyword-only ``interrupt`` on ``solve``; the plain fake declares
    neither. Neither fake is named in the service, the validator or the
    interrupt module (``test_core_sources_never_mention_the_fake``).
    """

    LIMIT = 30.0

    @staticmethod
    def service_for(fake, **kwargs) -> OptimizationService:
        return OptimizationService(
            registry=make_registry(fake), policy=make_policy(), **kwargs
        )

    def test_a_declared_backend_is_handed_the_interrupt(self):
        fake = FakeInterruptibleBackend()
        service = self.service_for(fake)

        result = service.solve(
            make_knapsack(num_reads=10, wall_clock_limit_seconds=self.LIMIT)
        )

        assert result.status == "success"
        assert result.errors == []
        assert result.wall_clock_limit_reached is False
        assert "WALL_CLOCK_LIMIT_REACHED" not in [w.code for w in result.warnings]
        (interrupt,) = fake.interrupts
        assert isinstance(interrupt, Interrupt)
        assert interrupt.should_stop() is False

    def test_a_cancel_token_alone_also_reaches_it(self):
        fake = FakeInterruptibleBackend()
        service = self.service_for(fake)

        result = service.solve(make_knapsack(num_reads=10), cancel=CancelToken())

        assert result.status == "success"
        (interrupt,) = fake.interrupts
        assert isinstance(interrupt, Interrupt)

    def test_without_limit_or_token_it_gets_the_plain_call(self):
        # Spec §4.2: no limit and no token means no Interrupt at all, and
        # the keyword is not even passed.
        fake = FakeInterruptibleBackend()
        service = self.service_for(fake)

        assert service.solve(make_knapsack(num_reads=10)).status == "success"
        assert fake.interrupts == [NOT_PASSED]

    def test_validate_and_recommend_accept_the_limit(self):
        fake = FakeInterruptibleBackend()
        service = self.service_for(fake)
        problem = make_knapsack(wall_clock_limit_seconds=self.LIMIT)

        validation = service.validate(problem)
        assert validation.valid is True
        (entry,) = [
            e
            for e in service.recommend(problem).recommendations
            if e.backend == FAKE_DECLARED_NAME
        ]
        assert entry.usable is True
        assert entry.blocking == []
        assert fake.solve_calls == 0

    def test_an_interrupted_result_is_flagged_from_the_declaration(self):
        # A clock that leaps ten seconds per reading: the deadline has
        # passed by the time the backend polls, so it returns zero reads
        # with ``interrupted`` -- and the service flags the result.
        clock = itertools.count(start=0.0, step=10.0).__next__
        fake = FakeInterruptibleBackend()
        service = self.service_for(fake, clock=clock)

        result = service.solve(
            make_knapsack(num_reads=10, wall_clock_limit_seconds=1.0)
        )

        assert fake.solve_calls == 1
        assert result.status == "infeasible"
        assert result.solutions == []
        assert result.wall_clock_limit_reached is True
        assert [a.wall_clock_limit_reached for a in result.attempts] == [True]
        assert result.attempts[0].samples_received == 0
        assert "WALL_CLOCK_LIMIT_REACHED" in [w.code for w in result.warnings]

    def test_an_undeclared_backend_refuses_the_limit_everywhere(self, service, fake):
        problem = make_knapsack(num_reads=10, wall_clock_limit_seconds=self.LIMIT)

        validation = service.validate(problem)
        assert validation.valid is False
        assert [e.code for e in validation.errors] == ["WALL_CLOCK_LIMIT_UNSUPPORTED"]
        assert validation.errors[0].path == "solver.wall_clock_limit_seconds"

        result = service.solve(problem)
        assert result.status == "invalid_problem"
        assert [e.code for e in result.errors] == ["WALL_CLOCK_LIMIT_UNSUPPORTED"]

        (entry,) = [
            e
            for e in service.recommend(problem).recommendations
            if e.backend == FAKE_DECLARED_NAME
        ]
        assert entry.usable is False
        assert [b.code for b in entry.blocking] == ["WALL_CLOCK_LIMIT_UNSUPPORTED"]
        assert fake.solve_calls == 0

    def test_an_undeclared_backend_gets_the_plain_call_under_a_token(
        self, service, fake
    ):
        # Its ``solve`` takes no ``interrupt``: passing one would be a
        # TypeError turned solver_error. For it a token acts only at the
        # service's own checkpoints.
        result = service.solve(make_knapsack(num_reads=10), cancel=CancelToken())

        assert result.status == "success"
        assert fake.solve_calls == 1

    def test_declaring_it_without_the_keyword_fails_at_construction(self):
        declared = FakeInterruptibleBackend().capabilities

        class DeclaresButCannot(FakeDeclaredBackend):
            capabilities = property(lambda self: declared)

        with pytest.raises(ValueError) as excinfo:
            self.service_for(DeclaresButCannot())
        message = str(excinfo.value)
        assert FAKE_DECLARED_NAME in message
        assert "supports_interrupt" in message


def test_core_sources_never_mention_the_fake() -> None:
    """§13.1: registering the fake required no edit to the core files."""
    for relative in CORE_FILES_THE_FAKE_FLOWS_THROUGH:
        source = (SRC_ROOT / relative).read_text(encoding="utf-8")
        assert FAKE_DECLARED_NAME not in source, relative
        assert FAKE_LIMIT_ERROR_CODE not in source, relative
        assert FAKE_CREDENTIAL_ENV not in source, relative
        assert FAKE_CREDENTIAL_HEADER not in source, relative

