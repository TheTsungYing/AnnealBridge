"""The names exported from the top-level ``annealbridge`` package
(src/annealbridge/__init__.py).

The package exports the names a program that solves a problem needs, each
the very object its defining subpackage holds, and loads them on first
access only: a bare ``import annealbridge`` runs no module of the package
and imports neither pydantic nor the solver stack.
"""

import importlib
import json
import subprocess
import sys
import types

import pytest

import annealbridge

EXPORTS: dict[str, str] = {
    "BackendRecommendationResult": "annealbridge.validation",
    "CancelToken": "annealbridge.orchestration",
    "ExecutionPolicy": "annealbridge.orchestration",
    "OptimizationProblem": "annealbridge.models",
    "OptimizationService": "annealbridge.orchestration",
    "ProblemValidationResult": "annealbridge.validation",
    "Solution": "annealbridge.models",
    "SolveCancelled": "annealbridge.orchestration",
    "SolveError": "annealbridge.models",
    "SolveResult": "annealbridge.models",
}


def test_all_is_exactly_the_documented_names():
    assert sorted(annealbridge.__all__) == sorted([*EXPORTS, "__version__"])


@pytest.mark.parametrize(("name", "module"), sorted(EXPORTS.items()))
def test_each_name_is_the_object_its_subpackage_defines(name, module):
    assert getattr(annealbridge, name) is getattr(importlib.import_module(module), name)


def test_version_is_the_package_version():
    from annealbridge.version import package_version

    assert isinstance(annealbridge.__version__, str)
    assert annealbridge.__version__ == package_version()


def test_from_import_works():
    from annealbridge import OptimizationProblem, __version__

    assert (
        OptimizationProblem
        is importlib.import_module("annealbridge.models").OptimizationProblem
    )
    assert __version__ == annealbridge.__version__


def test_dir_lists_every_exported_name():
    listed = dir(annealbridge)
    for name in annealbridge.__all__:
        assert name in listed


def test_an_unknown_name_raises_attribute_error():
    with pytest.raises(AttributeError, match="no_such_export"):
        annealbridge.no_such_export  # noqa: B018


def test_a_submodule_is_still_importable_from_the_package():
    # tests/mcp/test_server_metadata.py imports the module this way.
    from annealbridge import version

    assert isinstance(version, types.ModuleType)
    assert version is sys.modules["annealbridge.version"]


# Run in a fresh interpreter: this process has long since imported everything.
_LAZY_PROBE = """\
import json
import sys

import annealbridge

def snapshot():
    return {
        "heavy": sorted(
            name for name in ("pydantic", "numpy", "dimod", "importlib.metadata")
            if name in sys.modules
        ),
        "package": sorted(
            name for name in sys.modules if name.startswith("annealbridge.")
        ),
    }

before = snapshot()
annealbridge.OptimizationProblem
after = snapshot()
print(json.dumps({"before": before, "after": after}))
"""


def test_the_bare_import_loads_nothing_and_access_loads_only_its_module():
    completed = subprocess.run(
        [sys.executable, "-c", _LAZY_PROBE],
        capture_output=True,
        timeout=120,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr.decode("utf-8", "replace")
    report = json.loads(completed.stdout)

    assert report["before"] == {"heavy": [], "package": []}
    # The probe can see an import happen: the access did load pydantic.
    assert "pydantic" in report["after"]["heavy"]
    loaded = report["after"]["package"]
    assert "annealbridge.models" in loaded
    assert "annealbridge.orchestration" not in loaded
    assert "annealbridge.solvers" not in loaded


def test_the_readme_quick_start_runs_from_the_top_level_names():
    from annealbridge import OptimizationProblem, OptimizationService

    problem = OptimizationProblem.model_validate(
        {
            "version": "1.0",
            "name": "knapsack",
            "variables": [{"name": n, "type": "binary"} for n in ["a", "b", "c", "d"]],
            "objective": {
                "direction": "maximize",
                "linear_terms": [
                    {"variable": "a", "coefficient": 10},
                    {"variable": "b", "coefficient": 8},
                    {"variable": "c", "coefficient": 7},
                    {"variable": "d", "coefficient": 6},
                ],
            },
            "constraints": [
                {
                    "id": "capacity",
                    "type": "hard",
                    "operator": "<=",
                    "rhs": 10,
                    "terms": [
                        {"variable": "a", "coefficient": 6},
                        {"variable": "b", "coefficient": 5},
                        {"variable": "c", "coefficient": 4},
                        {"variable": "d", "coefficient": 3},
                    ],
                }
            ],
        }
    )

    result = OptimizationService().solve(problem)

    assert result.status == "success"
    assert result.solutions[0].variables == {"a": 1, "b": 0, "c": 1, "d": 0}
    assert result.solutions[0].objective_value == 17.0
