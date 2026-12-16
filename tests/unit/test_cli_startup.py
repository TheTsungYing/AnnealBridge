"""The light CLI paths load none of the heavy modules.

``--version``, ``--help``, ``<command> --help`` and ``example`` only print
fixed text, so they must not import the models, the solvers, numpy or dimod:
``interfaces/cli/main.py`` keeps those imports inside the functions that use
them. Each case runs the CLI in a fresh interpreter and reports which of the
watched modules ended up in ``sys.modules``. A subprocess is required because
inside the pytest process other tests have long since imported every one of
them. A positive control runs ``solve`` through the same probe to show that
it does detect a loaded module.
"""

import json
import subprocess
import sys

import pytest

from tests.conftest import EXAMPLES_DIR
from tests.unit.test_cli_parity import _platform_env

# Modules the light paths must not load.
HEAVY_MODULES = (
    "numpy",
    "dimod",
    "dwave",
    "pydantic_settings",
    "annealbridge.models",
    "annealbridge.validation",
    "annealbridge.config",
    "annealbridge.orchestration",
    "annealbridge.solvers",
    "annealbridge.compiler",
    "annealbridge.interfaces.composition",
    "annealbridge.interfaces.capabilities",
    "annealbridge.interfaces.problem_input",
)

# Marks the probe's report: the last stderr line, after anything the command
# itself wrote there.
PROBE_MARKER = "ANNEALBRIDGE-STARTUP-PROBE:"

# Runs the CLI with the given arguments, catches its exit, then writes the
# exit code and the watched modules found in ``sys.modules`` as one JSON
# line on stderr. stdout is left to the command alone.
_PROBE = f"""\
import json
import sys

from annealbridge.interfaces.cli.main import main

watched = {list(HEAVY_MODULES)!r}
sys.argv = ["annealbridge", *sys.argv[1:]]
code = 0
try:
    main()
except SystemExit as exc:
    if exc.code is None:
        code = 0
    elif isinstance(exc.code, int):
        code = exc.code
    else:
        code = 1
sys.stdout.flush()
report = {{"exit_code": code, "loaded": [m for m in watched if m in sys.modules]}}
sys.stderr.write("\\n{PROBE_MARKER}" + json.dumps(report) + "\\n")
sys.stderr.flush()
"""


def _probe(*args: str) -> tuple[int, list[str], str]:
    """Run the CLI with ``args`` under the probe.

    Returns the command's exit code, the watched modules that were loaded,
    and the full stderr text for failure messages.
    """
    result = subprocess.run(
        [sys.executable, "-c", _PROBE, *args],
        capture_output=True,
        timeout=120,
        env=_platform_env(),
    )
    stderr = result.stderr.decode("utf-8", "replace")
    assert result.returncode == 0, f"probe process failed:\n{stderr}"
    report_lines = [
        line for line in stderr.splitlines() if line.startswith(PROBE_MARKER)
    ]
    assert report_lines, f"probe report missing from stderr:\n{stderr}"
    report = json.loads(report_lines[-1][len(PROBE_MARKER) :])
    return report["exit_code"], report["loaded"], stderr


@pytest.mark.parametrize(
    "argv",
    [
        ["--version"],
        ["--help"],
        ["solve", "--help"],
        ["example"],
        ["example", "knapsack"],
    ],
    ids=lambda argv: " ".join(argv),
)
def test_light_paths_load_no_heavy_module(argv):
    exit_code, loaded, stderr = _probe(*argv)

    assert exit_code == 0, f"'annealbridge {' '.join(argv)}' failed:\n{stderr}"
    assert loaded == [], (
        f"'annealbridge {' '.join(argv)}' loaded heavy modules: {', '.join(loaded)}"
    )


def test_the_probe_detects_modules_a_solve_loads():
    exit_code, loaded, stderr = _probe("solve", str(EXAMPLES_DIR / "knapsack.json"))

    assert exit_code == 0, f"'annealbridge solve' failed:\n{stderr}"
    assert "dimod" in loaded, f"loaded: {loaded}"
    assert "annealbridge.solvers" in loaded, f"loaded: {loaded}"
