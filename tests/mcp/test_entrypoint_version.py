"""``--version`` through the MCP entry-point shim, with and without ``mcp``.

The shim answers ``--version`` before it imports the server, so a core-only
install (no ``[mcp]`` extra) still prints the version and exits 0, adding one
stderr note that the server itself needs the extra. Every other argument on a
core-only install keeps failing with the install hint and exit code 2. With
the extra installed the output is exactly what the server's own ``--version``
prints, and the server is never entered.

A core-only install is simulated as in ``tests/unit/test_mcp_entrypoint.py``
by dropping the MCP modules from ``sys.modules``, but ``mcp`` and ``anyio``
are then hidden from the import system rather than mapped to ``None`` (see
:class:`_ExtraHidingFinder`), so the exact install-hint message can be
asserted. Everything runs in-process.
"""

import sys
from importlib import metadata

import pytest

from annealbridge.interfaces import mcp_entrypoint

MCP_INTERFACE_PACKAGE = "annealbridge.interfaces.mcp"
PROGS = ["annealbridge-mcp", "annealbridge mcp"]


def _expected_version_line() -> str:
    return f"annealbridge {metadata.version('annealbridge')}\n"


def _is_extra_only_module(name: str) -> bool:
    """``mcp`` and ``anyio`` (both shipped by the ``[mcp]`` extra) or one of
    their submodules."""
    return any(name == top or name.startswith(top + ".") for top in ("mcp", "anyio"))


class _ExtraHidingFinder:
    """A ``sys.meta_path`` stand-in that finds nothing for the extra's
    packages and defers to the real finders for everything else.

    A ``None`` entry in ``sys.modules`` is not used here: importing
    ``mcp.server`` under it fails with ``name="mcp.server"`` ("'mcp' is not a
    package"), which the shim rightly reads as an incompatible release.
    Finding no spec reproduces a real core-only install exactly: importing
    ``mcp.server`` fails with ``name="mcp"``, and
    ``importlib.util.find_spec("mcp")`` returns ``None``."""

    def __init__(self, finders: list) -> None:
        self._finders = finders

    def find_spec(self, fullname, path, target=None):
        if _is_extra_only_module(fullname):
            return None
        for finder in self._finders:
            find_spec = getattr(finder, "find_spec", None)
            if find_spec is None:
                continue
            spec = find_spec(fullname, path, target)
            if spec is not None:
                return spec
        return None

    def find_distributions(self, context=None):
        """Installed-distribution metadata is still found through the real
        finders: ``importlib.metadata`` asks ``sys.meta_path`` for it, and
        the version being printed is read from there."""
        for finder in self._finders:
            find_distributions = getattr(finder, "find_distributions", None)
            if find_distributions is not None:
                yield from find_distributions(context)


def _simulate_core_only_install(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make ``mcp`` and ``anyio`` absent, as on an install without the extra.

    ``monkeypatch`` restores ``sys.modules`` and ``sys.meta_path``
    afterwards, so other tests keep the module objects they were loaded
    with."""
    for name in list(sys.modules):
        if (
            name == MCP_INTERFACE_PACKAGE
            or name.startswith(MCP_INTERFACE_PACKAGE + ".")
            or _is_extra_only_module(name)
        ):
            monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.setattr(sys, "meta_path", [_ExtraHidingFinder(list(sys.meta_path))])


def _record_server_main(monkeypatch: pytest.MonkeyPatch) -> list[tuple]:
    """Replace ``server.main`` with a recorder; the list stays empty unless
    the shim delegates to the server."""
    from annealbridge.interfaces.mcp import server

    calls: list[tuple] = []
    monkeypatch.setattr(
        server, "main", lambda *args, **kwargs: calls.append((args, kwargs))
    )
    return calls


@pytest.mark.parametrize("prog", PROGS)
@pytest.mark.parametrize(
    "argv",
    [["--version"], ["--transport", "stdio", "--version"]],
    ids=["version-alone", "version-with-other-arguments"],
)
def test_core_only_version_prints_the_version_and_a_note_and_exits_0(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    argv: list[str],
    prog: str,
) -> None:
    """Without the extra, ``--version`` still answers from either entry
    point: the version on stdout, exactly one note line on stderr, exit 0."""
    _simulate_core_only_install(monkeypatch)

    with pytest.raises(SystemExit) as excinfo:
        mcp_entrypoint.run(argv, prog=prog)

    assert excinfo.value.code == 0
    captured = capsys.readouterr()
    assert captured.out == _expected_version_line()
    assert captured.err == mcp_entrypoint.MISSING_EXTRA_NOTE + "\n"


def test_core_only_console_script_version_reads_sys_argv(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The console script's ``main()`` reads ``sys.argv`` and answers the
    same way on a core-only install."""
    _simulate_core_only_install(monkeypatch)
    monkeypatch.setattr(sys, "argv", ["annealbridge-mcp", "--version"])

    with pytest.raises(SystemExit) as excinfo:
        mcp_entrypoint.main()

    assert excinfo.value.code == 0
    captured = capsys.readouterr()
    assert captured.out == _expected_version_line()
    assert captured.err == mcp_entrypoint.MISSING_EXTRA_NOTE + "\n"


@pytest.mark.parametrize("prog", PROGS)
@pytest.mark.parametrize("argv", [["--help"], []], ids=["help", "no-arguments"])
def test_core_only_other_arguments_still_exit_2_with_the_install_hint(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    argv: list[str],
    prog: str,
) -> None:
    """Only ``--version`` is answered without the extra; ``--help`` needs
    the server's parser, and no arguments means starting the server, so both
    keep the install hint and exit code 2."""
    _simulate_core_only_install(monkeypatch)

    with pytest.raises(SystemExit) as excinfo:
        mcp_entrypoint.run(argv, prog=prog)

    assert excinfo.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == mcp_entrypoint.MISSING_EXTRA_MESSAGE + "\n"


@pytest.mark.parametrize("prog", PROGS)
@pytest.mark.parametrize(
    "argv",
    [["--version"], ["--transport", "stdio", "--version"]],
    ids=["version-alone", "version-with-other-arguments"],
)
def test_installed_version_prints_only_the_version_without_entering_the_server(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    argv: list[str],
    prog: str,
) -> None:
    """With the extra installed, ``--version`` prints exactly what the
    server's own ``--version`` prints, adds nothing to stderr, exits 0, and
    is answered before ``server.main`` would be called."""
    calls = _record_server_main(monkeypatch)

    with pytest.raises(SystemExit) as excinfo:
        mcp_entrypoint.run(argv, prog=prog)

    assert excinfo.value.code == 0
    captured = capsys.readouterr()
    assert captured.out == _expected_version_line()
    assert captured.err == ""
    assert calls == []


@pytest.mark.parametrize("prog", PROGS)
@pytest.mark.parametrize(
    "argv",
    [[], ["--transport", "streamable-http"], ["--help"]],
    ids=["no-arguments", "other-arguments", "help"],
)
def test_answer_version_request_returns_silently_without_version(
    capsys: pytest.CaptureFixture[str], argv: list[str], prog: str
) -> None:
    """Without ``--version`` the check returns and prints nothing, leaving
    every other argument (``--help`` included) to the server's parser."""
    assert mcp_entrypoint.answer_version_request(argv, prog) is None

    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ""
