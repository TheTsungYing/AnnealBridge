"""AnnealBridge: combinatorial optimization middleware.

The names a program that solves a problem needs, importable from the top
level::

    from annealbridge import OptimizationProblem, OptimizationService

    problem = OptimizationProblem.model_validate({...})
    result = OptimizationService().solve(problem)

Everything here is loaded on first use (PEP 562). Importing the package
itself runs no other module of it, so the command line and the MCP server
start no slower for these names existing, and a core-only install imports
exactly what it did before. The subpackages (``annealbridge.models``,
``annealbridge.validation``, ``annealbridge.orchestration``) remain the
complete public surface; this is the short list for the common case.
"""

# Public name -> the module that defines it.
_EXPORTS: dict[str, str] = {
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

__all__ = [*sorted(_EXPORTS), "__version__"]


def __getattr__(name: str) -> object:
    """Load an exported name on first access and keep it on the module.

    Any other name raises ``AttributeError``, which is also what lets
    ``from annealbridge import <submodule>`` go on to import the submodule.
    """
    if name == "__version__":
        # The installed distribution's version, or "unknown" outside one;
        # read on demand because ``importlib.metadata`` is slow to import.
        from annealbridge.version import package_version

        value: object = package_version()
    elif name in _EXPORTS:
        # Imported here, not at the top: even ``importlib`` costs a few
        # milliseconds the bare package import should not pay.
        from importlib import import_module

        value = getattr(import_module(_EXPORTS[name]), name)
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})
