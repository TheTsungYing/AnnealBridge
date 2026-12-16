"""The comparison operator of a constraint, and what to write instead of a
symbol the IR does not have.

A constraint compares its left-hand side against ``rhs`` with ``==``, ``<=``
or ``>=``. A caller that writes ``<``, ``>``, ``!=`` or ``=`` -- the
symbols a person or a language model reaches for first -- would otherwise
only be told which three are allowed. Each of those four is refused with the
same opening sentence pydantic gives for any other value, followed by the
rewrite, or for ``!=`` by the plain statement that there is none.

The rewrites for ``<`` and ``>`` hold because the left-hand side is always
an integer: every variable takes integer values and an inequality requires
integer coefficients and rhs (NON_INTEGER_INEQUALITY), so ``lhs < n`` and
``lhs <= n - 1`` accept exactly the same assignments.

Only those four strings are recognised, and the message is fixed text chosen
by the symbol: a submitted value is never echoed. Any other value falls
through to the ``Literal`` check untouched. An annotated type, so the
published JSON Schema is unchanged (``BeforeValidator`` has no schema
effect), as for the numeric types in ``quantities.py``.
"""

from typing import Annotated, Literal

from pydantic import BeforeValidator
from pydantic_core import PydanticCustomError

__all__ = ["ComparisonOperator"]

# pydantic's own wording for a value outside the Literal, kept as the opening
# of every message so the allowed symbols are always named first.
_ALLOWED = "Input should be '==', '<=' or '>='"

_UNSUPPORTED: dict[str, str] = {
    "<": (
        f"{_ALLOWED}; there is no strict '<': every variable takes integer "
        "values and an inequality needs integer coefficients and rhs, so "
        "lhs < n is the same as lhs <= n - 1 (for example, < 10 becomes <= 9)"
    ),
    ">": (
        f"{_ALLOWED}; there is no strict '>': every variable takes integer "
        "values and an inequality needs integer coefficients and rhs, so "
        "lhs > n is the same as lhs >= n + 1 (for example, > 3 becomes >= 4)"
    ),
    "!=": (
        f"{_ALLOWED}; there is no '!=' and no single constraint replaces it: "
        "lhs != n means lhs <= n - 1 or lhs >= n + 1, an either-or that one "
        "linear constraint cannot express; model it with an extra binary "
        "variable that selects the side, or restate the requirement"
    ),
    "=": f"{_ALLOWED}; write equality as '=='",
}


def _explain_unsupported(value: object) -> object:
    if isinstance(value, str) and value in _UNSUPPORTED:
        # A custom error rather than ValueError: the message then reads the
        # same from ``model_validate`` as through the interfaces, without
        # pydantic's "Value error, " in front of it.
        raise PydanticCustomError("unsupported_operator", _UNSUPPORTED[value])
    return value


ComparisonOperator = Annotated[
    Literal["==", "<=", ">="], BeforeValidator(_explain_unsupported)
]
