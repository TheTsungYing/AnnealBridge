"""NON_INTEGER_INEQUALITY: one error per constraint, with the rewrite.

Slack encoding needs integer coefficients and rhs on every ``<=`` / ``>=``
constraint. The validator used to report each non-integer value on its own
path; it now reports the constraint once, at ``constraints[i]``, and the
message names the common multiplier that turns every value into an integer
together with the scaled numbers. The validator never applies the rewrite
itself: the constraint is refused either way, and the input is unchanged.

These tests pin :func:`suggest_integer_scaling` (the arithmetic, including
the cases where no rewrite is suggested) and every message shape the
validator produces from it.
"""

import math
import random
from fractions import Fraction

import pytest

from annealbridge.models import OptimizationProblem
from annealbridge.models.error_catalog import RECOMMENDED_ACTIONS
from annealbridge.validation import validate_problem
from annealbridge.validation.estimates import (
    MAX_SUGGESTED_MULTIPLIER,
    IntegerScaling,
    suggest_integer_scaling,
)
from tests.builders import hard, lin, soft

CODE = "NON_INTEGER_INEQUALITY"
PREFIX = (
    "Inequality constraint c requires integer coefficients and rhs for slack "
    "encoding, got "
)


def make_problem(
    constraints: list[dict], variables: list[dict] | None = None
) -> OptimizationProblem:
    """A problem over the variables the constraints use (binary by default).

    Version 1.1, so that explicit ``variables`` may declare integer ones.
    """
    if variables is None:
        names = dict.fromkeys(
            term["variable"] for constraint in constraints for term in constraint["terms"]
        )
        variables = [{"name": name} for name in names]
    return OptimizationProblem.model_validate(
        {
            "version": "1.1",
            "name": "integer scaling",
            "variables": variables,
            "objective": {"direction": "maximize", "linear_terms": []},
            "constraints": constraints,
        }
    )


def errors_of(problem: OptimizationProblem) -> list[tuple[str, str | None, str]]:
    return [(error.code, error.path, error.message) for error in validate_problem(problem)]


class TestSuggestIntegerScaling:
    """The smallest multiplier that makes every coefficient and the rhs integer."""

    @pytest.mark.parametrize(
        ("coefficients", "rhs", "multiplier", "scaled", "scaled_rhs"),
        [
            ([0.6, 0.5], 1.0, 10, (6, 5), 10),
            # 0.1 and 0.2 are read as the decimals they print as, not as
            # their binary expansions.
            ([0.1, 0.2], 0.3, 10, (1, 2), 3),
            ([1.5, 2.5], 4.0, 2, (3, 5), 8),
            ([2500.0, 0.25], 1.0, 4, (10000, 1), 4),
            ([-0.75, 1.0], 2.0, 4, (-3, 4), 8),
            ([12.345, -0.001], 7.0, 1000, (12345, -1), 7000),
            ([1e-05], 3.0, 100000, (1,), 300000),
            # Exactly the ceiling is still suggested.
            ([0.000001], 1.0, 1000000, (1,), 1000000),
            # Integers already: multiplier one, values unchanged.
            ([1.0, 2.0], 3.0, 1, (1, 2), 3),
            ([], 0.5, 2, (), 1),
            ([-0.0, 0.5], 1.0, 2, (0, 1), 2),
        ],
    )
    def test_multiplier_and_scaled_values(
        self, coefficients, rhs, multiplier, scaled, scaled_rhs
    ):
        assert suggest_integer_scaling(coefficients, rhs) == IntegerScaling(
            multiplier=multiplier, coefficients=scaled, rhs=scaled_rhs
        )

    @pytest.mark.parametrize(
        ("coefficients", "rhs"),
        [
            # A rounded ratio and arithmetic noise: the intended value is
            # unknown, so nothing is guessed.
            ([1 / 3], 1.0),
            ([0.1 + 0.2], 1.0),
            # Denominators past MAX_SUGGESTED_MULTIPLIER.
            ([1e-07], 1.0),
            ([0.0000005], 1.0),
            # Non-finite values.
            ([float("nan")], 1.0),
            ([1.0], float("inf")),
            # A scaled value beyond 2^53 is not exact in float64.
            ([0.5, 9e15], 1.0),
        ],
    )
    def test_no_suggestion(self, coefficients, rhs):
        assert suggest_integer_scaling(coefficients, rhs) is None

    def test_ceiling_constant(self):
        assert MAX_SUGGESTED_MULTIPLIER == 1_000_000

    def test_random_decimals_scale_exactly_with_the_smallest_multiplier(self):
        """2000 groups of decimals with one to six places.

        The expected multiplier is computed independently, as the lcm of the
        denominators of the decimals the floats print as; any smaller
        multiplier would leave one of them fractional.
        """
        rng = random.Random(20261216)
        for _ in range(2000):
            values = []
            for _ in range(rng.randint(1, 5)):
                places = rng.randint(1, 6)
                values.append(rng.randint(-(10**9), 10**9) / 10**places)
            coefficients, rhs = values[:-1], values[-1]

            scaling = suggest_integer_scaling(coefficients, rhs)

            assert scaling is not None, values
            expected = 1
            for value in values:
                expected = math.lcm(expected, Fraction(repr(value)).denominator)
            assert scaling.multiplier == expected, values
            scaled = [*scaling.coefficients, scaling.rhs]
            assert len(scaled) == len(values)
            for original, integer in zip(values, scaled, strict=True):
                assert isinstance(integer, int)
                assert integer / scaling.multiplier == original, values


class TestRewriteMessage:
    """The message: values found, then the rewrite or why there is none."""

    def test_hard_constraint(self):
        problem = make_problem([hard("c", "<=", 1.0, [lin("x", 0.6), lin("y", 0.5)])])
        assert errors_of(problem) == [
            (
                CODE,
                "constraints[0]",
                PREFIX + "0.6 for x, 0.5 for y; multiplying every coefficient and the "
                "rhs by 10 keeps the meaning and gives coefficients 6, 5 (in terms "
                "order) and rhs 10",
            )
        ]

    def test_soft_constraint_also_scales_the_weight(self):
        """The violation grows with the multiplier, its square in the cost."""
        problem = make_problem([soft("c", "<=", 1.0, [lin("x", 0.6), lin("y", 0.5)], 3.0)])
        assert errors_of(problem) == [
            (
                CODE,
                "constraints[0]",
                PREFIX + "0.6 for x, 0.5 for y; multiplying every coefficient and the "
                "rhs by 10 keeps the meaning and gives coefficients 6, 5 (in terms "
                "order) and rhs 10; it is a soft constraint, so also divide its "
                "weight by 100 to keep the same violation cost",
            )
        ]

    def test_hard_integer_coefficients_offer_the_rounded_rhs(self):
        problem = make_problem([hard("c", "<=", 1.5, [lin("x", 1), lin("y", 1)])])
        assert errors_of(problem) == [
            (
                CODE,
                "constraints[0]",
                PREFIX + "rhs 1.5; multiplying every coefficient and the rhs by 2 "
                "keeps the meaning and gives coefficients 2, 2 (in terms order) and "
                "rhs 3; the left-hand side only takes integer values, so keeping the "
                "coefficients and writing rhs 1 is the same constraint",
            )
        ]

    def test_greater_equal_rounds_the_rhs_up(self):
        """``-x + 2y >= -0.5`` is ``-x + 2y >= 0``: ceil, not floor."""
        problem = make_problem([hard("c", ">=", -0.5, [lin("x", -1), lin("y", 2)])])
        assert errors_of(problem) == [
            (
                CODE,
                "constraints[0]",
                PREFIX + "rhs -0.5; multiplying every coefficient and the rhs by 2 "
                "keeps the meaning and gives coefficients -2, 4 (in terms order) and "
                "rhs -1; the left-hand side only takes integer values, so keeping the "
                "coefficients and writing rhs 0 is the same constraint",
            )
        ]

    def test_soft_integer_coefficients_get_no_rounded_rhs(self):
        """On a soft constraint the rhs also sets the violation size."""
        problem = make_problem([soft("c", "<=", 1.5, [lin("x", 1), lin("y", 1)], 2.0)])
        assert errors_of(problem) == [
            (
                CODE,
                "constraints[0]",
                PREFIX + "rhs 1.5; multiplying every coefficient and the rhs by 2 "
                "keeps the meaning and gives coefficients 2, 2 (in terms order) and "
                "rhs 3; it is a soft constraint, so also divide its weight by 4 to "
                "keep the same violation cost",
            )
        ]

    def test_integer_variable(self):
        """Scaling is equivalent whatever the variable types."""
        problem = make_problem(
            [hard("c", "<=", 7.5, [lin("n", 0.25), lin("y", 3)])],
            variables=[
                {"name": "n", "type": "integer", "lower_bound": 0, "upper_bound": 9},
                {"name": "y"},
            ],
        )
        assert errors_of(problem) == [
            (
                CODE,
                "constraints[0]",
                PREFIX + "0.25 for n, rhs 7.5; multiplying every coefficient and the "
                "rhs by 4 keeps the meaning and gives coefficients 1, 12 (in terms "
                "order) and rhs 30",
            )
        ]

    @pytest.mark.parametrize(
        ("coefficient", "printed"),
        [(1 / 3, "0.3333333333333333"), (0.1 + 0.2, "0.30000000000000004")],
    )
    def test_no_multiplier_found(self, coefficient, printed):
        problem = make_problem([hard("c", "<=", 1.0, [lin("x", coefficient)])])
        assert errors_of(problem) == [
            (
                CODE,
                "constraints[0]",
                PREFIX + f"{printed} for x; no multiplier up to 1000000 turns every "
                "value into an exactly representable integer, so no rewrite is "
                "suggested",
            )
        ]

    def test_scaled_constraint_past_the_magnitude_limit(self):
        """Doubling ``3000000.5 n`` with ``n <= 2^31 - 1`` leaves the exact range.

        As written the constraint is within the 2^53 magnitude limit
        (about 6.4e15); scaled by 2 it would be about 1.3e16. An integer
        bound of 2^53 cannot show this branch: it is INTEGER_RANGE_TOO_LARGE
        first, and illegal bounds skip the magnitude comparison.
        """
        problem = make_problem(
            [hard("c", "<=", 1, [lin("n", 3000000.5), lin("y", 1)])],
            variables=[
                {"name": "n", "type": "integer", "lower_bound": 0, "upper_bound": 2**31 - 1},
                {"name": "y"},
            ],
        )
        assert errors_of(problem) == [
            (
                CODE,
                "constraints[0]",
                PREFIX + "3000000.5 for n; the multiplier that makes every value an "
                "integer would push the constraint past the 2^53 magnitude limit, "
                "so no rewrite is suggested",
            )
        ]

    def test_more_than_five_values_are_counted(self):
        terms = [lin(f"x{i}", 0.5) for i in range(6)]
        problem = make_problem([hard("c", "<=", 3, terms)])
        assert errors_of(problem) == [
            (
                CODE,
                "constraints[0]",
                PREFIX + "0.5 for x0, 0.5 for x1, 0.5 for x2, 0.5 for x3, 0.5 for x4 "
                "and 1 more; multiplying every coefficient and the rhs by 2 keeps the "
                "meaning and gives coefficients 1, 1, 1, 1, 1, 1 (in terms order) and "
                "rhs 6",
            )
        ]

    def test_more_than_twenty_terms_give_the_multiplier_alone(self):
        terms = [lin("x0", 0.5)] + [lin(f"x{i}", 1) for i in range(1, 21)]
        problem = make_problem([hard("c", "<=", 3, terms)])
        assert errors_of(problem) == [
            (
                CODE,
                "constraints[0]",
                PREFIX + "0.5 for x0; multiplying every coefficient and the rhs by 2 "
                "keeps the meaning and gives rhs 6",
            )
        ]

    def test_non_finite_value_suppresses_the_suggestion(self):
        """The NaN has its own error; nothing is computed around it."""
        problem = make_problem(
            [hard("c", "<=", 1, [lin("x", float("nan")), lin("y", 0.5)])]
        )
        assert errors_of(problem) == [
            (
                "NON_FINITE_COEFFICIENT",
                "constraints[0].terms[0]",
                "Value is not finite: coefficient nan",
            ),
            (CODE, "constraints[0]", PREFIX + "0.5 for y"),
        ]

    def test_recommended_action_unchanged(self):
        problem = make_problem([hard("c", "<=", 1.0, [lin("x", 0.6), lin("y", 0.5)])])
        (error,) = validate_problem(problem)
        assert error.recommended_action == RECOMMENDED_ACTIONS[CODE]


class TestOneErrorPerConstraint:
    """Where the errors are and how many: one per inequality, at the constraint."""

    def test_several_values_one_error(self):
        problem = make_problem(
            [hard("c", ">=", 0.5, [lin("x", 0.25), lin("y", 1.5), lin("z", 2)])]
        )
        errors = validate_problem(problem)
        assert [(error.code, error.path) for error in errors] == [(CODE, "constraints[0]")]

    def test_two_constraints_two_errors(self):
        problem = make_problem(
            [
                hard("a", "<=", 1, [lin("x", 0.5), lin("y", 1)]),
                hard("b", ">=", 0.5, [lin("x", 1), lin("y", 1)]),
            ]
        )
        errors = validate_problem(problem)
        assert [(error.code, error.path) for error in errors] == [
            (CODE, "constraints[0]"),
            (CODE, "constraints[1]"),
        ]
        assert errors[0].message.startswith("Inequality constraint a ")
        assert errors[1].message.startswith("Inequality constraint b ")

    def test_equality_is_not_reported(self):
        problem = make_problem([soft("c", "==", 1.0, [lin("x", 0.6), lin("y", 0.5)], 1.0)])
        assert CODE not in [error.code for error in validate_problem(problem)]

    def test_input_is_not_rewritten(self):
        problem = make_problem([soft("c", "<=", 1.0, [lin("x", 0.6), lin("y", 0.5)], 3.0)])
        before = problem.model_dump()
        assert validate_problem(problem) != []
        assert problem.model_dump() == before
