"""Unit tests for the solver core — every result verified against SymPy.

Run:  python -m unittest discover -s tests -v
"""
import itertools
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import sympy as sp

from solver import (
    differentiate_steps,
    solve_equation_astar,
    solve_any,
    _heuristic,
    _moves,
    _is_goal,
    parse,
)

x, y = sp.symbols("x y")
dydx = sp.Symbol("dy/dx")


class TestDifferentiation(unittest.TestCase):
    def check(self, expr, expected, var="x"):
        _, result = differentiate_steps(expr, var=var)
        self.assertEqual(sp.simplify(result - expected), 0,
                         f"d/dx({expr}) = {result}, expected {expected}")

    def test_implicit_video_example(self):
        _, result = differentiate_steps("3*y^2", var="x")
        self.assertEqual(sp.simplify(result - 6 * y * dydx), 0)

    def test_power_and_sum(self):
        self.check("x^3 + 2*x", 3 * x**2 + 2)

    def test_chain_sin(self):
        self.check("sin(x^2)", 2 * x * sp.cos(x**2))

    def test_chain_power(self):
        self.check("(x^2+1)^3", 6 * x * (x**2 + 1) ** 2)

    def test_product(self):
        self.check("x*sin(x)", sp.sin(x) + x * sp.cos(x))

    def test_quotient_rule_is_named(self):
        steps, result = differentiate_steps("x^2/(x+1)")
        expected = sp.diff(x**2 / (x + 1), x)
        self.assertEqual(sp.simplify(result - expected), 0)
        self.assertTrue(any("Quotient rule" in s for s in steps),
                        f"no quotient step in {steps}")

    def test_exp_and_log(self):
        self.check("exp(3*x)", 3 * sp.exp(3 * x))
        self.check("log(x)", 1 / x)

    def test_euler_and_constant_base_exponentials(self):
        self.check("e^x", sp.exp(x))
        self.check("e^(2*x)", 2 * sp.exp(2 * x))
        self.check("2^x", 2 ** x * sp.log(2))

    def test_trig_and_misc_functions(self):
        self.check("tan(x)", sp.tan(x) ** 2 + 1)
        self.check("sec(x)", sp.sec(x) * sp.tan(x))
        self.check("sqrt(x)", 1 / (2 * sp.sqrt(x)))
        self.check("1/x", -1 / x ** 2)

    def test_parse_e_is_euler(self):
        self.assertEqual(parse("e"), sp.E)


class TestAStarEquations(unittest.TestCase):
    def check(self, eq, expected):
        _, sol = solve_equation_astar(eq)
        self.assertEqual(sol, {sp.Integer(expected)}, eq)

    def test_basic(self):
        self.check("2*x + 3 = 11", 4)

    def test_both_sides(self):
        self.check("5*x - 7 = 3*x + 9", 8)

    def test_brackets(self):
        self.check("3*(x - 2) = 9", 5)
        self.check("3*(x + 2) = 2*x + 10", 4)

    def test_fraction_coefficient(self):
        self.check("x/2 + 1 = 5", 8)

    def test_quadratic_difference_of_squares(self):
        _, sol = solve_equation_astar("x^2 - 4 = 0")
        self.assertEqual(sol, {sp.Integer(-2), sp.Integer(2)})

    def test_quadratic_factorable(self):
        _, sol = solve_equation_astar("x^2 - 5*x + 6 = 0")
        self.assertEqual(sol, {sp.Integer(2), sp.Integer(3)})

    def test_too_hard_is_a_clear_error(self):
        with self.assertRaises(ValueError):
            solve_equation_astar("x^3 - x = 0")


def _bfs_optimal(start, limit=12):
    """Uniform-cost search: the true optimal number of moves."""
    if _is_goal(start):
        return 0
    frontier = {start}
    seen = {start}
    for depth in range(1, limit + 1):
        nxt = set()
        for state in frontier:
            for _, ns in _moves(state):
                if ns in seen:
                    continue
                if _is_goal(ns):
                    return depth
                seen.add(ns)
                nxt.add(ns)
        frontier = nxt
    return None


class TestHeuristicAdmissibility(unittest.TestCase):
    """h must never overestimate the true remaining moves (A* optimality),
    and A*'s returned path must match the BFS optimum."""

    EQUATIONS = [
        "2*x + 3 = 11", "5*x - 7 = 3*x + 9", "3*(x - 2) = 9",
        "x/2 + 1 = 5", "4*x = 20", "x + 9 = 3", "7 - 2*x = 1",
        "10*x + 5 = 3*x - 9", "6*x - 4 = 2", "x - 3 = -8",
    ]

    def test_admissible_and_optimal(self):
        for eq in self.EQUATIONS:
            lhs, rhs = eq.split("=")
            start = (sp.expand(parse(lhs)), sp.expand(parse(rhs)))
            optimal = _bfs_optimal(start)
            self.assertIsNotNone(optimal, eq)
            self.assertLessEqual(_heuristic(start), optimal,
                                 f"h overestimates for {eq}")
            steps, _ = solve_equation_astar(eq)
            moves = len(steps) - 2  # minus Start and Solution lines
            self.assertEqual(moves, optimal, f"A* not optimal for {eq}")


class TestHeuristicRandomized(unittest.TestCase):
    """Same admissibility + optimality check on 150 seeded random
    linear equations a*x + b = c*x + d (a != c)."""

    def test_random_linear_equations(self):
        import random
        rng = random.Random(42)
        checked = 0
        while checked < 150:
            a, c = rng.randint(-9, 9), rng.randint(-9, 9)
            if a == 0 or a == c:
                continue
            b, d = rng.randint(-9, 9), rng.randint(-9, 9)
            start = (sp.expand(a * x + b), sp.expand(c * x + d))
            optimal = _bfs_optimal(start)
            self.assertIsNotNone(optimal)
            self.assertLessEqual(_heuristic(start), optimal,
                                 f"h overestimates for {start}")
            steps, _ = solve_equation_astar(f"{a}*x + {b} = {c}*x + {d}")
            self.assertEqual(len(steps) - 2, optimal,
                             f"A* not optimal for {start}")
            checked += 1


class TestUniversalSolver(unittest.TestCase):
    def check(self, eq, expected):
        _, sol = solve_any(eq)
        got = sorted(float(sp.N(s)) for s in sol)
        want = sorted(float(sp.N(e)) for e in expected)
        self.assertEqual(len(got), len(want), f"{eq}: got {sol}")
        for g, w in zip(got, want):
            self.assertAlmostEqual(g, w, places=6, msg=eq)

    def test_linear_still_uses_astar(self):
        _, sol = solve_any("2*x + 3 = 11")
        self.assertEqual(sol, {sp.Integer(4)})

    def test_cubic_factorable(self):
        self.check("x^3 - 6*x^2 + 11*x - 6 = 0", [1, 2, 3])

    def test_quadratic_formula(self):
        self.check("x^2 - 5*x + 3 = 0",
                   [(5 - sp.sqrt(13)) / 2, (5 + sp.sqrt(13)) / 2])

    def test_rational(self):
        self.check("(x + 1)/(x - 1) = 2", [3])

    def test_rational_extraneous_only(self):
        _, sol = solve_any("x/(x - 2) = 2/(x - 2)")
        self.assertEqual(sol, set())

    def test_radical_extraneous_filtered(self):
        self.check("sqrt(x + 3) = x - 3", [6])

    def test_exponential(self):
        self.check("2**x = 8", [3])
        self.check("exp(x) = 5", [sp.log(5)])

    def test_logarithmic(self):
        self.check("log(x) = 2", [sp.exp(2)])

    def test_trig_in_first_two_quadrants(self):
        self.check("sin(x) = 1/2", [sp.pi / 6, 5 * sp.pi / 6])

    def test_absolute_value(self):
        self.check("abs(x - 2) = 3", [-1, 5])

    def test_exponential_shows_real_ln_step(self):
        steps, sol = solve_any("2**x = 8")
        self.assertEqual(sol, {sp.Integer(3)})
        self.assertTrue(any("ln(2)" in s and "ln(8)" in s for s in steps),
                        steps)

    def test_log_combines_and_equates_arguments(self):
        steps, sol = solve_any("log(x) + log(x - 2) = log(8)")
        self.assertEqual(sol, {sp.Integer(4)})
        self.assertTrue(any("arguments must be equal" in s for s in steps),
                        steps)

    def test_trig_shows_reference_angle(self):
        steps, _ = solve_any("sin(x) = 1/2")
        self.assertTrue(any("Reference angle" in s for s in steps), steps)

    def test_nonlinear_system_is_a_clear_error(self):
        with self.assertRaises(ValueError) as cm:
            solve_any("x^2 + y^2 = 1; x = y")
        self.assertIn("LINEAR", str(cm.exception))

    def test_system_2x2(self):
        _, sol = solve_any("x + y = 5; x - y = 1")
        self.assertEqual(sol, {x: sp.Integer(3), y: sp.Integer(2)})

    def test_decimal_coefficients_exact(self):
        _, sol = solve_any("0.5*x + 1.5 = 4")
        self.assertEqual(sol, {sp.Integer(5)})
        _, sol = solve_any("0.5*x + y = 3; x - y = 1")
        self.assertEqual(sol, {x: sp.Rational(8, 3), y: sp.Rational(5, 3)})

    def test_identity_and_contradiction(self):
        steps, sol = solve_any("2*(x + 1) = 2*x + 2")
        self.assertEqual(sol, set())
        self.assertTrue(any("identity" in s for s in steps), steps)
        _, sol = solve_any("2*x + 1 = 2*x + 3")
        self.assertEqual(sol, set())

    def test_pipe_absolute_value(self):
        _, sol = solve_any("|x - 2| = 3")
        self.assertEqual(sol, {sp.Integer(-1), sp.Integer(5)})
        _, sol = solve_any("abs(x) = -1")
        self.assertEqual(sol, set())

    def test_trig_out_of_range(self):
        _, sol = solve_any("sin(x) = 2")
        self.assertEqual(sol, set())

    def test_inconsistent_and_dependent_systems(self):
        steps, sol = solve_any("x + y = 1; x + y = 2")
        self.assertEqual(sol, {})
        self.assertTrue(any("no solution" in s for s in steps), steps)
        steps, sol = solve_any("x + y = 1; 2*x + 2*y = 2")
        self.assertEqual(sol, {})
        self.assertTrue(any("infinitely many" in s for s in steps), steps)

    def test_unknown_can_be_y(self):
        _, sol = solve_any("y + 2 = 5")
        self.assertEqual(sol, {sp.Integer(3)})

    def test_abs_and_double_angle_derivatives(self):
        _, r = differentiate_steps("abs(x)")
        self.assertEqual(sp.simplify(r - sp.sign(x)), 0)
        _, r = differentiate_steps("sin(2*x)")
        self.assertEqual(sp.simplify(r - 2 * sp.cos(2 * x)), 0)


if __name__ == "__main__":
    unittest.main()
