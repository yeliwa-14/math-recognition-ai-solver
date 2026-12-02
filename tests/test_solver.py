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



class TestAuditRegressions(unittest.TestCase):
    """One regression test per finding of the code audit (F-01..F-08)."""

    # F-01: parse_expr uses eval(), so input is allow-listed first.
    def test_f01_rejects_code_injection(self):
        from solver import parse
        for bad in ["__import__('os').system('id')", "().__class__",
                    "eval(1)", "open(1)", "x[0]", "x; y", "a_b"]:
            with self.assertRaises(ValueError, msg=bad):
                parse(bad)

    def test_f01_still_accepts_normal_math(self):
        from solver import parse
        for ok in ["3xy+2", "x(x+1)", "sin(x^2)", "|x-1|", "e^x",
                   "sqrt(x)/2", "(x^2+1)^3", "2*x + 3", "x!"]:
            parse(ok)  # must not raise

    # F-02: real-domain check for logarithms
    def test_f02_log_of_negative_has_no_real_solution(self):
        steps, sol = solve_any("log(x) = log(-1)")
        self.assertEqual(sol, set())
        self.assertNotIn(-1, sol)

    def test_f02_valid_log_equation_still_works(self):
        _, sol = solve_any("log(x) + log(x-1) = log(2)")
        self.assertEqual(sol, {2})

    # F-03: 2x2 systems where equation 1 lacks the second variable
    def test_f03_system_first_equation_missing_variable(self):
        _, sol = solve_any("x = 1; x = 2*y")
        self.assertEqual(sol, {x: 1, y: sp.Rational(1, 2)})
        _, sol = solve_any("x = 1; 2*x + y = 3")
        self.assertEqual(sol, {x: 1, y: 1})

    def test_f03_system_order_independent(self):
        _, a = solve_any("x + y = 3; x - y = 1")
        _, b = solve_any("x - y = 1; x + y = 3")
        self.assertEqual(a, b)

    # F-04: only declared dependent symbols are implicit functions
    def test_f04_free_symbol_is_constant(self):
        _, r = differentiate_steps("x + a")
        self.assertEqual(r, 1)
        _, r = differentiate_steps("a*x^2")
        self.assertEqual(sp.simplify(r - 2 * sp.Symbol("a") * x), 0)

    def test_f04_y_is_still_implicit(self):
        _, r = differentiate_steps("3*y^2")
        self.assertEqual(sp.simplify(r - 6 * sp.Symbol("y")
                                     * sp.Symbol("dy/dx")), 0)

    # F-06: radical coefficient is divided out before squaring
    def test_f06_radical_steps_match_the_algebra(self):
        steps, sol = solve_any("2*sqrt(x+1) = 4")
        text = "\n".join(steps)
        self.assertEqual(sol, {3})
        self.assertIn("Divide both sides by 2: sqrt(x + 1) = 2", text)
        self.assertIn("Square both sides: x + 1 = 4", text)
        self.assertNotIn("12 - 4*x", text)

    # F-07: several absolute values
    def test_f07_two_absolute_values(self):
        _, sol = solve_any("abs(x) + abs(x-1) = 3")
        self.assertEqual(sol, {2, -1})

    def test_f07_unsupported_nesting_is_a_clear_error(self):
        with self.assertRaises(ValueError):
            solve_any("abs(abs(x)-1) + abs(x) = 3")

    # F-08: one shared verification stage for every path
    def test_f08_every_family_shows_a_verification_step(self):
        for eq in ["2*x + 3 = 11", "x^2 - 4 = 0", "x/(x-1) = 2",
                   "sqrt(x+1) = 2", "2^x = 8", "log(x) = 2",
                   "sin(x) = 1/2", "abs(x) = 2", "x^3 - x = 0"]:
            steps, sol = solve_any(eq)
            self.assertTrue(any(s.startswith("Verification") for s in steps),
                            eq)

    def test_f08_system_is_verified(self):
        steps, _ = solve_any("x + y = 3; x - y = 1")
        self.assertTrue(any(s.startswith("Verification") for s in steps))

    def test_f08_wrong_answer_is_dropped_not_shown(self):
        from solver import _final_verify
        steps, sol = _final_verify(
            "x + 1 = 3", ["Start: x + 1 = 3", "Solution: x = 5"], {5})
        self.assertEqual(sol, set())
        self.assertIn("rejected", "\n".join(steps))



class TestReviewTwoRegressions(unittest.TestCase):
    """Second review (N-01, N-02, N-04): fixes must not regress."""

    # N-01: absolute-value equations whose solution is an interval
    def test_n01_interval_solution(self):
        steps, sol = solve_any("abs(x) + abs(x-1) = 1")
        self.assertEqual(sol, sp.Interval(0, 1))
        self.assertIn("Solution: 0 ≤ x and x ≤ 1", steps[-1])

    def test_n01_interval_other_position(self):
        _, sol = solve_any("abs(x-1) + abs(x+1) = 2")
        self.assertEqual(sol, sp.Interval(-1, 1))

    def test_n01_points_interval_free_and_empty(self):
        _, pts = solve_any("abs(x) + abs(x-1) = 3")
        self.assertEqual(pts, {2, -1})
        _, none = solve_any("abs(x) + abs(x-1) = 0")
        self.assertEqual(none, set())

    def test_n01_interval_is_verified_by_sampling(self):
        steps, _ = solve_any("abs(x) + abs(x-1) = 1")
        self.assertTrue(any(s.startswith("Verification: sample points")
                            for s in steps))

    # N-02: symbolic parameters must not be rejected by verification
    def test_n02_symbolic_parameters_are_kept(self):
        a = sp.Symbol("a")
        _, sol = solve_any("x + a = 5")
        self.assertEqual(sol, {5 - a})
        _, sol = solve_any("a*x = 5")
        self.assertEqual(sol, {5 / a})

    def test_n02_wrong_symbolic_answer_is_still_rejected(self):
        from solver import _final_verify
        a = sp.Symbol("a")
        steps, sol = _final_verify(
            "x + a = 5", ["Start", "Solution: x = 4 - a"], {4 - a})
        self.assertEqual(sol, set())

    def test_n02_parametric_quadratic_is_a_clear_error(self):
        with self.assertRaises(ValueError):
            solve_any("x^2 = a")

    # N-04: EVERY called name must be allow-listed (or a plain letter)
    def test_n04_sympy_single_letter_functions_rejected(self):
        from solver import parse
        for bad in ["N(1)", "S(1)", "Q(1)", "O(1)", "I(2)", "E(1)"]:
            with self.assertRaises(ValueError, msg=bad):
                parse(bad)

    def test_n04_plain_implicit_multiplication_still_works(self):
        from solver import parse
        for ok in ["x(x+1)", "2x(x+1)", "a(b+c)", "sin(x)", "3(x+1)"]:
            parse(ok)



class TestDisplayHelpers(unittest.TestCase):
    """The UI must never show '6dy/dxy**2' (Markdown ate the asterisks and
    the dy/dx placeholder was glued to the next factor)."""

    def test_implicit_result_reads_unambiguously(self):
        from solver import pretty_text
        _, r = differentiate_steps("2*y^3")
        self.assertEqual(pretty_text(str(r)), "6·(dy/dx)·y^2")

    def test_no_raw_markdown_operators_in_steps(self):
        from solver import pretty_text
        steps, _ = differentiate_steps("2*y^3")
        for s in steps:
            shown = pretty_text(s)
            self.assertNotIn("*", shown)
            self.assertNotIn("dy/dx·", shown.replace("(dy/dx)·", ""))

    def test_latex_uses_a_real_fraction(self):
        from solver import result_latex
        _, r = differentiate_steps("2*y^3")
        tex = result_latex(r)
        self.assertIn(r"\frac{dy}{dx}", tex)
        self.assertEqual(tex, r"6 \frac{dy}{dx} y^{2}")

    def test_plain_results_are_unchanged_apart_from_operators(self):
        from solver import pretty_text, result_latex
        self.assertEqual(pretty_text("2*x**3 + 1"), "2·x^3 + 1")
        self.assertEqual(result_latex(sp.sin(x) ** 2), r"\sin^{2}{\left(x \right)}")


if __name__ == "__main__":
    unittest.main()
