"""Tests for the scientific keypad (keypad.py): pure insertion logic
plus a check that expressions built from keypad keys actually parse
with the solver's parser."""

import unittest

from keypad import KEY_ROWS, BACK, CLEAR, apply_key
from solver import parse


class TestApplyKey(unittest.TestCase):
    def test_insert_appends(self):
        self.assertEqual(apply_key("2*x", "+"), "2*x+")
        self.assertEqual(apply_key("", "sin("), "sin(")

    def test_backspace(self):
        self.assertEqual(apply_key("2*x+", BACK), "2*x")
        self.assertEqual(apply_key("", BACK), "")

    def test_clear(self):
        self.assertEqual(apply_key("2*x+3=11", CLEAR), "")

    def test_build_and_parse_linear_equation(self):
        expr = ""
        for token in ("2", "*", "x", "+", "3", "=", "1", "1"):
            expr = apply_key(expr, token)
        self.assertEqual(expr, "2*x+3=11")
        lhs, rhs = expr.split("=")
        parse(lhs)
        parse(rhs)

    def test_build_and_parse_function_expression(self):
        expr = ""
        for token in ("sin(", "x", "^2", ")"):
            expr = apply_key(expr, token)
        self.assertEqual(expr, "sin(x^2)")
        parse(expr)

    def test_every_insert_token_is_solver_syntax(self):
        # Every insertable token must consist only of characters and
        # names the solver's parser accepts (no stray symbols like the
        # display-only ÷ / × / − labels, no unknown function names).
        known = ("sinh", "cosh", "sin", "cos", "tan", "log", "sqrt",
                 "abs", "pi")
        for row in KEY_ROWS:
            for label, token in row:
                if token in (BACK, CLEAR):
                    continue
                rest = token
                for name in known:
                    rest = rest.replace(name, "")
                rest = "".join(c for c in rest if c not in "xyzte")
                self.assertFalse(
                    any(c.isalpha() for c in rest),
                    f"token {token!r} (key {label!r}) leaves {rest!r}")
                for ch in token:
                    self.assertTrue(
                        ch.isalnum() or ch in "()+*/=;.^!-",
                        f"token {token!r} (key {label!r}) has {ch!r}")


if __name__ == "__main__":
    unittest.main()
