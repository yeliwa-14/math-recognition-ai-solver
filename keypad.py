"""
Scientific on-screen keypad for the "type it" box.

Pure data + one pure function, so the keypad is unit-testable without
Streamlit: KEY_ROWS is (button label, text to insert) and apply_key()
computes the new expression text for a key press. The two editing
actions are the tokens "<back>" (delete last character) and "<clear>".

The layout mirrors a phone scientific calculator (the user's
reference screenshot): powers and roots, trig and log, factorial,
digits and operators — plus the solver's own extras: "=" for
equations, ";" for systems, and the variable keys x / y / t / z.
Inserted text is solver syntax: "^" for powers (the parser accepts
it), "log(" for ln/log, "abs(" for |x|, "pi" for π.
"""

BACK = "<back>"
CLEAR = "<clear>"

KEY_ROWS = [
    [("(", "("), (")", ")"), ("x", "x"), ("y", "y"),
     ("π", "pi"), ("e", "e")],
    [("x²", "^2"), ("x³", "^3"), ("xʸ", "^"), ("√", "sqrt("),
     ("³√", "^(1/3)"), ("1/x", "1/")],
    [("sin", "sin("), ("cos", "cos("), ("tan", "tan("),
     ("ln", "log("), ("x!", "!"), ("|x|", "abs(")],
    [("7", "7"), ("8", "8"), ("9", "9"), ("÷", "/"),
     ("⌫", BACK), ("AC", CLEAR)],
    [("4", "4"), ("5", "5"), ("6", "6"), ("×", "*"),
     ("=", "="), (";", ";")],
    [("1", "1"), ("2", "2"), ("3", "3"), ("−", "-"),
     ("t", "t"), ("z", "z")],
    [("0", "0"), (".", "."), ("+", "+"), ("eˣ", "e^("),
     ("sinh", "sinh("), ("cosh", "cosh(")],
]


def apply_key(expression, token):
    """The expression text after one keypad press."""
    if token == CLEAR:
        return ""
    if token == BACK:
        return expression[:-1]
    return expression + token
