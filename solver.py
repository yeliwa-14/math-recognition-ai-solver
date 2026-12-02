"""
Math AI Project — Solver Core
=============================
Two classic-AI components power the step-by-step solutions:

1. A rule-based EXPERT SYSTEM for differentiation.
   A knowledge base of differentiation rules (constant, power, sum,
   product, quotient, chain, implicit) + a recursive inference engine
   that walks the expression tree, fires the matching rule at each node,
   and records every firing as one explanation step.

2. An A* SEARCH solver for equations.
   Solving is modelled as a state-space search:
     - State  = an equation (lhs, rhs)
     - Actions = algebraic moves applied to BOTH sides (move a term,
       divide by the x-coefficient, expand brackets)
     - Goal   = x isolated on one side, no x on the other
     - Heuristic h = x-terms on the wrong side + extra x-terms
                     + coefficient penalty + constant-on-x-side penalty
   The A* path IS the step-by-step solution shown to the student.

SymPy is used only to parse expressions, apply arithmetic safely and
verify final answers — the *reasoning* (which rule / which move, in
which order) is done by the two AI components above.
"""

import heapq
import itertools
import re

import sympy as sp
from sympy.parsing.sympy_parser import (
    parse_expr,
    standard_transformations,
    implicit_multiplication_application,
    convert_xor,
)

TRANSFORMS = standard_transformations + (
    implicit_multiplication_application,
    convert_xor,
)

x, y = sp.symbols("x y")

# Names the parser may CALL as functions. parse_expr uses eval() under the
# hood, so every input is validated against this allowlist first.
_ALLOWED_FUNCS = {
    "sin", "cos", "tan", "cot", "sec", "csc", "asin", "acos", "atan",
    "sinh", "cosh", "tanh", "log", "ln", "exp", "sqrt", "abs", "Abs",
}
_ALLOWED_CHARS = re.compile(r"^[A-Za-z0-9\s+\-*/^().,|!]*$")


# One-letter names that SymPy itself defines (E, I, N, O, Q, S ...): calling
# them (e.g. N(1), S(1)) runs SymPy code, so they are NOT plain symbols.
_SYMPY_SINGLE = {n for n in dir(sp) if len(n) == 1}


def _call_is_safe(name):
    """A name directly followed by '(' is either an allow-listed math
    function, or a plain one-letter symbol being multiplied (x(x+1)),
    optionally glued to a function (xsin(x) = x*sin(x))."""
    if name in _ALLOWED_FUNCS:
        return True
    if len(name) == 1:
        return name not in _SYMPY_SINGLE
    for fn in sorted(_ALLOWED_FUNCS, key=len, reverse=True):
        if name.endswith(fn):
            prefix = name[:-len(fn)]
            return all(c not in _SYMPY_SINGLE for c in prefix)
    return False


def _check_safe(text):
    """Reject anything that is not plain math before it reaches eval().

    Allowed: digits, letters, + - * / ^ ( ) , . | ! and whitespace; only
    known math functions may be called; no underscores (so no dunder
    tricks), no quotes/brackets, no attribute access."""
    if not _ALLOWED_CHARS.match(text):
        raise ValueError("the expression contains unsupported characters "
                         "(only digits, letters and + - * / ^ ( ) | are "
                         "allowed)")
    if re.search(r"\.\s*[A-Za-z]", text):
        raise ValueError("the expression contains an unsupported '.'")
    for name in re.findall(r"([A-Za-z]+)\s*\(", text):
        if not _call_is_safe(name):
            raise ValueError(f"unsupported function '{name}'")


def _expand_factorials(text):
    """Postfix factorial: SymPy's parser does not reliably accept
    'x!' / '5!' / '(x+1)!' across versions, so rewrite it to the
    equivalent factorial(...) call (binds to the preceding atom:
    a parenthesised group, a number, or a single letter)."""
    text = re.sub(r"\(([^()]+)\)!", r"factorial(\1)", text)
    text = re.sub(r"([A-Za-z]|\d+(?:\.\d+)?)!", r"factorial(\1)", text)
    return text


def parse(text):
    """Parse '3y^2' / '2x + 3' style input into a SymPy expression.
    'e' always means Euler's number (users type e^x constantly), and
    decimal literals are rationalized (0.5 -> 1/2) so the solvers work
    in exact arithmetic — float coefficients break the A* goal test
    (1.0*x never equals x). '|u|' is rewritten to abs(u)."""
    if len(text) > 300:
        raise ValueError("expression is too long (300 characters max)")
    _check_safe(text)
    text = re.sub(r"\|([^|]+)\|", r"abs(\1)", text)
    text = _expand_factorials(text)
    expr = parse_expr(
        text.replace("^", "**"),
        transformations=TRANSFORMS,
        local_dict={"e": sp.E},
    )
    try:
        return sp.nsimplify(expr, rational=True)
    except Exception:
        return expr

# ----------------------------------------------------------------------
# 1) EXPERT SYSTEM — differentiation with rule-firing steps
# ----------------------------------------------------------------------

class DiffExpert:
    """Recursive inference engine over a differentiation rule base.

    `dependent` holds symbols that are functions of the variable
    (e.g. y when differentiating w.r.t. x) -> implicit differentiation.
    """

    def __init__(self, var, dependent=()):
        self.var = var
        self.dependent = set(dependent)
        self.steps = []

    def _d(self, sym):
        # NOTE: sp.Derivative(symbol, var) auto-evaluates to 0 in SymPy
        # (a bare symbol has no declared dependence), so the implicit
        # derivative is carried as an explicit placeholder symbol "dy/dx".
        return sp.Symbol(f"d{sym.name}/d{self.var.name}")

    def diff(self, expr):
        expr = sp.expand(expr) if isinstance(expr, sp.Add) else expr
        if expr.is_Number:
            self.steps.append(
                f"Constant rule: d/d{self.var}({expr}) = 0 "
                f"(the derivative of a constant is zero)."
            )
            return sp.Integer(0)

        if expr == self.var:
            self.steps.append(
                f"Power rule: d/d{self.var}({self.var}) = 1."
            )
            return sp.Integer(1)

        if isinstance(expr, sp.Symbol) and expr not in self.dependent:
            # any other symbol (a, b, k...) is a constant w.r.t. the variable
            self.steps.append(
                f"{expr} is treated as a constant, so "
                f"d/d{self.var}({expr}) = 0."
            )
            return sp.Integer(0)

        if isinstance(expr, sp.Symbol):
            # a dependent variable, e.g. y while differentiating w.r.t. x
            self.steps.append(
                f"{expr} is a function of {self.var}, so by the chain rule "
                f"d/d{self.var}({expr}) = d{expr}/d{self.var}."
            )
            return self._d(expr)

        if isinstance(expr, sp.Add):
            self.steps.append(
                f"Sum rule: differentiate each term of ({expr}) separately."
            )
            return sum(self.diff(term) for term in expr.args)

        if isinstance(expr, sp.Mul):
            consts = [a for a in expr.args
                      if not a.has(self.var) and not any(a.has(d) for d in self.dependent)]
            rest = [a for a in expr.args if a not in consts]
            if consts and len(rest) == 1:
                c = sp.Mul(*consts)
                inner = rest[0]
                self.steps.append(
                    f"Constant multiple rule: the factor {c} is constant, "
                    f"keep it and differentiate ({inner})."
                )
                return c * self.diff(inner)
            neg_pows = [a for a in expr.args
                        if isinstance(a, sp.Pow) and a.exp.is_Number
                        and a.exp < 0]
            if neg_pows:
                # u / v written by SymPy as u * v**(-k): a real quotient
                v = sp.Mul(*[a.base ** (-a.exp) for a in neg_pows])
                u = sp.Mul(*[a for a in expr.args if a not in neg_pows])
                self.steps.append(
                    f"Quotient rule: d/d{self.var}[({u})/({v})] = "
                    f"(({u})'·({v}) - ({u})·({v})') / ({v})^2."
                )
                return (self.diff(u) * v - u * self.diff(v)) / v ** 2
            if len(expr.args) == 2:
                f_, g_ = expr.args
                self.steps.append(
                    f"Product rule: d/d{self.var}[({f_})·({g_})] = "
                    f"({f_})'·({g_}) + ({f_})·({g_})'."
                )
                return self.diff(f_) * g_ + f_ * self.diff(g_)
            first, rest_expr = expr.args[0], sp.Mul(*expr.args[1:])
            self.steps.append(
                f"Product rule: split ({expr}) as ({first})·({rest_expr})."
            )
            return self.diff(first) * rest_expr + first * self.diff(rest_expr)

        if isinstance(expr, sp.Pow):
            base, exp = expr.args
            if exp.is_Number and not base.has(self.var) and any(
                base.has(d) for d in self.dependent
            ):
                # e.g. y^2 differentiated w.r.t. x  -> chain rule + dy/dx
                self.steps.append(
                    f"Power rule on the outer function: "
                    f"d/du(u^{exp}) = {exp}·u^{exp - 1}, with u = {base}."
                )
                inner = self.diff(base)
                result = exp * base ** (exp - 1) * inner
                self.steps.append(
                    f"Chain rule: multiply by the derivative of the inside, "
                    f"giving {sp.simplify(result)}."
                )
                return result
            if exp.is_Number and base == self.var:
                self.steps.append(
                    f"Power rule: d/d{self.var}({self.var}^{exp}) = "
                    f"{exp}·{self.var}^{exp - 1}."
                )
                return exp * self.var ** (exp - 1)
            if exp.is_Number:
                self.steps.append(
                    f"Chain rule: treat ({base}) as the inside function; "
                    f"outer derivative is {exp}·({base})^{exp - 1}."
                )
                return exp * base ** (exp - 1) * self.diff(base)
            if not exp.is_Number and not base.has(self.var) and not any(
                base.has(d) for d in self.dependent
            ):
                # a^u with constant base a (e^u included): exponential rule
                if base == sp.E:
                    self.steps.append(
                        f"Exponential rule: d/d{self.var}(e^u) = e^u · u', "
                        f"with u = {exp}."
                    )
                    return expr * self.diff(exp)
                self.steps.append(
                    f"Exponential rule: d/d{self.var}({base}^u) = "
                    f"{base}^u · ln({base}) · u', with u = {exp}."
                )
                return expr * sp.log(base) * self.diff(exp)
            # general power a^b (both vary): logarithmic differentiation
            res = sp.diff(expr, self.var)
            self.steps.append(
                f"General power rule (logarithmic differentiation): "
                f"d/d{self.var}({expr}) = {res}."
            )
            return res

        if isinstance(expr, sp.Abs):
            inner = expr.args[0]
            self.steps.append(
                f"Absolute-value rule: d/d{self.var}(|u|) = sign(u) · u', "
                f"with u = {inner}."
            )
            return sp.sign(inner) * self.diff(inner)

        if isinstance(expr, (sp.sin, sp.cos, sp.tan, sp.exp, sp.log)) or (
            expr.is_Function and len(expr.args) == 1
        ):
            inner = expr.args[0]
            u = sp.Symbol("u")
            outer_deriv = sp.diff(expr.subs(inner, u), u).subs(u, inner)
            self.steps.append(
                f"Chain rule: derivative of the outer function "
                f"{type(expr).__name__} is {outer_deriv}; now multiply by "
                f"the derivative of the inside ({inner})."
            )
            return outer_deriv * self.diff(inner)

        # Unknown shape: verified fallback
        res = sp.diff(expr, self.var)
        self.steps.append(f"Differentiate ({expr}) directly: {res}.")
        return res


def differentiate_steps(expr_text, var="x", implicit_vars=("y",)):
    """Return (steps, result_expr). Supports implicit differentiation."""
    expr = parse(expr_text)
    var_sym = sp.Symbol(var)
    dependent = [sp.Symbol(v) for v in implicit_vars if sp.Symbol(v) != var_sym]
    expert = DiffExpert(var_sym, dependent)
    result = sp.simplify(expert.diff(expr))
    return expert.steps, result


# ----------------------------------------------------------------------
# 2) A* SEARCH — equation solving as state-space search
# ----------------------------------------------------------------------

def _x_terms(expr):
    return [t for t in sp.Add.make_args(sp.expand(expr)) if t.has(x)]


def _const_terms(expr):
    return [t for t in sp.Add.make_args(sp.expand(expr)) if not t.has(x)]


def _heuristic(state):
    """Admissible heuristic: a lower bound on the remaining moves.

    Three defect types each need at least one dedicated move:
      * an x-term on the wrong side  -> must be subtracted away
      * a constant on the x side     -> must be subtracted away
      * an x-coefficient different from 1 -> must be divided away
    BUT subtracting the wrong-side x-term can fix the coefficient as a
    side effect (5x - 7 = 4x + 9 -> x - 7 = 9), so the coefficient
    penalty is only counted when there is no wrong-side x-term.
    Counting all three unconditionally overestimates (it gave h = 4 for
    5x - 7 = 3x + 9, whose true cost is 3) and would break A*
    optimality — this version never overestimates for linear equations
    (verified against brute-force BFS in tests/test_solver.py).
    """
    lhs, rhs = state

    def cost(l, r):
        wrong_side_x = len(_x_terms(r))
        const_pen = len(_const_terms(l))
        coeff_pen = 0
        if wrong_side_x == 0:
            xt = _x_terms(l)
            if len(xt) == 1 and sp.expand(xt[0]).coeff(x) != 1:
                coeff_pen = 1
        return wrong_side_x + const_pen + coeff_pen

    return min(cost(lhs, rhs), cost(rhs, lhs))


def _is_goal(state):
    lhs, rhs = state
    return (lhs == x and not rhs.has(x)) or (rhs == x and not lhs.has(x))


def _moves(state):
    lhs, rhs = state
    out = []
    # move any additive term from one side to the other
    for side, (a, b) in enumerate(((lhs, rhs), (rhs, lhs))):
        for t in sp.Add.make_args(sp.expand(a)):
            na, nb = sp.expand(a - t), sp.expand(b - t)
            new = (na, nb) if side == 0 else (nb, na)
            out.append((f"Subtract ({t}) from both sides", new))
    # divide both sides by the x coefficient when a side is a single x-term + consts-free
    for side, (a, b) in enumerate(((lhs, rhs), (rhs, lhs))):
        xt = _x_terms(a)
        if len(xt) == 1 and not _const_terms(a):
            c = sp.expand(xt[0]).coeff(x)
            if c not in (0, 1):
                na, nb = sp.expand(a / c), sp.expand(b / c)
                new = (na, nb) if side == 0 else (nb, na)
                out.append((f"Divide both sides by {c}", new))
    # expand brackets when it reduces parenthesis depth
    el, er = sp.expand(lhs), sp.expand(rhs)
    if (el, er) != (lhs, rhs):
        out.append(("Expand the brackets", (el, er)))
    return out


def _solve_quadratic_steps(lhs, rhs):
    """Step-by-step for quadratics: standard form -> factor -> zero-product."""
    expr = sp.expand(lhs - rhs)
    steps = [f"Start: {lhs} = {rhs}",
             f"Move everything to one side: {expr} = 0"]
    factored = sp.factor(expr)
    if factored != expr:
        steps.append(f"Factor the quadratic: {factored} = 0")
    roots = sp.solve(sp.Eq(expr, 0), x)
    linear_factors = [f for f in sp.Mul.make_args(factored)
                      if sp.Poly(f, x) is not None and sp.Poly(f, x).degree() == 1]
    if linear_factors and len(roots) == len(linear_factors):
        steps.append("Zero-product property: set each factor equal to zero.")
        for f, r in zip(linear_factors, sorted(roots, key=str)):
            steps.append(f"{f} = 0  ->  x = {r}")
    steps.append(f"Solution: x = {', '.join(str(r) for r in roots)}")
    if any(sp.im(r) != 0 for r in roots):
        steps.append("Note: the roots are complex numbers (no real solution).")
    return steps, set(roots)


def solve_equation_astar(equation_text, max_nodes=5000):
    """A* over equation states. Returns (steps, solution_set)."""
    if "=" not in equation_text:
        raise ValueError("equation must contain '='")
    lhs_t, rhs_t = equation_text.split("=", 1)
    start = (sp.expand(parse(lhs_t)), sp.expand(parse(rhs_t)))

    degree = sp.Poly(sp.expand(start[0] - start[1]), x).degree() \
        if sp.expand(start[0] - start[1]).has(x) else 0
    if degree is not None and degree > 1:
        if degree == 2:
            return _solve_quadratic_steps(*start)
        raise ValueError(
            f"This is a degree-{degree} equation. The A* search itself "
            "covers linear equations — use the universal solver "
            "(solve_any), which routes every equation family to its "
            "own step generator."
        )

    counter = itertools.count()
    open_heap = [(_heuristic(start), 0, next(counter), start, [])]
    seen = {start: 0}

    while open_heap and max_nodes > 0:
        f, g, _, state, path = heapq.heappop(open_heap)
        max_nodes -= 1
        if _is_goal(state):
            sol_side = state[1] if state[0] == x else state[0]
            steps = [f"Start: {start[0]} = {start[1]}"]
            for action, st in path:
                steps.append(f"{action}:  {st[0]} = {st[1]}")
            steps.append(f"Solution: x = {sol_side}")
            return steps, {sol_side}
        for action, nxt in _moves(state):
            if nxt == state:
                continue
            ng = g + 1
            if nxt in seen and seen[nxt] <= ng:
                continue
            seen[nxt] = ng
            heapq.heappush(
                open_heap,
                (ng + _heuristic(nxt), ng, next(counter), nxt,
                 path + [(action, nxt)]),
            )
    raise ValueError(
        "The A* solver could not solve this equation within its search "
        "budget. It covers linear equations (and quadratics via factoring) "
        "in one unknown, x."
    )


# ============================================================
# Universal equation solver: polynomials of any degree, rational,
# radical, exponential, logarithmic, trigonometric, absolute-value
# equations, and linear systems. Linear equations still go through
# the A* search above (the course showcase); every other family has
# its own step generator, and every candidate answer is verified by
# substitution into the ORIGINAL equation before it is reported.
# ============================================================

y, z = sp.symbols("y z")


_SAMPLES = (sp.Rational(2), sp.Rational(3, 2), sp.Rational(7, 3))


def _numeric_ok(l, r, v):
    """True/False if both sides evaluate to numbers; None if they cannot
    be evaluated (division by zero, leftover symbols...)."""
    try:
        l = complex(sp.N(l, 15))
        r = complex(sp.N(r, 15))
        v = complex(sp.N(v, 15))
    except Exception:
        return None
    if any(c != c for c in (l, r, v)):  # NaN
        return None
    # A REAL candidate must make both sides real numbers: a complex side
    # (log of a negative, sqrt of a negative ...) means it is outside the
    # real domain. Non-real candidates (x = i for x^2+1 = 0) are judged by
    # substitution alone.
    if abs(v.imag) < 1e-12 and (abs(l.imag) > 1e-9 or abs(r.imag) > 1e-9):
        return False
    return abs(l - r) < 1e-6


def _holds(lhs, rhs, var, val):
    """True if var = val satisfies lhs = rhs in the intended domain.

    Numeric candidates are checked by substitution with the real-domain
    rule above. Candidates that still contain symbolic parameters (e.g.
    x = 5 - a for x + a = 5) are checked symbolically (simplify == 0)
    and, failing that, at several sample values of the parameters."""
    try:
        val = sp.sympify(val)
        l, r = lhs.subs(var, val), rhs.subs(var, val)
    except Exception:
        return False
    syms = sorted(l.free_symbols | r.free_symbols | val.free_symbols,
                  key=str)
    if not syms:
        return _numeric_ok(l, r, val) is True
    try:
        if sp.simplify(l - r) == 0:
            return True
    except Exception:
        pass
    verdicts = []
    for k in range(3):
        sub = {s_: _SAMPLES[(k + i) % 3] for i, s_ in enumerate(syms)}
        verdicts.append(_numeric_ok(l.subs(sub), r.subs(sub),
                                    val.subs(sub)))
    known = [v for v in verdicts if v is not None]
    return bool(known) and all(known)


def _verify(lhs, rhs, sols):
    """Keep only candidates that satisfy the original equation."""
    return [s for s in sols if _holds(lhs, rhs, x, s)]


def _solution_line(roots):
    if not roots:
        return "Solution: no (real) solution satisfies the original equation."
    return "Solution: x = " + ", ".join(str(r) for r in roots)


def _quadratic_formula_steps(expr):
    """Steps + roots for a*x^2 + b*x + c (= 0) via the quadratic formula."""
    a, b, c = sp.Poly(expr, x).all_coeffs()
    disc = sp.expand(b ** 2 - 4 * a * c)
    steps = [
        f"Quadratic formula with a = {a}, b = {b}, c = {c}.",
        f"Discriminant: D = b^2 - 4ac = {disc}.",
    ]
    if disc >= 0:
        steps.append(f"x = (-b ± sqrt(D)) / (2a) = ({-b} ± {sp.sqrt(disc)}) / {2 * a}.")
    else:
        steps.append("D < 0, so the roots are complex numbers.")
    roots = sp.solve(expr, x)
    return steps, roots


def _solve_polynomial_steps(lhs, rhs):
    expr = sp.expand(lhs - rhs)
    poly = sp.Poly(expr, x)
    steps = [f"Start: {lhs} = {rhs}",
             f"Standard form: {expr} = 0 (degree {poly.degree()})."]
    factored = sp.factor(expr)
    roots = []
    if factored != expr:
        steps.append(f"Factor: {factored} = 0")
        steps.append("Zero-product property: solve each factor separately.")
        for f in sp.Mul.make_args(factored):
            fp = sp.Poly(f, x)
            if fp is None:
                continue
            if fp.degree() == 1:
                r = sp.solve(f, x)[0]
                steps.append(f"{f} = 0  ->  x = {r}")
                roots.append(r)
            elif fp.degree() == 2:
                sub_steps, sub_roots = _quadratic_formula_steps(f)
                steps += sub_steps
                roots += sub_roots
            else:
                for r in sp.nroots(f):
                    steps.append(f"{f} = 0  ->  x ≈ {complex(r)} (numeric root)")
                    roots.append(sp.nsimplify(complex(r), rational=False))
    elif poly.degree() == 2:
        sub_steps, roots = _quadratic_formula_steps(expr)
        steps += sub_steps
    else:
        steps.append("This polynomial does not factor over the rationals; "
                     "its roots are computed numerically.")
        for r in sp.nroots(expr):
            rv = complex(r)
            val = rv.real if abs(rv.imag) < 1e-12 else rv
            steps.append(f"x ≈ {val}")
            roots.append(sp.nsimplify(val, rational=False))
    roots = _verify(lhs, rhs, roots)
    steps.append(_solution_line(roots))
    return steps, set(roots)


def _solve_rational_steps(lhs, rhs):
    expr = lhs - rhs
    den_factors = sorted(
        {p.base ** (-p.exp) for p in expr.atoms(sp.Pow)
         if p.exp.is_Number and p.exp < 0 and p.base.has(x)},
        key=str)
    lcd = sp.Mul(*den_factors)
    num = sp.expand(sp.cancel(expr * lcd))
    steps = [f"Start: {lhs} = {rhs}",
             f"Multiply both sides by the LCD, {lcd}: the denominators cancel.",
             f"Resulting equation: {num} = 0"]
    if sp.Poly(num, x).degree() == 1:
        sub_steps, roots_set = solve_equation_astar(f"{num} = 0")
        steps += sub_steps[1:-1]
        roots = list(roots_set)
    else:
        sub_steps, roots_set = _solve_polynomial_steps(num, sp.Integer(0))
        steps += sub_steps[2:-1]
        roots = list(roots_set)
    kept = []
    for r in roots:
        if any(complex(sp.N(d.subs(x, r))) == 0 for d in den_factors):
            steps.append(f"x = {r} makes a denominator zero — extraneous, rejected.")
        else:
            kept.append(r)
    steps.append(_solution_line(kept))
    return steps, set(kept)


def _solve_radical_steps(lhs, rhs):
    expr = sp.expand(lhs - rhs)
    rads = [p for p in expr.atoms(sp.Pow)
            if p.exp == sp.Rational(1, 2) and p.base.has(x)]
    steps = [f"Start: {lhs} = {rhs}"]
    if len(rads) == 1:
        rad = rads[0]
        terms = list(sp.Add.make_args(expr))
        with_rad = sum(t for t in terms if t.has(rad))
        without = sum(t for t in terms if not t.has(rad))
        coeff = sp.simplify(with_rad / rad)
        if coeff.has(x) or coeff == 0:
            steps.append("Isolate the square root and square both sides.")
        else:
            steps.append(f"Isolate the square root term: "
                         f"{with_rad} = {-without}")
            isolated = sp.expand(-without)
            if coeff != 1:
                isolated = sp.expand(isolated / coeff)
                steps.append(f"Divide both sides by {coeff}: "
                             f"{rad} = {isolated}")
            squared = sp.expand(isolated ** 2)
            steps.append(f"Square both sides: {rad.base} = {squared}")
    else:
        steps.append("Isolate a square root and square both sides "
                     "(repeating if needed) to clear all radicals.")
    candidates = sp.solve(sp.Eq(lhs, rhs), x)
    roots = _verify(lhs, rhs, candidates)
    rejected = [c for c in candidates if c not in roots]
    for r in rejected:
        steps.append(f"Check x = {r}: it does NOT satisfy the original "
                     "equation — extraneous root from squaring, rejected.")
    for r in roots:
        steps.append(f"Check x = {r}: it satisfies the original equation. ✓")
    steps.append(_solution_line(roots))
    return steps, set(roots)


def _solve_exponential_steps(lhs, rhs):
    steps = [f"Start: {lhs} = {rhs}"]
    # Pattern: one exponential term a**f(x) (or exp(f(x))), possibly
    # times a constant, alone against a constant -> real ln steps.
    atoms = [p for p in (lhs - rhs).atoms(sp.Pow) if p.exp.has(x)]
    atoms += [e for e in (lhs - rhs).atoms(sp.exp)]
    done = False
    if len(atoms) == 1:
        term = atoms[0]
        for side, other in ((lhs, rhs), (rhs, lhs)):
            if other.has(x) or not side.has(term):
                continue
            coeff = side.coeff(term)
            if coeff == 0 or sp.simplify(side / coeff - term) != 0:
                continue
            if True:
                base = term.base if isinstance(term, sp.Pow) else sp.E
                base = term.base if isinstance(term, sp.Pow) else sp.E
                expo = term.exp if isinstance(term, sp.Pow) else term.args[0]
                const = other
                if coeff != 1:
                    steps.append(f"Divide both sides by {coeff}: "
                                 f"{term} = {sp.simplify(other / coeff)}")
                    const = sp.simplify(other / coeff)
                steps.append(f"Take the natural logarithm of both sides: "
                             f"{expo}·ln({base}) = ln({const})"
                             if base != sp.E else
                             f"Take the natural logarithm of both sides: "
                             f"{expo} = ln({const})")
                target = sp.log(const) / sp.log(base)
                steps.append(f"So the exponent must equal: {expo} = {target}")
                if sp.Poly(sp.expand(expo - target), x) is not None and \
                        sp.Poly(sp.expand(expo - target), x).degree() == 1:
                    sub_steps, roots_set = solve_equation_astar(
                        f"{expo} = {target}")
                    steps += sub_steps[1:-1]
                    roots = _verify(lhs, rhs, list(roots_set))
                else:
                    roots = _verify(lhs, rhs, sp.solve(sp.Eq(expo, target), x))
                steps.append(_solution_line(roots))
                done = True
                break
    if not done:
        steps.append("This exponential form is outside the step-by-step "
                     "patterns, so it is solver-assisted: solved "
                     "symbolically, and every candidate is verified by "
                     "substitution.")
        roots = _verify(lhs, rhs, sp.solve(sp.Eq(lhs, rhs), x))
        steps.append(_solution_line(roots))
        return steps, set(roots)
    return steps, set(roots)


def _solve_log_steps(lhs, rhs):
    steps = [f"Start: {lhs} = {rhs}"]
    logs = list((lhs - rhs).atoms(sp.log))
    done = False
    # Pattern: log_b(u) = c, or log_b(u) + log_b(v) = c (same base):
    # combine, rewrite in exponential form, solve u(*v) = b**c.
    for side, other in ((lhs, rhs), (rhs, lhs)):
        if other.has(x):
            continue
        side_logs = list(side.atoms(sp.log))
        other_logs = list(other.atoms(sp.log))
        if not side_logs or len(side_logs) + len(other_logs) != len(logs):
            continue
        bases = {lg.args[1] if len(lg.args) > 1 else sp.E for lg in side_logs}
        if len(other_logs) == 1:
            olg = other_logs[0]
            bases.add(olg.args[1] if len(olg.args) > 1 else sp.E)
        elif other.has(sp.log):
            continue
        if len(bases) != 1:
            continue
        base = bases.pop()
        inner = sp.Mul(*[lg.args[0] for lg in side_logs])
        rest = sp.simplify(side - sum(side_logs))
        if rest != 0:
            continue
        if len(side_logs) > 1:
            steps.append("Combine with the product law: "
                         + " + ".join(f"log({lg.args[0]})" for lg in side_logs)
                         + f" = log({inner})")
        if other_logs:
            target = other_logs[0].args[0]
            steps.append(f"Both sides are now a log with base {base}, so "
                         f"the arguments must be equal: {inner} = {target}")
        else:
            if other.has(sp.I):
                steps.append(
                    "A real logarithm is only defined for positive "
                    "arguments, but the other side contains the log of "
                    "a non-positive number — undefined over the reals.")
                steps.append(_solution_line([]))
                return steps, set()
            steps.append(f"Rewrite in exponential form: {inner} = "
                         f"{base}^({other})")
            target = sp.simplify(base ** other)
        sub_steps, roots_set = _solve_any_core(f"{inner} = {target}")
        if inner != x:
            steps += [s for s in sub_steps
                      if not s.startswith("Start:")
                      and not s.startswith("Solution:")]
        roots = _verify(lhs, rhs, list(roots_set))
        for r in roots:
            steps.append(f"Domain check: log arguments at x = {r} are "
                         "positive — valid.")
        steps.append(_solution_line(roots))
        done = True
        break
    if not done:
        steps.append("This logarithmic form is outside the step-by-step "
                     "patterns, so it is solver-assisted: solved "
                     "symbolically, and every candidate is verified by "
                     "substitution (including the log-domain check).")
        roots = _verify(lhs, rhs, sp.solve(sp.Eq(lhs, rhs), x))
        steps.append(_solution_line(roots))
    return steps, set(roots)


def _solve_trig_steps(lhs, rhs):
    steps = [f"Start: {lhs} = {rhs}"]
    trigs = list((lhs - rhs).atoms(sp.sin, sp.cos, sp.tan))
    done = False
    # Pattern: a single trig function of x alone against a constant ->
    # reference angle + unit-circle symmetry, all values shown.
    if len(trigs) == 1 and trigs[0].args[0] == x:
        func = trigs[0]
        for side, other in ((lhs, rhs), (rhs, lhs)):
            if side == func and not other.has(x):
                c = other
                if isinstance(func, (sp.sin, sp.cos)) and c.is_Number \
                        and abs(float(c)) > 1:
                    steps.append(f"{func.func.__name__}(x) always lies in "
                                 f"[-1, 1], so it can never equal {c}.")
                    steps.append("Solution in [0, 2π): no (real) solution.")
                    return steps, set()
                if isinstance(func, sp.sin):
                    alpha = sp.asin(c)
                    cand = {alpha % (2 * sp.pi), (sp.pi - alpha) % (2 * sp.pi)}
                    rule = ("Sine takes this value in two quadrants: "
                            "x = α and x = π − α")
                elif isinstance(func, sp.cos):
                    alpha = sp.acos(c)
                    cand = {alpha % (2 * sp.pi), (-alpha) % (2 * sp.pi)}
                    rule = ("Cosine takes this value in two quadrants: "
                            "x = α and x = 2π − α")
                else:
                    alpha = sp.atan(c)
                    cand = {alpha % (2 * sp.pi), (alpha + sp.pi) % (2 * sp.pi)}
                    rule = ("Tangent repeats every π: "
                            "x = α and x = α + π")
                steps.append(f"Reference angle: α = {func.func.__name__}"
                             f"⁻¹({c}) = {alpha}")
                steps.append(rule + f"  (α = {alpha})")
                roots = _verify(lhs, rhs, sorted(cand, key=lambda s: float(s)))
                for r in roots:
                    steps.append(f"x = {r}  (≈ {float(r):.3f} rad)")
                steps.append("Solution in [0, 2π): x = "
                             + ", ".join(str(r) for r in roots))
                done = True
                break
    if not done:
        steps.append("This trigonometric form is outside the step-by-step "
                     "patterns, so it is solver-assisted: solved over "
                     "[0, 2π), and every candidate is verified by "
                     "substitution.")
        sol = sp.solveset(sp.Eq(lhs, rhs), x, domain=sp.Interval(0, 2 * sp.pi))
        roots = _verify(lhs, rhs,
                        sorted([s for s in sol if s < 2 * sp.pi],
                               key=lambda s: float(s)))
        steps.append("Solution in [0, 2π): x = "
                     + ", ".join(str(r) for r in roots))
        return steps, set(roots)
    return steps, set(roots)


_DERIV_SYM = re.compile(r"^d([A-Za-z])/d([A-Za-z])$")


def pretty_text(text):
    """Display form of solver text for the UI: no raw ** / * (Markdown
    eats them) and the implicit-derivative placeholder is parenthesised,
    so `6*y**2*dy/dx` reads as 6·y^2·(dy/dx) instead of 6 dy / dx y."""
    text = re.sub(r"(?<![\w(])d([A-Za-z])/d([A-Za-z])(?![\w)])",
                  r"(d\1/d\2)", str(text))
    return text.replace("**", "^").replace("*", "·")


def result_latex(expr):
    """LaTeX for a result, typesetting the placeholder as \\frac{dy}{dx}."""
    sub = {}
    for sym in getattr(expr, "free_symbols", ()):
        m = _DERIV_SYM.match(sym.name)
        if m:
            sub[sym] = sp.Symbol(rf"\frac{{d{m.group(1)}}}{{d{m.group(2)}}}")
    return sp.latex(expr.xreplace(sub) if sub else expr)


def format_solution_set(sol):
    """Human-readable form of a SymPy solution set, e.g. 0 ≤ x ≤ 1."""
    if isinstance(sol, sp.FiniteSet):
        return "x = " + ", ".join(str(v) for v in sol)
    text = str(sol.as_relational(x))
    for a_, b_ in ((" & ", " and "), (" | ", " or "), ("<=", "≤"),
                   (">=", "≥")):
        text = text.replace(a_, b_)
    return text.replace("(", "").replace(")", "")


def _solve_abs_multi(lhs, rhs, abs_atoms):
    """Case split over EVERY absolute value (sign of each argument).
    Each case yields a SET (points or intervals); the answer is their
    union, so equations like |x| + |x-1| = 1 give 0 ≤ x ≤ 1."""
    if len(abs_atoms) > 3:
        raise ValueError("At most 3 absolute-value terms are supported.")
    if any(a.args[0].has(sp.Abs) for a in abs_atoms):
        raise ValueError("Nested absolute values are not supported.")
    steps = [f"Start: {lhs} = {rhs}",
             "There are several absolute values, so split into cases by "
             "the sign of each expression inside |...|."]
    total = sp.EmptySet
    for signs in itertools.product((1, -1), repeat=len(abs_atoms)):
        sub = {a: sg * a.args[0] for a, sg in zip(abs_atoms, signs)}
        label = " and ".join(
            f"{a.args[0]} {'>=' if sg == 1 else '<'} 0"
            for a, sg in zip(abs_atoms, signs))
        l2, r2 = lhs.xreplace(sub), rhs.xreplace(sub)
        region = sp.S.Reals
        for a, sg in zip(abs_atoms, signs):
            cond = (a.args[0] >= 0) if sg == 1 else (a.args[0] < 0)
            region = region.intersect(
                sp.solve_univariate_inequality(cond, x, relational=False))
        case_sol = sp.solveset(sp.Eq(l2, r2), x, domain=sp.S.Reals)
        if isinstance(case_sol, sp.ConditionSet):
            raise ValueError("Could not solve one of the absolute-value "
                             "cases in closed form.")
        part = region.intersect(case_sol)
        if part == sp.EmptySet:
            continue
        total = total.union(part)
        if isinstance(part, sp.FiniteSet):
            for r in sorted(part, key=lambda v: float(v)):
                steps.append(f"Case {label}: x = {r} "
                             "(consistent with the case).")
        else:
            steps.append(f"Case {label}: every x with "
                         f"{format_solution_set(part)} works.")
    if isinstance(total, sp.FiniteSet):
        roots = _verify(lhs, rhs, sorted(total, key=lambda v: float(v)))
        steps.append(_solution_line(roots))
        return steps, set(roots)
    if total == sp.EmptySet:
        steps.append(_solution_line([]))
        return steps, set()
    steps.append("Solution: " + format_solution_set(total))
    return steps, total


def _solve_abs_steps(lhs, rhs):
    abs_atoms = list((lhs - rhs).atoms(sp.Abs))
    if len(abs_atoms) > 1:
        return _solve_abs_multi(lhs, rhs, abs_atoms)
    target = abs_atoms[0]
    inside = target.args[0]
    steps = [f"Start: {lhs} = {rhs}",
             f"|{inside}| equals either {inside} or -({inside}), so "
             "split into two cases."]
    roots = []
    for sign, label in ((1, f"{inside} >= 0"), (-1, f"{inside} < 0")):
        l2 = lhs.replace(lambda e: e == target, lambda e: sign * inside)
        r2 = rhs.replace(lambda e: e == target, lambda e: sign * inside)
        for r in _verify(lhs, rhs, sp.solve(sp.Eq(l2, r2), x)):
            try:
                val = float(sp.N(inside.subs(x, r)))
            except Exception:
                continue
            if (sign == 1 and val >= 0) or (sign == -1 and val < 0):
                steps.append(f"Case {label}: x = {r} (consistent with the case).")
                roots.append(r)
    steps.append(_solution_line(roots))
    return steps, set(roots)


def _solve_system_steps(text):
    parts = [p.strip() for p in text.split(";") if p.strip()]
    eqs, syms = [], set()
    for p in parts:
        l, r = p.split("=", 1)
        l, r = parse(l), parse(r)
        eqs.append(sp.Eq(l, r))
        syms |= (l.free_symbols | r.free_symbols)
    syms = sorted(syms, key=str)
    for e in eqs:
        try:
            p = sp.Poly(sp.expand(e.lhs - e.rhs), *syms)
        except Exception:
            p = None
        if p is None or p.total_degree() > 1:
            raise ValueError(
                "Only LINEAR systems are supported by the step-by-step "
                "elimination solver (every equation must be degree 1 "
                "in its variables). This system contains a non-linear "
                "equation."
            )
    steps = ["System of equations:"] + [f"  {e.lhs} = {e.rhs}" for e in eqs]
    if len(eqs) == 2 and len(syms) == 2:
        a, b = syms
        e1 = sp.expand(eqs[0].lhs - eqs[0].rhs)
        e2 = sp.expand(eqs[1].lhs - eqs[1].rhs)
        c1, c2 = e1.coeff(b), e2.coeff(b)
        if c1 == 0 and c2 == 0:
            a, b = b, a  # b is absent from both: eliminate the other one
            c1, c2 = e1.coeff(b), e2.coeff(b)
        if c1 == 0 and c2 == 0:
            raise ValueError("This system has no usable variables.")
        combo = sp.expand(e1 * c2 - e2 * c1)
        steps.append(f"Eliminate {b}: combine the equations to get {combo} = 0.")
        if a not in combo.free_symbols:
            if combo == 0:
                steps.append("The two equations are the same line — "
                             "the system is dependent.")
                steps.append("Solution: infinitely many solutions "
                             "(the equations describe the same line).")
            else:
                steps.append("The combination gives a contradiction — "
                             "the lines are parallel and never meet.")
                steps.append("Solution: no solution (inconsistent system).")
            return steps, {}
        va = sp.solve(combo, a)[0]
        steps.append(f"Solve for {a}: {a} = {va}.")
        # back-substitute into an equation that actually contains b
        k = 0 if c1 != 0 else 1
        vb = sp.solve(eqs[k].subs(a, va), b)[0]
        steps.append(f"Substitute back into equation {k + 1}: {b} = {vb}.")
        sol = {a: va, b: vb}
    else:
        steps.append("Solve by Gaussian elimination (row reduction).")
        sols = sp.solve(eqs, syms, dict=True)
        if not sols:
            steps.append("Solution: no solution (inconsistent system).")
            return steps, {}
        sol = sols[0]
    steps.append("Solution: " + ", ".join(f"{k} = {v}" for k, v in sol.items()))
    return steps, sol


def _solve_any_core(equation_text):
    """Dispatch to the right step-generating solver for any equation type.
    Returns (steps, solutions) — a set of x-values, or a dict for systems."""
    text = equation_text.strip()
    if ";" in text:
        return _solve_system_steps(text)
    if "=" not in text:
        raise ValueError("equation must contain '='")
    lhs_t, rhs_t = text.split("=", 1)
    lhs, rhs = parse(lhs_t), parse(rhs_t)
    expr = lhs - rhs

    if sp.expand(expr) == 0:
        return (["Start: " + f"{lhs} = {rhs}",
                 "Both sides are identical after simplification — this "
                 "is an identity, true for every value of x.",
                 "Solution: infinitely many solutions (all real x)."],
                set())
    if not expr.free_symbols:
        return (["Start: " + f"{lhs} = {rhs}",
                 f"The equation reduces to {sp.expand(expr)} = 0, which "
                 "is false — the two sides can never be equal.",
                 "Solution: no solution."],
                set())

    others = [s for s in (y, z) if s in expr.free_symbols]
    if x not in expr.free_symbols and len(others) == 1:
        s = others[0]
        steps = [f"Start: {lhs} = {rhs}",
                 f"The unknown in this equation is {s}; solving for {s}."]
        roots = []
        for cand in sp.solve(sp.Eq(lhs, rhs), s):
            try:
                if abs(complex(sp.N(lhs.subs(s, cand)))
                       - complex(sp.N(rhs.subs(s, cand)))) < 1e-6:
                    roots.append(cand)
            except Exception:
                continue
        steps.append("Solution: " + (f"{s} = "
                       + ", ".join(str(r) for r in roots) if roots
                       else "no (real) solution."))
        return steps, set(roots)

    if expr.has(sp.sin, sp.cos, sp.tan):
        return _solve_trig_steps(lhs, rhs)
    if expr.has(sp.log):
        return _solve_log_steps(lhs, rhs)
    if expr.has(sp.Abs):
        return _solve_abs_steps(lhs, rhs)
    if expr.has(sp.exp) or any(p.exp.has(x) for p in expr.atoms(sp.Pow)):
        return _solve_exponential_steps(lhs, rhs)
    if any(p.exp == sp.Rational(1, 2) and p.base.has(x)
           for p in expr.atoms(sp.Pow)):
        return _solve_radical_steps(lhs, rhs)
    if any(p.exp.is_Number and p.exp < 0 and p.base.has(x)
           for p in expr.atoms(sp.Pow)):
        return _solve_rational_steps(lhs, rhs)
    try:
        poly = sp.Poly(sp.expand(expr), x)
    except sp.PolynomialError:
        poly = None
    if poly is not None:
        if poly.degree() == 1:
            return solve_equation_astar(equation_text)
        if poly.degree() >= 2:
            return _solve_polynomial_steps(lhs, rhs)
    # Fallback: symbolic solve + verification, numeric if needed.
    steps = [f"Start: {lhs} = {rhs}",
             "Solver-assisted (outside the step-by-step patterns): solved "
             "symbolically; every candidate is verified by substitution "
             "into the original equation."]
    roots = _verify(lhs, rhs, sp.solve(sp.Eq(lhs, rhs), x))
    if not roots:
        steps.append("No closed-form solution; a numeric approximation "
                     "is computed instead.")
        for guess in (0, 1, -1, 2, -2):
            try:
                r = sp.nsolve(sp.Eq(lhs, rhs), x, guess)
                roots = _verify(lhs, rhs, [sp.nsimplify(complex(r), rational=False)])
                if roots:
                    break
            except Exception:
                continue
    steps.append(_solution_line(roots))
    return steps, set(roots)


def _fmt(v):
    try:
        v = sp.simplify(v)
    except Exception:
        pass
    return str(v)


def _set_samples(sol):
    """A few representative points of an interval / union of intervals."""
    pts = []
    for part in (sol.args if isinstance(sol, sp.Union) else [sol]):
        if isinstance(part, sp.Interval):
            lo, hi = part.start, part.end
            if lo.is_finite and hi.is_finite:
                cands = [(lo + hi) / 2, lo + (hi - lo) / 4]
                if not part.left_open:
                    cands.append(lo)
                if not part.right_open:
                    cands.append(hi)
            elif lo.is_finite:
                cands = [lo + 1, lo + 10] + ([] if part.left_open else [lo])
            elif hi.is_finite:
                cands = [hi - 1, hi - 10] + ([] if part.right_open else [hi])
            else:
                cands = [0, 1, -1]
            pts += cands
        elif isinstance(part, sp.FiniteSet):
            pts += list(part)
    return pts


def _final_verify(text, steps, sol):
    """Shared last stage for EVERY solving path: substitute each answer
    into the ORIGINAL equation(s) and drop any that do not hold."""
    if isinstance(sol, sp.Set) and not isinstance(sol, sp.FiniteSet):
        lhs_t, rhs_t = text.split("=", 1)
        lhs, rhs = parse(lhs_t), parse(rhs_t)
        pts = _set_samples(sol)
        if not pts or not all(_holds(lhs, rhs, x, p) for p in pts):
            raise ValueError("internal check failed: the solution set "
                             "does not satisfy the original equation.")
        note = ("Verification: sample points "
                + ", ".join(f"x = {p}" for p in pts[:4])
                + " from the solution set all satisfy the original "
                  "equation. ✓")
        steps = list(steps)
        steps.insert(len(steps) - 1, note)
        return steps, sol
    if not sol:
        return steps, sol
    if isinstance(sol, dict):  # linear system
        eqs = []
        for part in text.split(";"):
            if part.strip():
                l, r = part.split("=", 1)
                eqs.append((parse(l), parse(r)))
        ok = all(abs(complex(sp.N(l.subs(sol) - r.subs(sol)))) < 1e-6
                 for l, r in eqs)
        if not ok:
            raise ValueError("internal check failed: the computed solution "
                             "does not satisfy the original system.")
        note = "Verification: substituting " + ", ".join(
            f"{k} = {v}" for k, v in sol.items()) + \
            " into every original equation gives true statements. ✓"
    else:
        lhs_t, rhs_t = text.split("=", 1)
        lhs, rhs = parse(lhs_t), parse(rhs_t)
        syms = (lhs - rhs).free_symbols
        var = x if x in syms else (next(iter(syms)) if len(syms) == 1 else x)
        good = [r for r in sol if _holds(lhs, rhs, var, r)]
        if len(good) != len(sol):
            bad = [r for r in sol if r not in good]
            steps = steps + [f"Verification: {var} = {b} does NOT satisfy "
                             "the original equation — rejected."
                             for b in bad]
            sol = set(good)
            if not sol:
                return steps + ["Solution: no (real) solution satisfies "
                                "the original equation."], sol
        shown = sorted(sol, key=lambda r: str(r))[:3]
        note = "Verification: " + "; ".join(
            f"{var} = {r} gives {_fmt(lhs.subs(var, r))} = "
            f"{_fmt(rhs.subs(var, r))}" for r in shown) + " ✓"
    steps = list(steps)
    if steps and steps[-1].startswith("Solution"):
        steps.insert(len(steps) - 1, note)
    else:
        steps.append(note)
    return steps, sol


def solve_any(equation_text):
    """Solve any supported equation family and verify the answer.
    Returns (steps, solutions) — a set of values, or a dict for systems."""
    try:
        steps, sol = _solve_any_core(equation_text)
    except TypeError as e:
        if "Relational" in str(e):  # sign of a symbolic parameter unknown
            raise ValueError(
                "This equation contains a symbolic parameter whose sign "
                "decides the answer (e.g. x^2 = a). Give the parameter a "
                "number, or use a linear form like x + a = 5.") from e
        raise
    return _final_verify(equation_text.strip(), steps, sol)


# ----------------------------------------------------------------------
if __name__ == "__main__":
    print("=== Implicit differentiation (the video example) ===")
    steps, res = differentiate_steps("3*y^2", var="x")
    for s in steps:
        print(" -", s)
    print("Result:", res)

    print("\n=== Ordinary differentiation ===")
    steps, res = differentiate_steps("x^3 + 2*x", var="x")
    for s in steps:
        print(" -", s)
    print("Result:", res)

    print("\n=== A* equation solving ===")
    steps, sol = solve_equation_astar("2*x + 3 = 11")
    for s in steps:
        print(" -", s)
    print("Verified with SymPy:", sp.solve(sp.Eq(2 * x + 3, 11), x))
