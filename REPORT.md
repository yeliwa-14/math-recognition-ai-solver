# Math Recognition & Step-by-Step Solver

**AI Course Project — Report**

- **Student:** Youssef Eliwa
- **Faculty:** Computers and Information, Tanta University
- **Project type:** Individual project
- **Deliverables:** Live demonstration + GitHub repository

---

## 1. Introduction

Smart-board applications can photograph a handwritten math problem and
return a final answer — but an answer alone does not teach. Students
learn from the *steps*: which rule was applied, in what order, and why.

This project builds a small smart-board-style application with an
explicit educational goal:

1. The user handwrites a math expression on a drawing board (or types
   it, as a fallback).
2. A Transformer-based OCR model recognizes the handwriting and
   converts it to LaTeX.
3. A symbolic solver produces the solution **step by step**. For every
   standard form, each step is produced by the project's own
   algorithms — a fired rule, a search move, an algebraic
   transformation computed from the expression itself — not text
   generated after the fact. Non-standard forms outside those
   patterns are solved with symbolic assistance, are labelled as
   such in the app's own steps, and are still verified by
   substitution.

The solver deliberately uses two classical AI techniques taught in the
course — a **rule-based expert system** and **A\* search** — so that the
explanation the student sees *is* the algorithm's own trace.

## 2. System Architecture

```
Draw / Type ──► OCR (Gemini → Groq → Grok → pix2tex last-resort chain) ──► LaTeX
                                                   │
                                        LaTeX→text converter
                                        (brace-matching parser)
                                                   │
                     ┌─────────────────────────────┴──────────────┐
                     ▼                                            ▼
        Expert System (differentiation)              A* Search (equations)
                     │                                            │
                     └──────────────────┬─────────────────────────┘
                                        ▼
                        Step-by-step panel (Streamlit UI)
                        Final answer verified with SymPy
```

| Course concept | Where it is used |
|---|---|
| Expert systems (knowledge base + inference engine) | Differentiation rules and the engine that fires them |
| Informed search — A\* | Solving linear equations; the search path is the explanation |
| Heuristic design & admissibility | The equation-distance heuristic (Section 4.2) |
| Deep learning / Transformers | Handwriting recognition (Gemini vision, Groq as second cloud engine, Grok as third, pix2tex LaTeX-OCR offline last resort) |
| Symbolic computation | SymPy for parsing and answer verification only |

## 3. Handwriting Recognition

Recognition uses **Gemini Flash vision** (free tier) as the primary engine, because freehand math is outside what a typeset-trained model reads well, with **Groq** (free tier) as a second cloud engine, **Grok (xAI)** as a third, and **pix2tex (LaTeX-OCR)** as an offline last resort; an engine is skipped when it has no key, fails, times out, or returns text the solver cannot parse. pix2tex runs only when every cloud engine produced nothing at all — its readings are much weaker, so it never overrules a cloud reading. pix2tex is a pre-trained
encoder–decoder Transformer that maps an image of a formula to LaTeX.
Its output is converted to the solver's input syntax by a small
brace-matching parser that handles nested fractions, square roots,
braced exponents, and operators such as `\cdot`, `\times`, `\div`,
`\left/\right` and `\pi`.

Two engineering decisions matter for reliability:

- The OCR model is loaded lazily and is optional at runtime: if it is
  not installed, the drawing tab reports that, and typed input drives
  the identical solver.
- Because the model was trained mostly on printed formulas, handwriting
  accuracy is limited; this is measured honestly in Section 6.
- Recognition runs generate-and-test: the model reads several
  preprocessing variants of the image (tight crop, bolded strokes,
  upscaled), and a symbolic validator — the solver's own parser —
  selects the most plausible candidate (parseable, fewest distinct
  symbols). Only the winning candidate is offered for solving.
- Recognized output passes a plausibility gate before solving: if the
  parsed expression uses more than three distinct symbols, or cannot
  be parsed at all, the app flags the recognition as unreliable and
  asks the user to correct the text first. This catches the model's
  worst failure mode — hallucinating strings of unrelated letters
  from unclear strokes — instead of confidently solving nonsense.

## 4. The Solver Core

### 4.1 Differentiation — a rule-based expert system

The **knowledge base** contains the standard differentiation rules:
constant, constant-multiple, power, sum, product, quotient, chain, and
the rules for sin, cos, exp and log, plus implicit differentiation
(y treated as a function of x, so d/dx(y) = dy/dx).

The **inference engine** walks the expression tree top-down. At each
node it pattern-matches the node's form, fires the corresponding rule,
records one explanation step ("Chain rule: …"), and recurses into the
sub-expressions. Example — the implicit case d/dx(3y²):

1. Constant-multiple rule: pull out the constant 3.
2. Power rule on y² → 2y.
3. Chain rule: y is a function of x, multiply by dy/dx.
4. Result: **6y·dy/dx**.

### 4.2 Equation solving — A\* search

For equations, the solving process itself is modelled as a search
problem:

- **State:** the equation (left side, right side), kept expanded.
- **Actions (moves):** expand the brackets, subtract a term from both
  sides, or divide both sides by the x-coefficient. Each move costs 1.
- **Goal test:** the equation is exactly `x = c`.
- **Heuristic h:** counts remaining "defects" — an x-term on the wrong
  side (1), a constant on the x side (1), and an x-coefficient ≠ 1 (1).
  Crucially, the coefficient defect is counted **only when there is no
  wrong-side x-term**, because subtracting that term can fix the
  coefficient as a side effect (5x − 7 = 4x + 9 → x − 7 = 9). An
  earlier version of the heuristic counted all defects with a weight
  and overestimated (h = 4 for 5x − 7 = 3x + 9, whose true cost is 3);
  the current heuristic is **admissible**, so A\* returns the shortest
  sequence of moves — exactly the clean step-by-step solution shown to
  the student. Admissibility and optimality are verified by unit tests
  against a brute-force breadth-first search (Section 6).

Quadratic equations are handled by a factoring routine that emits the
textbook steps (standard form → factor → zero-product property →
roots), falling back to the quadratic-formula steps (with the
discriminant) when a quadratic does not factor. Note that x² + 1 = 0
returns the complex roots x = ±i, labelled as complex in the steps.

### 4.3 Beyond polynomials — a family of step generators

A dispatcher inspects the equation and routes it to a dedicated
step generator per family:

- **Polynomials of any degree:** factor over the rationals and solve
  each factor (linear factors directly, quadratic factors by the
  quadratic formula); unfactorable polynomials get numeric roots.
- **Rational equations:** multiply by the LCD, solve the resulting
  polynomial, and reject candidates that zero a denominator.
- **Radical equations:** isolate the square root, square both sides,
  solve, then check every candidate (squaring creates extraneous
  roots — e.g. √(x+3) = x−3 rejects x = 1 and keeps x = 6).
- **Exponential equations:** isolate the exponential term, take the
  natural logarithm of both sides — the step shows the actual
  intermediate equation (x·ln 2 = ln 8) — then solve for the exponent.
- **Logarithmic equations:** combine with the product law, then either
  rewrite in exponential form or equate the arguments when both sides
  share a base; the domain is checked at the end.
- **Trigonometric equations:** compute the reference angle with the
  inverse function, then apply the unit-circle symmetry rule for that
  function to list all solutions in [0, 2π).
- **Absolute-value equations:** split into the two sign cases.
- **Linear systems:** elimination, narrated step by step (2×2), or
  Gaussian elimination. Non-linear systems are rejected with a clear
  message.

Forms outside these patterns (e.g. sin(2x) = 1/2, mixed
polynomial–exponential equations) are solved symbolically or
numerically with the steps explicitly labelled "solver-assisted";
in all cases **every candidate answer is verified by substitution
into the original equation** before it is reported.

## 5. Implementation

- **Language & UI:** Python, Streamlit with a drawable canvas.
- **Core modules:** `solver.py` (expert system + A\* + quadratics),
  `ocr.py` (pix2tex bridge + LaTeX converter), `app.py` (UI).
- **Libraries:** SymPy — used for parsing, for verifying every final
  answer by substitution, and as a labelled fallback on non-standard
  forms; the displayed steps for all standard forms come from the
  project's own algorithms (Section 4). pix2tex (OCR).
- **Packaging:** `run.bat` creates a virtual environment and installs
  all dependencies on Windows in one click.

## 6. Testing and Results

The project ships with a unit-test suite (133 tests, all passing: 68 solver + 59 OCR + 6 keypad):

- **Differentiation:** 7 test cases (8 checks) compared symbolically
  against SymPy, including implicit differentiation, chain, product,
  a named quotient rule, exp and log.
- **Equations (A\* path):** linear equations with x on one or both
  sides, brackets, and fractional coefficients; two quadratics routed
  through the A\* entry point (factoring); and a clear-error case for
  unsupported degrees.
- **Heuristic admissibility:** for 10 hand-picked equations plus 150
  seeded random linear equations, h(start) is checked against the true
  optimum from brute-force BFS, and A\*'s returned path length is
  checked to equal that optimum (no overestimates, no suboptimal
  paths in 160 checks).
- **Error handling:** unsupported inputs produce clear messages,
  including non-linear systems ("only LINEAR systems are supported").
- **Universal solver:** tests per equation family — cubic factoring,
  quadratic formula, rational (including a case whose only candidate
  is extraneous), radical with extraneous-root rejection, exponential,
  logarithmic, trigonometric, absolute value, and a 2×2 linear system
  — plus content tests asserting that the exponential steps show the
  real ln intermediate, the log steps equate arguments, and the trig
  steps show the reference angle.
- **LaTeX converter & image pipeline:** nested fractions and
  `\cdot`/`\times`-style operator output from the OCR model;
  ink-cropping preprocessing; Gemini-first engine chain with pix2tex
  as last resort and structured failure reasons.
- **Audit regressions:** an independent code review found eight
  correctness/robustness problems (unsafe `eval` input, a log root
  accepted outside the real domain, 2×2 systems crashing, free symbols
  treated as functions, wrong radical steps, several absolute values,
  verification not applied on every path, LaTeX symbols silently
  dropped). A second review then found more (symbolic parameters
  wrongly rejected by the new verifier, interval solutions of
  absolute-value equations shown as two points, multi-symbol function
  arguments such as `\\sin xy`, one-letter function calls like `N(1)`,
  OCR status kept in shared globals, a retired default Gemini model).
  Each was fixed and has its own regression test.

**Handwriting recognition accuracy:** measured with `eval_ocr.py` on
the author's own handwriting samples (labels in `labels.csv`):
**[RESULT TO FILL IN after running `python eval_ocr.py eval/` — e.g.
N/10 read exactly]**. Where recognition fails, typed input produces
identical solving behaviour, so the demonstration never depends on OCR
luck.

## 7. Limitations

- Trigonometric solutions are reported in [0, 2π); systems are linear.
- Equations with no closed-form solution (e.g. x + eˣ = 2) are solved
  numerically, with the approximation verified by substitution.
- Differentiation: standard single-variable forms.
- OCR accuracy on handwriting is the weakest link: Gemini is far
  better than pix2tex (pre-trained mainly on printed formulas) but is
  an online service with a free-tier rate limit; pix2tex is the
  offline last resort.
- Input is allow-listed before `parse_expr` (which uses `eval`); this
  is adequate for a local demo but is not a sandbox for public hosting.
- Equations with more than three absolute values, or nested ones, are
  reported as unsupported.
- No integrals or limits yet.

## 8. Future Work

- Integrals and limits modules reusing the expert-system pattern
  (the rule base extends naturally).
- Fine-tuning the OCR model on handwriting data (e.g. CROHME).
- Quadratic formula steps for non-factorable quadratics.

## 9. Conclusion

The project shows that classical, symbolic AI — an expert system and
an admissible A\* search — can power a modern-looking smart-board
application whose explanations are not decoration: they are the
algorithms' own traces. Deep learning (the Transformer OCR) handles
perception; symbolic reasoning handles the mathematics, and because it
reasons, it can explain.

## References

- Russell, S. & Norvig, P. — *Artificial Intelligence: A Modern
  Approach* (expert systems; A\* and admissible heuristics).
- pix2tex / LaTeX-OCR — https://github.com/lukas-blecher/LaTeX-OCR
- SymPy documentation — https://docs.sympy.org
- Streamlit documentation — https://docs.streamlit.io
