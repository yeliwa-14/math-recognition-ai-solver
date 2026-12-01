# Math Recognition & Step-by-Step Solver

An AI course project inspired by smart-board math apps: handwrite a math
expression **with the mouse**, **upload a photo/screenshot of one**, or
type it — the app **recognizes** it, typesets it, and **"Explain with AI"**
produces the full step-by-step solution. Recognized text lands in the
typing box, so you can fix any misread before solving.

## The AI inside (course algorithms, used for real)

| Component | Technique | What it does |
|---|---|---|
| Differentiation engine | **Rule-based Expert System** | A knowledge base of calculus rules (power, product, chain, implicit…). An inference engine walks the expression tree, fires the matching rule at each node, and logs every firing as one explanation step. |
| Equation solver | **A\* Search** + dedicated step generators | Linear equations are solved by **A\* search** (state = the equation, actions = algebraic moves, goal = *x* isolated; the admissible heuristic is unit-tested against brute-force BFS, and **the A\* path is the step-by-step explanation**). Every other family has its own step generator — polynomials of any degree (factoring / quadratic formula), rational (LCD, extraneous-denominator check), radical (isolate, square, check), exponential & logarithmic (log laws, domain check), trigonometric (solutions in [0, 2π)), absolute value (case split), and linear systems (elimination). **Every candidate answer is verified by substitution into the original equation.** |
| Handwriting recognition | **Transformer OCR** (pix2tex / LaTeX-OCR) | Turns a board drawing into LaTeX, converted to the solver's input format. |
| Verification | SymPy | Parses expressions and checks every final answer. |

## Run it (Windows)

Double-click **`run.bat`** — first run creates a virtual environment and
installs everything (the OCR model is ~2 GB, install it the night before
the demo, not in the classroom). The app opens in your browser.

Manual run (any OS):

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows  (source .venv/bin/activate on Linux/macOS)
pip install -r requirements.txt -r requirements-ocr.txt
streamlit run app.py
```

Without the OCR package the app still works fully with typed input —
the drawing tab simply tells you the model is not installed.

## Demo flow (2 minutes)

1. **Differentiate** mode → draw (or type) `3y^2` → *Recognize* →
   **Explain with AI** → steps end with the implicit-differentiation
   answer **6y·dy/dx**.
2. Type `sin(x^2)` → chain-rule steps → `2x·cos(x^2)`.
3. **Solve an equation** mode → `2x + 3 = 11` → A\* finds:
   subtract 3 from both sides → divide by 2 → **x = 4**.
4. Try `5x − 7 = 3x + 9` → x appears on both sides → **x = 8**.
5. Quadratic: `x^2 − 4 = 0` → factoring steps → **x = ±2**.
   Note: `x^2 + 1 = 0` has no real roots — the solver returns the
   complex roots **x = ±i** and says so in the steps.

## Tests

```bash
python -m unittest discover -s tests -v
```

51 tests: differentiation vs SymPy (including the implicit case and a
named quotient rule), A\* solutions, heuristic admissibility and path
optimality against brute-force BFS on 10 hand-picked equations plus
150 randomized ones, and the universal solver — cubic factoring,
quadratic formula, rational equations (including an extraneous-only
case), radical equations with extraneous-root rejection, exponential,
logarithmic, trigonometric, absolute-value, and a 2×2 system — plus
the LaTeX converter (nested fractions, `\cdot`, `\times`…) — plus the
image pipeline (ink-cropping preprocessing; canvas arrays, PIL images
and uploaded file bytes all accepted, graceful failure without the
model).

## Files

- `app.py` — Streamlit UI (drawing board, modes, steps panel)
- `solver.py` — expert system + A\* solver (the core; unit-tested)
- `ocr.py` — pix2tex bridge + LaTeX→text converter
- `tests/` — unit tests (solver + OCR converter)
- `PLAN.md` — architecture and algorithm mapping
- `DEMO.md` — live-presentation script and expected questions
- `REPORT.md` — the written project report
