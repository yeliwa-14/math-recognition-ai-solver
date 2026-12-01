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
| Handwriting recognition | **Vision LLM (Gemini Flash)** + **Transformer OCR** fallback (pix2tex) | Turns a board drawing into LaTeX, converted to the solver's input format. |
| Verification | SymPy | Parses expressions and checks every final answer. |

## Run it (Windows)

Double-click **`run.bat`** — first run creates a virtual environment and
installs the dependencies, then the app opens in your browser. The
offline OCR model (pix2tex, ~2 GB) is optional: run **`install-ocr.bat`**
the night before the demo, not in the classroom.

Manual run (any OS):

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows  (source .venv/bin/activate on Linux/macOS)
pip install -r requirements.txt            # add -r requirements-ocr.txt for the offline model
streamlit run app.py
```

### Enabling handwriting recognition

Get a free key from Google AI Studio, then either set the environment
variable `GEMINI_API_KEY`, or create `.streamlit/secrets.toml` with
`GEMINI_API_KEY = "your-key"` (that folder is git-ignored — never commit
the key). Optional `GEMINI_MODEL` overrides the model name. Without a key
the app falls back to local pix2tex.

Copy `secrets.example.toml` to `.streamlit/secrets.toml` as a template.

Without any OCR engine the app still works fully with typed input —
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

93 tests (55 solver + 38 OCR): differentiation vs SymPy (including the implicit case and a
named quotient rule), A\* solutions, heuristic admissibility and path
optimality against brute-force BFS on 10 hand-picked equations plus
150 randomized ones, and the universal solver — cubic factoring,
quadratic formula, rational equations (including an extraneous-only
case), radical equations with extraneous-root rejection, exponential,
logarithmic, trigonometric, absolute-value, and a 2×2 system — plus
the LaTeX converter (nested fractions, `\cdot`, `\times`…) — plus the
image pipeline (ink-cropping preprocessing; canvas arrays, PIL images
and uploaded file bytes all accepted, Gemini-first engine with pix2tex
fallback, structured failure reasons) — plus one regression test per
issue found in the code audit (input allow-list, real-domain log check,
systems, constants in differentiation, radical steps, several |abs|,
unified verification, LaTeX `\\pm` / `\\neq` / `\\sin 2x`).

## Files

- `app.py` — Streamlit UI (drawing board, modes, steps panel)
- `solver.py` — expert system + A\* solver (the core; unit-tested)
- `ocr.py` — Gemini-first / pix2tex-fallback OCR bridge + LaTeX→text converter
- `eval_ocr.py` — measures real handwriting accuracy on your own images
- `tests/` — unit tests (solver + OCR converter)
- `PLAN.md` — architecture and algorithm mapping
- `DEMO.md` — live-presentation script and expected questions
- `REPORT.md` — the written project report

## Security note

User text is validated by an allow-list (digits, letters, `+ - * / ^ ( ) | !`,
known math functions only) before it reaches SymPy's `parse_expr`, which
uses `eval` internally. That is enough for a local demo; it is not a
sandbox, so do not expose the app to untrusted users on the internet
without a stricter parser.
