# Math Recognition & Step-by-Step Solver

An AI course project inspired by smart-board math apps: handwrite a math
expression **with the mouse**, **upload a photo/screenshot of one**, or
type it — the app **recognizes** it, typesets it, and **"Explain with AI"**
produces the full step-by-step solution. Recognized text lands in the
typing box, so you can fix any misread before solving. The interface
adds a large drawing board, a scientific on-screen keypad that works
together with the physical keyboard, a "try another engine" button
that re-reads the same drawing with the next OCR engine, and a
sidebar history of solved problems.

## The AI inside (course algorithms, used for real)

| Component | Technique | What it does |
|---|---|---|
| Differentiation engine | **Rule-based Expert System** | A knowledge base of calculus rules (power, product, chain, implicit…). An inference engine walks the expression tree, fires the matching rule at each node, and logs every firing as one explanation step. |
| Equation solver | **A\* Search** + dedicated step generators | Linear equations are solved by **A\* search** (state = the equation, actions = algebraic moves, goal = *x* isolated; the admissible heuristic is unit-tested against brute-force BFS, and **the A\* path is the step-by-step explanation**). Every other family has its own step generator — polynomials of any degree (factoring / quadratic formula), rational (LCD, extraneous-denominator check), radical (isolate, square, check), exponential & logarithmic (log laws, domain check), trigonometric (solutions in [0, 2π)), absolute value (case split), and linear systems (elimination). **Every candidate answer is verified by substitution into the original equation.** |
| Handwriting recognition | **Vision LLMs (Groq primary, Gemini fallback)** + **Transformer OCR** last resort (pix2tex) | Turns a board drawing into LaTeX, converted to the solver's input format. |
| Verification | SymPy | Parses expressions and checks every final answer. |

## Run it (Windows)

Double-click **`run.bat`** — first run creates a virtual environment and
installs the dependencies, then the app opens in your browser. The
offline OCR model (pix2tex, ~2 GB) is optional: run **`install-ocr.bat`**
the night before the demo, not in the classroom.

## Run it (Linux / macOS / GitHub Codespaces)

```bash
./start.sh
```

One command: installs everything that is missing — the light
dependencies and the offline OCR model (pix2tex, ~2 GB, one-time
download) — warns if no handwriting API key is configured, frees
port 8501, and launches the app on http://localhost:8501.

Manual run (any OS):

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows  (source .venv/bin/activate on Linux/macOS)
pip install -r requirements.txt            # add -r requirements-ocr.txt for the offline model
streamlit run app.py
```

### Enabling handwriting recognition

Engines are tried in this order; the next one is used when an engine has
no key, fails, times out, or returns something the solver cannot parse:

1. **Groq** — free key from console.groq.com (free tier, no card) →
   `GROQ_API_KEY`.
2. **Gemini** — free key from Google AI Studio → `GEMINI_API_KEY`.
3. **pix2tex** — offline, no key (`install-ocr.bat`, ~2 GB). Last
   resort only: it runs when every cloud engine produced nothing at
   all, and never overrules a cloud reading.

Give the keys as environment variables (in **GitHub Codespaces**: Settings →
Secrets → Codespaces, then restart the codespace) or in
`.streamlit/secrets.toml` (copy `secrets.example.toml`; only `secrets.toml`
is git-ignored — never commit a key). Optional `GEMINI_MODEL` / `GROQ_MODEL`
(one name, or a comma-separated list tried in order) override
the defaults (`gemini-3.8-flash` → `gemini-3.7-flash`; Groq:
`qwen/qwen3.8-27b`; `gemini-2.5-flash` was
retired on 2026-12-01). Model names
change often — check the providers' model pages before the demo.
`OCR_TIMEOUT` (seconds, default 25) limits how long one cloud call may
take. The sidebar's "Handwriting engines" panel shows which engines are
configured.

Colours and server settings live in `.streamlit/config.toml` (committed).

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

128 tests (68 solver + 54 OCR + 6 keypad): differentiation vs SymPy (including the implicit case and a
named quotient rule), A\* solutions, heuristic admissibility and path
optimality against brute-force BFS on 10 hand-picked equations plus
150 randomized ones, and the universal solver — cubic factoring,
quadratic formula, rational equations (including an extraneous-only
case), radical equations with extraneous-root rejection, exponential,
logarithmic, trigonometric, absolute-value, and a 2×2 system — plus
the LaTeX converter (nested fractions, `\cdot`, `\times`…) — plus the
image pipeline (ink-cropping preprocessing; canvas arrays, PIL images
and uploaded file bytes all accepted, Groq-first engine chain with
Gemini fallback and pix2tex as last resort only, structured failure reasons) — plus one regression test per
issue found in the code audit (input allow-list, real-domain log check,
systems, constants in differentiation, radical steps, several |abs|,
unified verification, LaTeX `\\pm` / `\\neq` / `\\sin 2x`).

## Files

- `app.py` — Streamlit UI (drawing board, modes, steps panel)
- `start.sh` — one-command launcher for Linux/macOS/Codespaces (Windows: `run.bat`)
- `solver.py` — expert system + A\* solver (the core; unit-tested)
- `ocr.py` — Groq-first / Gemini-fallback OCR bridge (pix2tex last resort) + LaTeX→text converter
- `eval_ocr.py` + `eval/` — measures real handwriting accuracy on your own images (see `eval/README.md`)
- `tests/` — unit tests (solver + OCR converter)
- `PLAN.md` — architecture and algorithm mapping
- `DEMO.md` — live-presentation script and expected questions
- `REPORT.md` — the written project report

## Security note

User text is validated by an allow-list (digits, letters, `+ - * / ^ ( ) | !`;
every called name must be a known math function or a plain one-letter symbol,
so `N(1)`, `S(1)`, `__import__(...)` are rejected) before it reaches SymPy's `parse_expr`, which
uses `eval` internally. That is enough for a local demo; it is not a
sandbox, so do not expose the app to untrusted users on the internet
without a stricter parser.
