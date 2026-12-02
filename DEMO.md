# Live Demo Script — Math Recognition & Step-by-Step Solver

## Before you leave home (the night before — updated for v9, 2 Dec 2026)
- [ ] The app is already on GitHub main as v9 (Groq-first, Grok removed,
      128/128 tests) and was verified live in the Codespace. To (re)start
      it from any Codespace, run one command in the terminal:
      `./start.sh` — it installs the light libraries, installs pix2tex
      automatically if missing (~2 GB, first run only; if the download
      fails it still starts the app with a warning), frees port 8501,
      and starts the app on http://localhost:8501.
      (On a Windows laptop instead: `run.bat` + `install-ocr.bat`.)
- [ ] Keys are already saved as Codespaces secrets (`GROQ_API_KEY`,
      `GEMINI_API_KEY`) — do not re-enter them. Just check the sidebar
      panel shows **Groq (key set)** and the order
      **Groq → Gemini → pix2tex**.
- [ ] Gemini's free daily quota ran out today (429) but resets tomorrow
      morning (3 Dec, presentation day). It does not matter for the
      demo: **Groq is the primary engine now**, so recognition works
      even if Gemini is still rate-limited.
- [ ] Open the app and solve the three demo examples below once, so the
      model and the app are warm.
- [ ] Keep this fallback ready: if handwriting recognition misreads,
      smile and type the expression — the solver (the actual AI of the
      project) is identical either way.
- [ ] Still open: the OCR accuracy number in REPORT.md §6
      (`[RESULT TO FILL IN]`) — send the 10 handwritten photos
      (see `eval/README.md`) and run `python eval_ocr.py eval/`
      from the Codespace to fill it in before the presentation.

## The 2-minute flow

**Opening line:** "This app copies what smart boards do: you handwrite a
math problem, the AI reads it, and then explains the solution step by
step. The interesting part is *how* it explains — it uses two classic AI
techniques from our course."

1. **Recognition** — Mode: *Differentiate*. Draw `3y²` with the mouse
   on the board → Recognize → the expression appears typeset.
   (Backup input: the **Upload an image** tab takes a photo/screenshot
   of an equation through the same OCR.)
   *Say:* "A vision model (Groq) converts the handwriting to LaTeX —
   with Gemini as the free cloud fallback behind it, and an offline
   Transformer OCR (LaTeX-OCR) that runs only if the cloud engines
   produce nothing at all."
2. **Explain with AI** → the steps appear.
   *Say:* "Differentiation is done by a **rule-based expert system**: a
   knowledge base of calculus rules and an inference engine that walks
   the expression tree. Every rule that fires becomes one step — here:
   constant-multiple, power rule, then the chain rule because y is a
   function of x. Final answer: **6y·dy/dx** — implicit differentiation."
3. **Second example** — type `sin(x²)` → chain-rule steps → `2x·cos(x²)`.
   (Or build it on the scientific keypad under the typing box — the
   keypad and the physical keyboard edit the same box.)
4. **Equations** — Mode: *Solve an equation*, type `2x + 3 = 11`.
   *Say:* "Solving is an **A\* search**. The state is the equation
   itself, the actions are algebraic moves applied to both sides, and
   the goal is x isolated. The heuristic counts how far the equation is
   from solved form. The path A\* finds *is* the explanation:
   subtract 3, divide by 2, x = 4."
5. **Harder one** — `5x − 7 = 3x + 9` → x on both sides → x = 8.
   *Say:* "Same search, more moves — the heuristic keeps it on the
   shortest path."
6. **Any equation type** — type `sqrt(x + 3) = x - 3`.
   *Say:* "The solver is not just linear: each equation family —
   polynomials of any degree, rational, radical, exponential, log,
   trig, absolute value, even systems — has its own step generator,
   and every answer is checked by substitution. Watch it reject
   x = 1 as an extraneous root and keep x = 6."

## Questions the doctor may ask (short answers)

- **Why A\* and not BFS?** BFS finds the fewest moves but explores
  blindly. A\* uses the heuristic (x-terms on the wrong side, extra
  x-terms, coefficient ≠ 1, constants on the x side) to head straight
  to the goal — far fewer states expanded, and the path is still
  optimal because each move costs 1 and the heuristic never
  overestimates the remaining moves.
- **Is your heuristic admissible?** Yes — and it is unit-tested against
  brute-force BFS (tests/test_solver.py). It counts three defects:
  an x-term on the wrong side, a constant on the x side, and an
  x-coefficient ≠ 1. Each defect needs at least one dedicated move,
  with one exception: subtracting the wrong-side x-term can fix the
  coefficient as a side effect (5x − 7 = 4x + 9 → x − 7 = 9), so the
  coefficient penalty is only counted when there is no wrong-side
  x-term. An earlier version weighted the wrong-side term ×2 and
  overestimated (h = 4 for 5x − 7 = 3x + 9, true cost 3); the current
  version never overestimates on linear equations, so A\* returns the
  shortest solution — the fewest, cleanest steps to show a student.
- **How does the expert system pick a rule?** The engine pattern-matches
  the top node of the expression tree (Add → sum rule, Mul → product or
  constant-multiple, Pow → power/chain, function → chain), applies it,
  and recurses on the children — forward chaining over the tree.
- **Where is the learning part?** The recognizer is a trained
  vision Transformer model (Groq primary, Gemini as fallback, pix2tex
  as an offline last resort) — deep learning.
  The solvers are *symbolic* AI: they don't learn, they reason — which
  is why their steps are explainable, unlike a neural net.
- **What if the OCR misreads my handwriting?** Three defences: the
  offline model reads several preprocessed variants of the drawing and a
  symbolic validator picks the most plausible reading
  (generate-and-test); the
  recognized text always lands in the type box so I can correct it
  before solving, and a plausibility gate flags recognitions that use
  more than three different symbols — a misread invents extra letters,
  a real school expression doesn't — so the app warns instead of
  confidently solving nonsense. There is also a "Try another engine"
  button that re-reads the same drawing with the next engine in the
  chain (Groq → Gemini → pix2tex) without drawing it again.
- **Can it differentiate with respect to other variables?** Yes —
  x, y or t can be picked in the sidebar, and if the expression
  clearly uses a different single variable (like 3t²) the app
  differentiates with respect to it and says so on screen.
- **Does it solve every equation?** Every standard family: polynomials
  of any degree, rational, radical, exponential, logarithmic,
  trigonometric, absolute-value, and linear systems — each with its
  own step generator and substitution checks. The honest boundary:
  equations with no closed-form solution (like x + eˣ = 2) get a
  verified numeric answer instead of symbolic steps.
- **Why SymPy?** It parses expressions and verifies every final
  answer by substitution. The logic shown to the student — rules
  fired, A\* moves, factoring, the ln step in exponentials, the
  reference angle in trig — is this project's own code for every
  standard form. Only non-standard forms are solver-assisted, and
  the app's steps say so when that happens.
- **Why is A\* used only for linear equations?** Because that is
  where search is the right tool: the state space of algebraic
  moves on a linear equation is small, the heuristic is provably
  admissible, and the optimal path *is* the cleanest explanation.
  Other families have direct algorithmic methods — factoring, the
  quadratic formula, log laws, reference angles — that produce
  better textbook steps than a search would.
- **What does "solver-assisted" mean?** A form outside the
  step-by-step patterns (like sin(2x) = 1/2) is solved symbolically
  by SymPy and verified by substitution, and the app labels it
  honestly instead of dressing up a library call as our own steps.
  The core of the project — the expert system, the A\* solver, and
  the pattern-based generators — is all hand-written.
