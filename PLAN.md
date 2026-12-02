# Math Recognition & Step-by-Step Solver — AI Course Project

Inspired by the classroom video: handwrite a math expression on a board,
the app recognizes it, typesets it, and an "Explain with AI" button shows
the full step-by-step solution.

## Architecture

1. **Recognition (input)**
   - Draw on a canvas (Streamlit drawable canvas) or upload an image.
   - Handwritten-math OCR: Gemini Flash vision -> LaTeX (primary);
     LaTeX-OCR (pix2tex, Transformer) as the offline fallback.
   - Fallback: type the expression directly (demo never breaks).

2. **Solver core (`solver.py`) — DONE, tested**
   - **Rule-based Expert System for differentiation**
     Knowledge base of rules (constant, power, sum, product, quotient,
     chain, constant-multiple, implicit) + recursive inference engine that
     walks the expression tree and logs each rule firing as a step.
     Supports implicit differentiation (d/dx 3y^2 = 6y dy/dx — the video
     example) and verifies results against SymPy.
   - **A\* Search for equation solving**
     State = equation (lhs, rhs). Actions = algebraic moves on both sides.
     Goal = x isolated. Heuristic = wrong-side x-terms + extra x-terms +
     coefficient/constant penalties. The A* path is the explanation.
   - SymPy: parsing, safe arithmetic, answer verification only.

3. **Presentation**
   - Steps rendered in order with the rule/move name for each step,
     final answer highlighted — mirroring the video's "Solved" panel.

## College-algorithm mapping (for the report)

| Course topic | Where it lives in the project |
|---|---|
| Expert systems / rule-based inference | Differentiation engine |
| State-space search + A* + heuristic design | Equation solver |
| Search path as explanation | Step-by-step output |
| Deep learning (Transformer OCR) | Handwriting recognition |
| (Optional) Hill climbing / GA | Numeric root-finding fallback |

## Status

- [x] Solver core: expert-system differentiation (incl. implicit)
- [x] Solver core: A* linear-equation solver — admissible heuristic,
      unit-tested for optimality against brute-force BFS
- [x] Quadratic equations via factoring steps (x² − 4 = 0 → x = ±2);
      higher degrees raise a clear, friendly error from the A* itself
- [x] Universal solver (solve_any): polynomials of any degree,
      rational, radical, exponential, logarithmic, trigonometric,
      absolute-value equations and linear systems — each with its own
      step generator and substitution verification
- [x] Tests: tests/test_solver.py — 13 tests (differentiation vs SymPy,
      A* solutions, admissibility/optimality battery, error handling)
- [x] LaTeX -> internal expression bridge (brace-matching parser,
      handles nested fractions)
- [x] Streamlit UI: canvas + expression display + steps panel
- [x] OCR: Gemini vision (primary) + pix2tex (offline fallback) +
      typed-input fallback; structured failure reasons
- [x] Code-audit fixes F-01..F-11 with regression tests (119 tests; second-review items N-01..N-07 addressed; Grok engine + UI polish added)
- [ ] Integrals + limits modules (same expert-system pattern)
- [ ] Report + presentation

## Project facts (answered)

- Solo project (Youssef alone).
- Deadline: ~3 December 2026 (two days after 1 December 2026).
- Deliverables: live presentation + GitHub repository.
