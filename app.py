"""
Math Recognition & Step-by-Step Solver — Streamlit UI
=====================================================
Draw a math expression (or type it), the app recognizes/typesets it,
and "Explain with AI" shows the full step-by-step solution produced by:
  * a rule-based EXPERT SYSTEM (differentiation), or
  * an A* SEARCH (equation solving).
"""

import numpy as np
import sympy as sp
import streamlit as st
from streamlit_drawable_canvas import st_canvas

from solver import differentiate_steps, solve_any, parse
from ocr import (recognize_image, recognition_warnings,
                 strip_derivative_prefix)

st.set_page_config(page_title="Math Recognition — AI Solver", page_icon="✍️",
                   layout="centered")

st.title("✍️ Math Recognition")
st.caption("Handwrite a math expression → the AI recognizes it → "
           "solve it step by step.")

mode = st.sidebar.radio(
    "What do you want to do?",
    ["Differentiate  d/dx", "Solve an equation"],
)
st.sidebar.markdown("---")
st.sidebar.markdown(
    "**How it works**\n"
    "- Input: draw with the mouse, upload an image, or type — a "
    "Transformer OCR (pix2tex) reads handwriting and photos.\n"
    "- Differentiation: a rule-based **expert system** fires calculus "
    "rules and logs each one as a step.\n"
    "- Equations: linear ones are solved by an **A\\* search** whose "
    "path *is* the explanation; every other family (polynomials, "
    "rational, radical, exp, log, trig, abs, systems) has its own "
    "step generator, and answers are verified by substitution."
)

if "expr_input" not in st.session_state:
    st.session_state["expr_input"] = "3*y^2"


def _recognize(source, blank=False):
    """Shared recognize flow for the drawing board and image uploads."""
    if blank:
        st.warning("Nothing to recognize yet — draw or upload an "
                   "equation first.")
        return
    text = recognize_image(source)
    if text:
        if mode.startswith("Differentiate"):
            text = strip_derivative_prefix(text)
        st.session_state["expr_input"] = text
        problems = recognition_warnings(text)
        if problems:
            st.warning(
                "⚠️ Recognized — but this looks unreliable: "
                + "; ".join(problems)
                + ". The model probably misread the handwriting — "
                  "please check and fix the text in the 'Type it' tab "
                  "before solving.")
        else:
            st.success(f"Recognized: `{text}` — you can edit it in the "
                       "'Type it' tab before solving.")
    else:
        st.warning(
            "The handwriting model (pix2tex) is not installed in this "
            "environment yet — type the expression in the 'Type it' "
            "tab, or install it with `pip install pix2tex`."
        )


tab_draw, tab_upload, tab_type = st.tabs(
    ["✍️ Draw it", "🖼️ Upload an image", "⌨️ Type it"])

expression = ""

with tab_draw:
    st.write("Draw the expression with the mouse on the board:")
    if mode.startswith("Differentiate"):
        st.caption("Tip: draw only the expression (e.g. 3y²) — in "
                   "Differentiate mode you do not need to write d/dx, "
                   "it is already implied.")
    canvas = st_canvas(
        fill_color="rgba(0,0,0,0)",
        stroke_width=7,
        stroke_color="#000000",
        background_color="#FFFFFF",
        height=220,
        width=700,
        drawing_mode="freedraw",
        return_image_data=True,
        key="board",
    )
    if st.button("🔍 Recognize drawing"):
        data = canvas.image_data
        blank = data is None or not bool((data[..., :3] < 200).any())
        _recognize(data, blank=blank)

with tab_upload:
    st.write("Upload a photo or screenshot of an equation:")
    uploaded = st.file_uploader(
        "Equation image", type=["png", "jpg", "jpeg", "bmp", "webp"],
        label_visibility="collapsed")
    if uploaded is not None:
        st.image(uploaded, caption="Uploaded equation", width=420)
        if st.button("🔍 Recognize image"):
            _recognize(uploaded.getvalue())

with tab_type:
    expression = st.text_input(
        "Expression" + (" (use = for the equation; separate a system "
                         "with ; )" if mode.startswith("Solve") else ""),
        key="expr_input",
        help="Examples: 3*y^2 · sin(x^2) · (x^2+1)^3 · 2*x + 3 = 11",
    )

if expression:
    try:
        if "=" in expression:
            lhs, rhs = expression.split("=", 1)
            pretty = f"{sp.latex(parse(lhs))} = {sp.latex(parse(rhs))}"
        else:
            pretty = sp.latex(parse(expression))
        st.markdown("**Recognized expression:**")
        st.latex(pretty)
    except Exception:
        st.info("Keep typing… the expression will be typeset when it parses.")
    if st.button("✨ Explain with AI", type="primary"):
        if mode.startswith("Differentiate") and "=" in expression:
            st.warning("This is an equation — switch to "
                       "'Solve an equation' mode.")
        elif mode.startswith("Solve") and "=" not in expression:
            st.warning("This is an expression, not an equation — "
                       "switch to 'Differentiate' mode, or add '='.")
        else:
            try:
                if mode.startswith("Differentiate"):
                    steps, result = differentiate_steps(expression, var="x")
                    st.markdown(f"### Solved: derivative of {expression}")
                    for i, s in enumerate(steps, 1):
                        st.markdown(f"**Step {i}.** {s}")
                    st.success(f"Final answer:  d/dx = {result}")
                    st.latex(rf"\frac{{d}}{{dx}}\left({pretty}\right) = {sp.latex(result)}")
                else:
                    steps, sol = solve_any(expression)
                    st.markdown(f"### Solved: {expression}")
                    for i, s in enumerate(steps, 1):
                        st.markdown(f"**Step {i}.** {s}")
                    if isinstance(sol, dict) and sol:
                        st.success("Final answer:  " + ", ".join(
                            f"{k} = {v}" for k, v in sol.items()))
                    elif sol:
                        st.success(f"Final answer:  x = {', '.join(str(s) for s in sol)}")
                    else:
                        st.info(steps[-1])
            except Exception as e:
                st.error(f"Could not solve this one yet: {e}")
