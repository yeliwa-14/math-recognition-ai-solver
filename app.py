"""
Math Recognition & Step-by-Step Solver — Streamlit UI
=====================================================
Draw a math expression (or type / upload it), the app recognizes and
typesets it, and "Explain with AI" shows the full step-by-step solution
produced by:
  * a rule-based EXPERT SYSTEM (differentiation), or
  * an A* SEARCH (equation solving).

Handwriting is read by Gemini first, then Groq, then Grok; the
offline pix2tex model runs only if every cloud engine produced
nothing at all.
"""

import hashlib
import os

import sympy as sp
import streamlit as st
from streamlit_drawable_canvas import st_canvas

from solver import (differentiate_steps, solve_any, parse,
                    format_solution_set, pretty_text, result_latex)
from ocr import (recognize, recognition_warnings, strip_derivative_prefix,
                 available_engines)
from keypad import KEY_ROWS, apply_key

st.set_page_config(page_title="Math Recognition — AI Solver", page_icon="✍️",
                   layout="wide")

# ---- small visual polish (theme colours live in .streamlit/config.toml)
st.markdown(
    """
    <style>
    .block-container {padding-top: 2.2rem; max-width: 1180px;}
    .stButton > button {border-radius: 10px; font-weight: 600;}
    [data-testid="stCanvasContainer"], iframe[title*="canvas"] {
        border-radius: 12px;}
    h1 {letter-spacing: -0.5px;}
    </style>
    """,
    unsafe_allow_html=True,
)

# ---- API keys / model names: environment variables first (Codespaces or
#      server secrets), then .streamlit/secrets.toml
for _name in ("GEMINI_API_KEY", "GEMINI_MODEL", "GROQ_API_KEY",
              "GROQ_MODEL", "XAI_API_KEY", "XAI_MODEL", "OCR_TIMEOUT"):
    if not os.environ.get(_name):
        try:
            os.environ[_name] = str(st.secrets[_name])
        except Exception:
            pass

st.title("✍️ Math Recognition")
st.caption("Handwrite a math expression → the AI recognizes it → "
           "solve it step by step.")

# ------------------------------------------------------------ sidebar
mode = st.sidebar.radio(
    "What do you want to do?",
    ["Differentiate  d/dx", "Solve an equation"],
    key="mode_radio",
)
DIFF = mode.startswith("Differentiate")

var, implicit = "x", True
if DIFF:
    var = st.sidebar.selectbox("Differentiate with respect to",
                               ["x", "y", "t"])
    implicit = st.sidebar.checkbox(
        "Treat y as a function of x (implicit differentiation)",
        value=True, disabled=(var != "x"),
        help="On: d/dx(y³) = 3y²·dy/dx.  Off: y is an ordinary symbol.")

with st.sidebar.expander("Handwriting engines", expanded=False):
    eng = available_engines()
    st.markdown(
        f"{'🟢' if eng['gemini'] else '⚪'} **Gemini** "
        f"{'(key set)' if eng['gemini'] else '(no GEMINI_API_KEY)'}\n\n"
        f"{'🟢' if eng['groq'] else '⚪'} **Groq** "
        f"{'(key set)' if eng['groq'] else '(no GROQ_API_KEY)'}\n\n"
        f"{'🟢' if eng['grok'] else '⚪'} **Grok** "
        f"{'(key set)' if eng['grok'] else '(no XAI_API_KEY)'}\n\n"
        f"{'🟢' if eng['pix2tex'] else '⚪'} **pix2tex** "
        f"{'(offline, installed)' if eng['pix2tex'] else '(not installed)'}"
    )
    st.caption("Order: Gemini → Groq → Grok → pix2tex. The next engine "
               "is used when one is missing, fails, times out, or "
               "returns something that cannot be parsed — except "
               "pix2tex, which runs only when every cloud engine "
               "produced nothing at all.")

st.sidebar.markdown("---")
st.sidebar.markdown(
    "**How it works**\n"
    "- Input: draw with the mouse, upload an image, or type — a "
    "vision model (Gemini, then Groq, then Grok) reads handwriting, "
    "with an offline Transformer OCR (pix2tex) kept as a last resort "
    "that runs only if every cloud engine produced nothing.\n"
    "- Differentiation: a rule-based **expert system** fires calculus "
    "rules and logs each one as a step.\n"
    "- Equations: linear ones are solved by an **A\\* search** whose "
    "path *is* the explanation; every other family (polynomials, "
    "rational, radical, exp, log, trig, abs, systems) has its own "
    "step generator, and answers are verified by substitution."
)

_history = st.session_state.get("history", [])
if _history:
    st.sidebar.markdown("---")
    st.sidebar.markdown("**History** — click to reload a problem")
    for _i, _h in enumerate(_history):
        def _reload(h=_h):
            st.session_state["expr_input"] = h["expr"]
            st.session_state["mode_radio"] = h["mode"]
        st.sidebar.button(f"↩ {_h['expr']}", key=f"hist_{_i}",
                          on_click=_reload)

if "expr_input" not in st.session_state:
    st.session_state["expr_input"] = "3*y^2"
st.session_state.setdefault("ocr_cache", {})

ENGINE_NAMES = {"gemini": "Gemini", "groq": "Groq", "grok": "Grok",
                "pix2tex": "pix2tex"}


def _recognize(source, blank=False, engines=None):
    """Shared recognize flow for the drawing board and image uploads.
    `engines` restricts the OCR chain — the "try another engine"
    button re-reads the same image with a single other engine."""
    if blank:
        st.warning("Nothing to recognize yet — draw or upload an "
                   "equation first.")
        return
    raw = source.tobytes() if hasattr(source, "tobytes") else bytes(source)
    digest = hashlib.sha1(raw).hexdigest()
    key = digest + "|" + (",".join(engines) if engines else "all")
    res = st.session_state["ocr_cache"].get(key)  # same image: no new API call
    if res is None:
        with st.spinner("Reading your handwriting…"):
            res = recognize(source, engines=engines)
        if res.text:  # never cache failures (they may be a bad network)
            st.session_state["ocr_cache"][key] = res
    if engines is None:
        # a fresh full read: remember the image, restart the engine cycle
        st.session_state["last_image"] = source
        st.session_state["tried_engines"] = (
            [res.engine] if res.engine else [])
    elif res.engine and res.engine not in st.session_state.get(
            "tried_engines", []):
        st.session_state.setdefault("tried_engines", []).append(res.engine)
    text = res.text
    if text:
        if DIFF:
            text = strip_derivative_prefix(text)
        st.session_state["expr_input"] = text
        problems = recognition_warnings(text)
        if res.dropped:
            problems.append("symbols the solver does not understand were "
                            "ignored (" + ", ".join(
                                "\\" + n for n in res.dropped) + ")")
        if res.doubtful and not problems:
            problems.append("no engine produced a clean reading")
        if problems:
            st.warning(
                "⚠️ Recognized — but this looks unreliable: "
                + "; ".join(problems)
                + ". The model probably misread the handwriting — "
                  "please check and fix the text in the box below "
                  "before solving.")
        else:
            st.success(f"Recognized ({ENGINE_NAMES.get(res.engine, 'OCR')}): "
                       f"`{text}` — you can edit it below before solving.")
    else:
        why = res.error
        if why == "no_engine":
            msg = ("No handwriting engine is available. Set GEMINI_API_KEY, "
                   "GROQ_API_KEY and/or XAI_API_KEY (environment variable "
                   "or .streamlit/secrets.toml), or install the local "
                   "model with `pip install pix2tex`.")
        elif why == "cloud_failed_no_fallback":
            detail = "; ".join(
                e for e in (res.gemini_error, res.groq_error,
                            res.grok_error) if e)
            if engines is not None:
                # single-engine re-read: pix2tex was not consulted
                # because the user asked for THIS engine, not because
                # it is missing — say so.
                msg = f"That engine could not read the image ({detail})."
            else:
                msg = (f"The online engines could not read the image "
                       f"({detail}) and the local pix2tex model is not "
                       "installed.")
        elif why == "model_error":
            msg = ("The local pix2tex model is installed but failed to "
                   "load or run — check the terminal for details.")
        elif why == "image_error":
            msg = "The image could not be read — try another file."
        else:
            msg = ("The model could not read this drawing — draw larger "
                   "and thicker, or type the expression.")
        st.warning(msg + " Meanwhile you can type it in the box below.")


# ------------------------------------------------------------ input
tab_draw, tab_upload = st.tabs(["✍️ Draw it", "🖼️ Upload an image"])

with tab_draw:
    st.write("Draw the expression with the mouse on the board:")
    if DIFF:
        st.caption("Tip: draw only the expression (e.g. 3y²) — you do not "
                   "need to write d/dx, it is already implied.")
    canvas = st_canvas(
        fill_color="rgba(0,0,0,0)",
        stroke_width=8,
        stroke_color="#000000",
        background_color="#FFFFFF",
        height=500,
        width=1200,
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

# "Try another engine": re-read the last image with the next engine
# that has not read it yet — no need to draw the equation again.
if st.session_state.get("last_image") is not None:
    _eng_now = available_engines()
    _remaining = [e for e in ("gemini", "groq", "grok", "pix2tex")
                  if _eng_now.get(e)
                  and e not in st.session_state.get("tried_engines", [])]
    if _remaining:
        _next = _remaining[0]
        if st.button("🔁 Try another engine — read it with "
                     f"{ENGINE_NAMES[_next]}"):
            _recognize(st.session_state["last_image"], engines=(_next,))
    else:
        st.caption("Every available engine has read this image — "
                   "edit the text below, or draw / upload again.")

# One always-visible box: recognition fills it, the user can edit it.
expression = st.text_input(
    "Expression — recognized or typed" + (
        "  (use = for the equation; separate a system with ; )"
        if not DIFF else ""),
    key="expr_input",
    help="Examples: 3*y^2 · sin(x^2) · (x^2+1)^3 · 2*x + 3 = 11",
)


def _press(token):
    st.session_state["expr_input"] = apply_key(
        st.session_state.get("expr_input", ""), token)


with st.expander("⌨️ Scientific keyboard — click to build the expression "
                 "(works together with typing)", expanded=True):
    for _row in KEY_ROWS:
        _cols = st.columns(len(_row))
        for _col, (_label, _token) in zip(_cols, _row):
            _col.button(_label, key=f"key_{_label}_{_token}",
                        on_click=_press, args=(_token,),
                        use_container_width=True)

# ------------------------------------------------------------ solve
def _solve(expression):
    """Compute the solution and return everything needed to display it."""
    out = {"expr": expression, "mode": mode, "var": var,
           "requested_var": var, "implicit": implicit}
    if DIFF:
        use_var, auto_note = var, None
        try:
            syms = {str(s) for s in parse(expression).free_symbols}
        except Exception:
            syms = set()
        if var not in syms:
            # The picked variable does not appear in the expression:
            # if there is exactly one other candidate, it is clearly
            # the intended one (3*t^2 with d/dx picked would give 0).
            cands = syms - ({"y"} if (var == "x" and implicit) else set())
            if len(cands) == 1:
                use_var = next(iter(cands))
                auto_note = (f"Differentiating with respect to {use_var} "
                             "— the variable in your expression. Pick "
                             "another in the sidebar if you meant "
                             "otherwise.")
        steps, result = differentiate_steps(
            expression, var=use_var,
            implicit_vars=("y",) if (use_var == "x" and implicit) else ())
        out.update(steps=steps, kind="diff", var=use_var,
                   auto_note=auto_note,
                   final=f"d/d{use_var} = {pretty_text(result)}",
                   result_latex=result_latex(result))
    else:
        steps, sol = solve_any(expression)
        final_latex = None
        if isinstance(sol, dict) and sol:
            final = ", ".join(f"{k} = {v}" for k, v in sol.items())
            final_latex = ", \\quad ".join(
                f"{k} = {sp.latex(v)}" for k, v in sol.items())
        elif isinstance(sol, sp.Set) and sol != sp.EmptySet:
            final = format_solution_set(sol)
        elif sol:
            roots = sorted(sol, key=str)
            final = "x = " + ", ".join(str(s) for s in roots)
            try:
                final_latex = "x = " + ", ".join(
                    sp.latex(r) for r in roots)
            except Exception:
                final_latex = None
        else:
            final = None
        out.update(steps=steps, kind="solve", final=final,
                   final_latex=final_latex,
                   note=steps[-1] if not final else None)
    return out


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
        pretty = None
        st.info("Keep typing… the expression will be typeset when it parses.")

    if st.button("✨ Explain with AI", type="primary"):
        if not DIFF and ("<" in expression or ">" in expression):
            st.warning("Inequalities aren't supported yet — this solver "
                       "handles equations with '='. Your input was kept "
                       "exactly as typed; nothing was changed or solved.")
        elif DIFF and "=" in expression:
            st.warning("This is an equation — switch to "
                       "'Solve an equation' mode.")
        elif not DIFF and "=" not in expression:
            st.warning("This is an expression, not an equation — "
                       "switch to 'Differentiate' mode, or add '='.")
        else:
            try:
                st.session_state["solution"] = _solve(expression)
                st.session_state["solution_error"] = None
                hist = st.session_state.setdefault("history", [])
                entry = {"expr": expression, "mode": mode}
                if not hist or hist[0] != entry:
                    hist.insert(0, entry)
                    del hist[8:]
            except Exception as e:
                st.session_state["solution"] = None
                st.session_state["solution_error"] = (expression, str(e))

    # The result stays on screen across reruns (switching tabs, editing
    # the sidebar...) for as long as it still matches the current input.
    sol = st.session_state.get("solution")
    err = st.session_state.get("solution_error")
    if err and err[0] == expression:
        raw = err[1]
        if "must contain '='" in raw:
            friendly = ("This mode solves equations — the input needs "
                        "an '=' (for example 2*x + 3 = 11).")
        elif (raw.startswith("the expression") or "unsupported" in raw
              or "too long" in raw):
            friendly = raw  # the parser's own safety messages are clear
        else:
            friendly = ("This one is outside the families the solver "
                        "covers. Try simplifying it, or check for a "
                        "typo.")
        st.error(f"Could not solve this one yet: {friendly}")
        with st.expander("Technical details"):
            st.code(raw)
    elif (sol and sol["expr"] == expression and sol["mode"] == mode
          and sol["requested_var"] == var
          and sol["implicit"] == implicit):
        label = ("derivative of" if sol["kind"] == "diff" else "solve")
        st.markdown(f"### Solution — {label} `{expression}`")
        if sol.get("auto_note"):
            st.info(sol["auto_note"])
        for i, s in enumerate(sol["steps"], 1):
            with st.container(border=True):
                st.markdown(f"**Step {i}.** {pretty_text(s)}")
        if sol["final"]:
            st.success(f"Final answer:  {sol['final']}")
            if sol.get("final_latex"):
                st.latex(sol["final_latex"])
        else:
            st.info(sol["note"])
        if sol["kind"] == "diff" and pretty:
            st.latex(rf"\frac{{d}}{{d{sol['var']}}}\left({pretty}\right)"
                     rf" = {sol['result_latex']}")
        text_out = "\n".join(
            [f"{label} {expression}", ""]
            + [f"Step {i}. {pretty_text(s)}"
               for i, s in enumerate(sol["steps"], 1)]
            + ["", f"Final answer: {sol['final'] or sol['note']}"])
        st.download_button("⬇️ Download solution (.txt)", text_out,
                           file_name="solution.txt")
