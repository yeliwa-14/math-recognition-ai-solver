"""
Handwritten-math OCR bridge.

Primary engine: Gemini Flash vision (free tier, needs GEMINI_API_KEY),
which reads freehand math far better than a typeset-trained model.
Second: Groq (free tier, GROQ_API_KEY), third: Grok (xAI, paid).
Last resort: pix2tex (LaTeX-OCR, a local Transformer) — it runs ONLY
when every cloud engine produced nothing at all (no key, failure,
timeout, unreadable): its readings are far less accurate, so it never
overrules a cloud reading. Either way the result is LaTeX, which is
converted into the solver's plain-text expression format.

All imports are lazy: the rest of the app (typed input + solver) works
without any OCR engine installed.
"""

import base64
import io
import json
import os
import re
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass, field
from typing import Optional

_model = None

# Default Gemini models, tried in order (override with GEMINI_MODEL, a
# comma-separated list). gemini-2.5-flash was retired on 2026-12-01 and is
# no longer a safe default. Verified against this project's API key
# (ListModels, 2026-12-01): gemini-3.8-flash and gemini-3.7-flash are
# available; the 2.5 line returns 404 for this key.
# Model names change often: check https://ai.google.dev/gemini-api/docs/models
DEFAULT_GEMINI_MODELS = ("gemini-3.8-flash", "gemini-3.7-flash")
# Grok (xAI) is the third cloud engine, used when Gemini and Groq have
# no key, fail, time out, or return something that cannot be parsed.
# OpenAI-compatible chat-completions endpoint with image input
# (see docs.x.ai).
XAI_URL = "https://api.x.ai/v1/chat/completions"
DEFAULT_GROK_MODELS = ("grok-4.7", "grok-4")
# Groq is the second cloud engine: a genuinely free tier (no card) with
# vision models, OpenAI-compatible endpoint. Its free vision lineup
# changed in late 2026 (the Llama 4 vision models are gone from the
# models page); verified on the project's account 2026-12-02: the free
# vision model is qwen/qwen3.8-27b. GROQ_MODEL can override.
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_GROQ_MODELS = ("qwen/qwen3.8-27b",)

# Seconds to wait for each cloud engine before moving on to the next one.
OCR_TIMEOUT = float(os.environ.get("OCR_TIMEOUT", "25"))
# Extra seconds the app waits beyond OCR_TIMEOUT before giving up on a call.
_OCR_GRACE = 5.0
# Longest image side sent to the cloud (smaller = faster, still readable).
MAX_CLOUD_SIDE = 1024

_OCR_PROMPT = (
    "You are an OCR engine for handwritten mathematics. Transcribe exactly "
    "what is written in the image into LaTeX.\n"
    "Rules: output ONLY the LaTeX (no $ signs, no markdown, no words). "
    "Keep every symbol as written - do NOT simplify, solve or correct "
    "anything. Use \\frac{a}{b}, \\sqrt{x}, x^{2}, \\sin x. A small digit or letter written "
    "raised above and to the right of a symbol is an EXPONENT: write it "
    "as ^{...} (e.g. 3y with a raised 2 is 3y^{2}); never write arrows, "
    "\\uparrow or any other symbol for it unless an arrow is really "
    "drawn. Tell apart x and \\times, 1 and l, 0 and O, y and 4. If the image contains no "
    "readable math, output exactly: UNREADABLE"
)
_GEMINI_PROMPT = _OCR_PROMPT  # backward-compatible name


def gemini_models():
    """Models to try, read at call time so the app can set the env late."""
    raw = os.environ.get("GEMINI_MODEL", "")
    chosen = [m.strip() for m in raw.split(",") if m.strip()]
    return tuple(chosen) or DEFAULT_GEMINI_MODELS


@dataclass
class OcrResult:
    """Everything one recognition produced. Returned by value, so
    concurrent Streamlit sessions can never see each other's state.

    text    -- solver-format expression, or None on failure
    engine  -- "gemini" | "pix2tex" | None
    error   -- None on success, else one of: "image_error", "no_engine"
               (no key + pix2tex not installed), "cloud_failed_no_fallback",
               "model_error" (pix2tex installed but failed), "unreadable"
    dropped -- LaTeX commands the converter did not understand
    doubtful -- True when no engine produced a clean reading, so `text`
               is only an UNVERIFIED suggestion (could not be parsed, or
               had symbols dropped); the UI must ask the user to check it
    gemini_error / groq_error / grok_error -- each cloud engine's
               failure message, if it was tried and failed
    """
    text: Optional[str] = None
    engine: Optional[str] = None
    error: Optional[str] = None
    dropped: list = field(default_factory=list)
    doubtful: bool = False
    gemini_error: Optional[str] = None
    groq_error: Optional[str] = None
    grok_error: Optional[str] = None


def _load_model():
    global _model
    if _model is None:
        from pix2tex.cli import LatexOCR

        _model = LatexOCR()
    return _model


def _read_braced(s, i):
    """s[i] == '{' -> (content, index just past the matching '}')."""
    assert s[i] == "{"
    depth = 0
    for j in range(i, len(s)):
        if s[j] == "{":
            depth += 1
        elif s[j] == "}":
            depth -= 1
            if depth == 0:
                return s[i + 1:j], j + 1
    raise ValueError("unbalanced braces in LaTeX")


_FONT_WRAPPERS = {
    "mathbb", "mathbf", "mathcal", "mathrm", "mathsf", "boldsymbol",
    "textbf", "textit", "hat", "bar", "tilde", "vec", "dot", "ddot",
    "overline", "underline",
}
_GREEK = {
    "alpha", "beta", "gamma", "delta", "epsilon", "theta", "lambda",
    "mu", "sigma", "phi", "omega", "Gamma", "Delta", "Theta",
    "Lambda", "Sigma", "Phi", "Omega",
}


def _convert(s, dropped):
    out = []
    i = 0
    while i < len(s):
        if s.startswith("\\frac", i):
            num, i = _read_braced(s, i + 5)
            den, i = _read_braced(s, i)
            out.append(f"(({_convert(num, dropped)})/({_convert(den, dropped)}))")
        elif s.startswith("\\sqrt", i):
            j = i + 5
            root = None
            if j < len(s) and s[j] == "[":  # \sqrt[n]{...}: nth root
                k = s.index("]", j)
                root, j = s[j + 1:k], k + 1
            inner, i = _read_braced(s, j)
            if root is not None:
                out.append(f"(({_convert(inner, dropped)})**(1/({_convert(root, dropped)})))")
            else:
                out.append(f"sqrt({_convert(inner, dropped)})")
        elif s[i] == "^" and i + 1 < len(s) and s[i + 1] == "{":
            inner, i = _read_braced(s, i + 1)
            out.append(f"**({_convert(inner, dropped)})")
        elif s[i] in "{}":
            i += 1  # grouping braces vanish
        elif s[i] == "\\":
            # Any other LaTeX command: never let its NAME leak into the
            # output as fake letters (that is how "\mathbb{0}" used to
            # become the "symbol" mathbb0). Font/accent wrappers unwrap
            # to their content, \overset/\underset keep the main
            # (second) argument, Greek names stay as symbol names, and
            # anything unknown is dropped (unwrapping a braced group
            # if it has one).
            m = re.match(r"\\([a-zA-Z]+)", s[i:])
            if m is None:  # escaped punctuation like \, or \;
                i += 2
                continue
            name = m.group(1)
            j = i + m.end()
            if name in ("overset", "underset"):
                _ignored, j = _read_braced(s, j)
                inner, j = _read_braced(s, j)
                out.append(_convert(inner, dropped))
            elif name in _FONT_WRAPPERS:
                if j < len(s) and s[j] == "{":
                    inner, j = _read_braced(s, j)
                    out.append(_convert(inner, dropped))
                elif j < len(s):
                    out.append(s[j])  # single unbraced char, e.g. \hat x
                    j += 1
            elif name in _GREEK:
                out.append(name.lower())
            elif j < len(s) and s[j] == "{":
                dropped.append(name)
                inner, j = _read_braced(s, j)
                out.append(_convert(inner, dropped))
            else:
                dropped.append(name)  # unknown bare command — dropped
            i = j
        else:
            out.append(s[i])
            i += 1
    return "".join(out)


_FUNC_RE = re.compile(
    r"(?<![A-Za-z])(asin|acos|atan|sinh|cosh|tanh|sin|cos|tan|cot|sec|csc"
    r"|log|ln|exp)")


def _skip_ws(s, i):
    while i < len(s) and s[i] == " ":
        i += 1
    return i


def _read_group(s, i, open_, close):
    """s[i] == open_ -> index just past the matching close (or the end
    of the string if the group is unbalanced)."""
    depth = 0
    for j in range(i, len(s)):
        if s[j] == open_:
            depth += 1
        elif s[j] == close:
            depth -= 1
            if depth == 0:
                return j + 1
    return len(s)


def _read_script(s, i):
    """Exponent after '^': a {group} or a single digit/letter."""
    if i < len(s) and s[i] == "{":
        end = _read_group(s, i, "{", "}")
        return s[i + 1:end - 1], end
    if i < len(s) and s[i].isalnum():
        return s[i], i + 1
    return "", i


def _starts_factor(s, i):
    return s[i].isalnum() or s[i] in ".({\\"


def _read_arg_run(s, i):
    """Argument of a function written WITHOUT parentheses: the run of
    implicitly multiplied factors (numbers, letters, (...) / {...}
    groups, \\frac-style commands, each with an optional exponent) that
    stops at + - * / = , ) } or at the next function name. So
    'sin 2x cos x' -> sin(2x) cos(x) and 'sin 2(x+1)' -> sin(2(x+1))."""
    start, n = i, len(s)
    while i < n:
        c = s[i]
        if c == " ":
            j = _skip_ws(s, i)
            if j < n and _starts_factor(s, j) and not _FUNC_RE.match(s, j):
                i = j
                continue
            break
        if _FUNC_RE.match(s, i):
            break
        if c.isdigit() or c == ".":
            while i < n and (s[i].isdigit() or s[i] == "."):
                i += 1
        elif c.isalpha():
            i += 1
        elif c == "(":
            i = _read_group(s, i, "(", ")")
        elif c == "{":
            i = _read_group(s, i, "{", "}")
        elif c == "\\":
            m = re.match(r"\\[a-zA-Z]+", s[i:])
            if not m:
                break
            i += m.end()
            if i < n and s[i] == "[":
                i = _read_group(s, i, "[", "]")
            while i < n and s[i] == "{":
                i = _read_group(s, i, "{", "}")
        else:
            break
        if i < n and s[i] == "^":
            _, i = _read_script(s, i + 1)
    return s[start:i].strip(), i


def _wrap_function_args(s):
    """Put parentheses around bare function arguments: 'sin 2x' ->
    'sin(2x)', 'sin xy' -> 'sin(xy)', 'sin^{2} x' -> '(sin(x))^{2}'.
    Explicit parentheses are left alone: 'sin(x)y' stays sin(x)*y."""
    out, pos = [], 0
    while True:
        m = _FUNC_RE.search(s, pos)
        if not m:
            out.append(s[pos:])
            break
        out.append(s[pos:m.start()])
        name, i = m.group(1), m.end()
        power = None
        k = _skip_ws(s, i)
        if k < len(s) and s[k] == "^":
            power, i = _read_script(s, k + 1)
            k = _skip_ws(s, i)
        if k < len(s) and s[k] == "(":
            end = _read_group(s, k, "(", ")")
            call = name + _wrap_function_args(s[k:end])
            pos = end
        else:
            arg, end = _read_arg_run(s, k)
            if not arg:  # nothing to wrap
                out.append(name + (f"^{{{power}}}" if power else ""))
                pos = i
                continue
            call = f"{name}({_wrap_function_args(arg)})"
            pos = end
        out.append(f"({call})^{{{power}}}" if power else call)
    return "".join(out)


def latex_to_plain_ex(latex: str):
    """LaTeX -> (solver text, list of LaTeX commands that were dropped).
    Handles nested \\frac / \\sqrt and braced exponents via a
    brace-matching parser (a flat regex cannot)."""
    s = latex
    s = s.replace(r"\dfrac", r"\frac").replace(r"\tfrac", r"\frac")
    # Symbols the solver cannot represent are turned into a VISIBLE marker
    # (not dropped), so the text fails to parse and the user is warned
    # instead of getting a silently different expression.
    for a, b in ((r"\leq", "≤"), (r"\geq", "≥"), (r"\neq", "≠"),
                 (r"\le", "≤"), (r"\ge", "≥"), (r"\ne", "≠"),
                 (r"\pm", "±"), (r"\mp", "∓"), (r"\approx", "≈"),
                 (r"\infty", "oo")):
        s = re.sub(re.escape(a) + r"(?![a-zA-Z])", b, s)
    for a, b in ((r"\left", ""), (r"\right", ""), (r"\cdot", "*"),
                 (r"\times", "*"), (r"\div", "/"), (r"\pi", "pi")):
        s = s.replace(a, b)
    s = re.sub(r"\\arc(sin|cos|tan)\b", r" a\1 ", s)
    s = re.sub(r"\\(sinh|cosh|tanh|sin|cos|tan|cot|sec|csc|log|ln|exp)\b",
               r" \1 ", s)
    s = _wrap_function_args(s)
    dropped = []
    s = _convert(s, dropped)
    s = s.replace("\\", "").replace(" ", "")
    return s.strip(), dropped


def _latex_to_plain(latex: str) -> str:
    return latex_to_plain_ex(latex)[0]


def _preprocess(img):
    """Normalize an image for the OCR model: flatten transparency onto
    white, then crop tightly to the ink (dark pixels) with padding.
    Works for canvas drawings, screenshots and photos alike — the model
    reads a tight crop far better than a mostly-empty board."""
    from PIL import Image

    if img.mode in ("RGBA", "LA", "P"):
        bg = Image.new("RGB", img.size, "white")
        alpha = img.convert("RGBA").split()[3]
        bg.paste(img.convert("RGB"), mask=alpha)
        img = bg
    else:
        img = img.convert("RGB")
    gray = img.convert("L")
    mask = gray.point(lambda p: 255 if p < 180 else 0)
    bbox = mask.getbbox()
    if bbox is None:
        return img
    pad = 12
    left = max(0, bbox[0] - pad)
    upper = max(0, bbox[1] - pad)
    right = min(img.width, bbox[2] + pad)
    lower = min(img.height, bbox[3] + pad)
    return img.crop((left, upper, right, lower))


def _variants(img):
    """Preprocessing variants of the cropped image. The OCR model was
    trained mostly on typeset formulas, so freehand strokes are at the
    edge of what it can read; bold strokes and a larger rendering give
    it a materially better chance. Each variant is tried and the
    validator in _pick_best keeps the most plausible reading."""
    from PIL import Image, ImageFilter

    yield img
    gray = img.convert("L")
    binary = gray.point(lambda p: 0 if p < 180 else 255)
    thick = binary.filter(ImageFilter.MinFilter(3)).convert("RGB")
    yield thick
    big = thick.resize((thick.width * 2, thick.height * 2),
                       Image.LANCZOS)
    yield big


def _candidate_score(text):
    """Score a recognition candidate using the solver's own parser:
    parseable beats unparseable, fewer distinct symbols beat letter
    soup, and needless length loses. Returns None if unparseable."""
    if not text:
        return None
    try:
        from solver import parse
        symbols = set()
        for part in text.split(";"):
            if "=" in part:
                lhs, rhs = part.split("=", 1)
                symbols |= {str(s) for s in parse(lhs).free_symbols}
                symbols |= {str(s) for s in parse(rhs).free_symbols}
            else:
                symbols |= {str(s) for s in parse(part).free_symbols}
    except Exception:
        return None
    return (-len(symbols), -len(text))


def _pick_best(texts):
    """Generate-and-test selection over OCR candidates."""
    scored = [(_candidate_score(t), t) for t in texts if t]
    parseable = [(s, t) for s, t in scored if s is not None]
    if parseable:
        return max(parseable)[1]
    return texts[0] if texts else None


def strip_derivative_prefix(text):
    """Remove a leading d/dx operator from a recognized expression.

    In Differentiate mode the operator is implied, and the handwritten
    fraction d/dx is the single hardest thing on the board for the OCR
    to read — so the app tells users to draw just the expression, and
    if a prefix is recognized anyway it is stripped (only when the
    remainder still parses)."""
    import re as _re
    m = _re.match(r"^\(\(d\)/\(d[a-z]\)\)|^\(d\)/\(d[a-z]\)", text)
    if not m:
        return text
    rest = text[m.end():].lstrip("*").strip()
    if not rest:
        return text
    try:
        from solver import parse
        parse(rest)
    except Exception:
        return text
    return rest


def _clean_latex(text):
    """Strip markdown fences / $ delimiters a chat model may add."""
    text = (text or "").strip()
    text = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", text).strip()
    text = text.strip("$").strip()
    text = re.sub(r"^\\\[|\\\]$", "", text).strip()
    if text.upper().startswith("UNREADABLE"):
        return ""  # the model says there is no readable math
    return text


def _gemini_latex(img):
    """Ask Gemini for LaTeX. Returns (latex_or_None, error_or_None);
    tries each model in gemini_models() until one answers."""
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        return None, None
    try:
        from google import genai
    except ImportError:
        return None, "the google-genai package is not installed"
    error = None
    client = genai.Client(api_key=key)
    for model in gemini_models():
        try:
            resp = client.models.generate_content(
                model=model, contents=[img, _OCR_PROMPT])
            latex = _clean_latex(resp.text)
            if latex:
                return latex, None
            error = f"{model}: empty answer"
        except Exception as e:  # network, quota, bad key, retired model...
            error = f"{model}: {type(e).__name__}: {e}"[:200]
    return None, error


def grok_models():
    raw = os.environ.get("XAI_MODEL", "")
    chosen = [m.strip() for m in raw.split(",") if m.strip()]
    return tuple(chosen) or DEFAULT_GROK_MODELS


def _grok_key():
    return os.environ.get("XAI_API_KEY") or os.environ.get("GROK_API_KEY")


def _png_data_url(img):
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(
        buf.getvalue()).decode("ascii")


def _grok_latex(img):
    """Ask Grok (xAI API) for LaTeX. Returns (latex_or_None, error_or_None).
    Uses only the standard library, so it adds no dependency."""
    key = _grok_key()
    if not key:
        return None, None
    url = _png_data_url(img)
    error = None
    for model in grok_models():
        body = json.dumps({
            "model": model,
            "messages": [{"role": "user", "content": [
                {"type": "image_url",
                 "image_url": {"url": url, "detail": "high"}},
                {"type": "text", "text": _OCR_PROMPT},
            ]}],
        }).encode("utf-8")
        req = urllib.request.Request(
            XAI_URL, data=body, method="POST",
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {key}",
                     # api.x.ai sits behind a CDN that can reject the
                     # default Python-urllib agent string
                     "User-Agent": "math-recognition-solver/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=OCR_TIMEOUT) as r:
                data = json.loads(r.read().decode("utf-8"))
            latex = _clean_latex(data["choices"][0]["message"]["content"])
            if latex:
                return latex, None
            error = f"{model}: empty answer"
        except urllib.error.HTTPError as e:
            error = f"{model}: HTTP {e.code}"
        except Exception as e:  # network, bad JSON, no choices...
            error = f"{model}: {type(e).__name__}: {e}"[:200]
    return None, error


def groq_models():
    raw = os.environ.get("GROQ_MODEL", "")
    chosen = [m.strip() for m in raw.split(",") if m.strip()]
    return tuple(chosen) or DEFAULT_GROQ_MODELS


def _groq_latex(img):
    """Ask Groq for LaTeX. Returns (latex_or_None, error_or_None).
    OpenAI-compatible endpoint, standard library only (like Grok)."""
    key = os.environ.get("GROQ_API_KEY")
    if not key:
        return None, None
    url = _png_data_url(img)
    error = None
    for model in groq_models():
        body = json.dumps({
            "model": model,
            "messages": [{"role": "user", "content": [
                {"type": "image_url",
                 "image_url": {"url": url, "detail": "high"}},
                {"type": "text", "text": _OCR_PROMPT},
            ]}],
        }).encode("utf-8")
        req = urllib.request.Request(
            GROQ_URL, data=body, method="POST",
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {key}",
                     "User-Agent": "math-recognition-solver/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=OCR_TIMEOUT) as r:
                data = json.loads(r.read().decode("utf-8"))
            latex = _clean_latex(data["choices"][0]["message"]["content"])
            if latex:
                return latex, None
            error = f"{model}: empty answer"
        except urllib.error.HTTPError as e:
            error = f"{model}: HTTP {e.code}"
        except Exception as e:  # network, bad JSON, no choices...
            error = f"{model}: {type(e).__name__}: {e}"[:200]
    return None, error


def _run_with_timeout(fn, arg, label):
    """Run one cloud call but never let it freeze the app."""
    ex = ThreadPoolExecutor(max_workers=1)
    fut = ex.submit(fn, arg)
    try:
        return fut.result(timeout=OCR_TIMEOUT + _OCR_GRACE)
    except FutureTimeout:
        return None, f"{label}: timed out after {OCR_TIMEOUT:.0f}s"
    except Exception as e:
        return None, f"{label}: {type(e).__name__}: {e}"[:200]
    finally:
        ex.shutdown(wait=False)


def _cloud_image(img):
    """Smaller copy for the cloud calls: faster upload, same legibility."""
    img = img.convert("RGB")
    w, h = img.size
    scale = MAX_CLOUD_SIDE / max(w, h)
    if scale < 1:
        img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))))
    return img


def _parses(text):
    """True if the solver can read this text (every ; and = part)."""
    try:
        from solver import parse
        for part in text.split(";"):
            for side in part.split("=", 1):
                parse(side)
        return True
    except Exception:
        return False


def available_engines():
    """Which engines are configured right now (for the sidebar status)."""
    import importlib.util
    return {
        "gemini": bool(os.environ.get("GEMINI_API_KEY")),
        "groq": bool(os.environ.get("GROQ_API_KEY")),
        "grok": bool(_grok_key()),
        "pix2tex": importlib.util.find_spec("pix2tex") is not None,
    }


def recognize(image_data, engines=None) -> OcrResult:
    """Recognize a math expression in an image.

    Accepts a numpy array (RGBA, from the drawable canvas), a PIL
    Image, or raw image bytes (an uploaded file). Tries the cloud
    engines in order (Gemini, Groq, Grok), then — only if they all
    produced nothing — the local pix2tex model, and returns an
    OcrResult (never raises, never touches shared state).

    `engines` optionally restricts the chain to a subset/reordering of
    ("gemini", "grok", "pix2tex") — the app's "try another engine"
    button uses it to re-read the same image with ONE other engine."""
    res = OcrResult()
    try:
        from PIL import Image
        if isinstance(image_data, (bytes, bytearray)):
            img = Image.open(io.BytesIO(image_data))
        elif hasattr(image_data, "astype"):  # numpy array from the canvas
            img = Image.fromarray(image_data.astype("uint8"))
        else:  # already a PIL Image
            img = image_data
        img = _preprocess(img)
    except Exception:
        res.error = "image_error"
        return res

    # 1) cloud engines in order: Gemini, then Groq, then Grok. A cloud
    #    answer that parses and has no dropped symbols is accepted at
    #    once; one that does not is kept as a fallback while the next
    #    engine is tried.
    cimg = _cloud_image(img)
    first_doubtful = None  # (text, engine, dropped)
    cloud_chain = (("gemini", _gemini_latex), ("groq", _groq_latex),
                   ("grok", _grok_latex))
    if engines is not None:
        cloud_chain = tuple(p for p in cloud_chain if p[0] in engines)
    for name, fn in cloud_chain:
        latex, err = _run_with_timeout(fn, cimg, name)
        setattr(res, f"{name}_error", err)
        if not latex:
            continue
        try:
            text, dropped = latex_to_plain_ex(latex)
        except Exception:
            continue
        if not text:
            continue
        if not dropped and _parses(text):
            res.text, res.engine, res.dropped = text, name, dropped
            return res
        if first_doubtful is None:
            first_doubtful = (text, name, dropped)
    # 2) local pix2tex — LAST RESORT ONLY. If any cloud engine produced
    #    a reading (even an unparseable or symbol-dropping one), that
    #    reading is returned flagged doubtful and pix2tex is NOT
    #    consulted: the local model is far less accurate than the cloud
    #    engines, so it must never overrule them. pix2tex runs only
    #    when every cloud engine produced nothing at all.
    def _doubtful_result(text, engine, dropped, error=None):
        res.text, res.engine, res.dropped = text, engine, dropped
        res.doubtful, res.error = True, error
        return res

    if first_doubtful is not None:
        return _doubtful_result(*first_doubtful)

    if engines is not None and "pix2tex" not in engines:
        # Single-engine re-read ("try another engine"): no local stage.
        res.error = ("cloud_failed_no_fallback"
                     if (res.gemini_error or res.groq_error
                         or res.grok_error)
                     else "unreadable")
        return res

    try:
        model = _load_model()
    except ImportError:
        res.error = ("cloud_failed_no_fallback"
                     if (res.gemini_error or res.groq_error
                         or res.grok_error)
                     else "no_engine")
        return res
    except Exception:
        res.error = "model_error"
        return res
    candidates = []  # (text, dropped commands)
    for variant in _variants(img):
        try:
            candidates.append(latex_to_plain_ex(model(variant)))
        except Exception:
            continue
    best = _pick_best([t for t, _ in candidates])
    best_dropped = (next(d for t, d in candidates if t == best)
                    if best else [])
    if best and not best_dropped and _parses(best):
        res.text, res.engine, res.dropped = best, "pix2tex", best_dropped
        return res
    if best:
        return _doubtful_result(best, "pix2tex", best_dropped)
    res.error = "model_error" if not candidates else "unreadable"
    return res


def recognize_image(image_data):
    """Convenience wrapper: just the recognized text, or None."""
    return recognize(image_data).text


def recognition_warnings(text):
    """Plausibility check for OCR output.

    pix2tex sometimes hallucinates long strings of unrelated letters
    from unclear strokes. Real school-level expressions use very few
    distinct symbols (usually just x, or x and y), so a recognition
    full of different letters is almost certainly a misread. Returns a
    list of human-readable warnings (empty = looks plausible).
    """
    warnings = []
    if not text:
        return warnings
    try:
        from solver import parse
        exprs = []
        for part in text.split(";"):
            if "=" in part:
                lhs, rhs = part.split("=", 1)
                exprs += [parse(lhs), parse(rhs)]
            else:
                exprs.append(parse(part))
        symbols = set()
        for e in exprs:
            symbols |= {str(s) for s in e.free_symbols}
    except Exception:
        return ["the recognized text could not be parsed at all"]
    if len(symbols) > 3:
        warnings.append(
            f"it uses {len(symbols)} different symbols "
            f"({', '.join(sorted(symbols))}) — a misread usually "
            "invents extra letters")
    if len(text) > 80:
        warnings.append("it is unusually long for one expression")
    return warnings
