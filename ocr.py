"""
Handwritten-math OCR bridge.

Primary engine: Gemini Flash vision (free tier, needs GEMINI_API_KEY),
which reads freehand math far better than a typeset-trained model.
Fallback engine: pix2tex (LaTeX-OCR, a local Transformer) when there is
no key, no network, or Gemini fails. Either way the result is LaTeX,
which is converted into the solver's plain-text expression format.

All imports are lazy: the rest of the app (typed input + solver) works
without any OCR engine installed.
"""

import io
import os
import re

_model = None

# Which engine produced the last result: "gemini", "pix2tex" or None.
last_engine = None
# Why the last recognition failed (None on success): one of
# "image_error", "no_engine" (no key + pix2tex not installed),
# "gemini_failed_no_fallback", "model_error" (pix2tex installed but
# loading/running failed), "unreadable" (no usable result).
last_error = None
# LaTeX commands the converter did not understand in the last conversion.
last_dropped = []
_dropped = []
# Gemini's own failure message (key set but the call failed), if any.
last_gemini_error = None

GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
_GEMINI_PROMPT = (
    "Transcribe the handwritten math expression in this image into "
    "LaTeX. Return only the LaTeX, no explanation, no markdown fences."
)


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


def _convert(s):
    out = []
    i = 0
    while i < len(s):
        if s.startswith("\\frac", i):
            num, i = _read_braced(s, i + 5)
            den, i = _read_braced(s, i)
            out.append(f"(({_convert(num)})/({_convert(den)}))")
        elif s.startswith("\\sqrt", i):
            j = i + 5
            root = None
            if j < len(s) and s[j] == "[":  # \sqrt[n]{...}: nth root
                k = s.index("]", j)
                root, j = s[j + 1:k], k + 1
            inner, i = _read_braced(s, j)
            if root is not None:
                out.append(f"(({_convert(inner)})**(1/({_convert(root)})))")
            else:
                out.append(f"sqrt({_convert(inner)})")
        elif s[i] == "^" and i + 1 < len(s) and s[i + 1] == "{":
            inner, i = _read_braced(s, i + 1)
            out.append(f"**({_convert(inner)})")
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
                out.append(_convert(inner))
            elif name in _FONT_WRAPPERS:
                if j < len(s) and s[j] == "{":
                    inner, j = _read_braced(s, j)
                    out.append(_convert(inner))
                elif j < len(s):
                    out.append(s[j])  # single unbraced char, e.g. \hat x
                    j += 1
            elif name in _GREEK:
                out.append(name.lower())
            elif j < len(s) and s[j] == "{":
                _dropped.append(name)
                inner, j = _read_braced(s, j)
                out.append(_convert(inner))
            else:
                _dropped.append(name)  # unknown bare command — dropped
            i = j
        else:
            out.append(s[i])
            i += 1
    return "".join(out)


def _latex_to_plain(latex: str) -> str:
    """LaTeX -> solver-text converter. Handles nested \\frac / \\sqrt and
    braced exponents via a brace-matching parser (a flat regex cannot)."""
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
    s = re.sub(r"\\(sin|cos|tan|log|ln|exp)\b", r" \1 ", s)
    # \sin 2x / \sin x^{2} (bare argument, no parentheses) -> sin(2x) /
    # sin(x^{2}): the argument is a coefficient, a letter and an optional
    # exponent. Without this the converter emits "sin2x", or the old
    # one-character rule produced sin(2)x.
    # \sin^{2} x means (sin x)^2
    s = re.sub(r"(?<![a-zA-Z])(sin|cos|tan)\s*\^\{?(\d)\}?\s*([a-zA-Z])",
               r"(\1(\3))^{\2}", s)

    def _wrap_arg(m):
        return f"{m.group(1)}({m.group(2)})" if m.group(2) else m.group(0)
    s = re.sub(
        r"(?<![a-zA-Z])(sin|cos|tan|log|ln|exp)\s*"
        r"((?:\d+(?:\.\d+)?)?[a-zA-Z](?:\^\{[^{}]*\}|\^[a-zA-Z0-9])?"
        r"|\d+(?:\.\d+)?)",
        _wrap_arg, s)
    _dropped.clear()
    s = _convert(s)
    global last_dropped
    last_dropped = list(_dropped)
    s = s.replace("\\", "").replace(" ", "")
    return s.strip()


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
    return text


def _gemini_latex(img):
    """LaTeX from Gemini vision, or None if no key / SDK / network.
    The reason for a failure is kept in `last_gemini_error`."""
    global last_gemini_error
    last_gemini_error = None
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        return None
    try:
        from google import genai

        client = genai.Client(api_key=key)
        resp = client.models.generate_content(
            model=GEMINI_MODEL, contents=[img, _GEMINI_PROMPT])
        return _clean_latex(resp.text) or None
    except ImportError:
        last_gemini_error = "the google-genai package is not installed"
    except Exception as e:  # network, quota, bad key, bad model name...
        last_gemini_error = f"{type(e).__name__}: {e}"[:200]
    return None


def recognize_image(image_data):
    """Recognize a math expression in an image.

    Accepts a numpy array (RGBA, from the drawable canvas), a PIL
    Image, or raw image bytes (an uploaded file). Returns a plain-text
    expression, or None. Tries Gemini first, then the local pix2tex
    model. When it returns None, `last_error` says why (see top of
    this module) and `last_gemini_error` holds Gemini's own message."""
    global last_engine, last_error, last_dropped
    last_engine, last_error = None, None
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
        last_error = "image_error"
        return None

    # 1) Gemini vision (best on handwriting)
    latex = _gemini_latex(img)
    if latex:
        try:
            text = _latex_to_plain(latex)
        except Exception:
            text = None
        if text:
            last_engine = "gemini"
            return text

    # 2) local pix2tex fallback
    try:
        model = _load_model()
    except ImportError:
        last_error = ("gemini_failed_no_fallback"
                      if last_gemini_error else "no_engine")
        return None
    except Exception:
        last_error = "model_error"
        return None
    candidates = []  # (text, dropped commands)
    for variant in _variants(img):
        try:
            t = _latex_to_plain(model(variant))
            candidates.append((t, list(last_dropped)))
        except Exception:
            continue
    best = _pick_best([t for t, _ in candidates])
    if not best:
        last_error = "model_error" if not candidates else "unreadable"
        return None
    last_dropped = next(d for t, d in candidates if t == best)
    last_engine = "pix2tex"
    return best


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
