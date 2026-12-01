"""
Handwritten-math OCR bridge.

Uses pix2tex (LaTeX-OCR, a Transformer model trained on rendered and
handwritten math) to turn a board drawing into LaTeX, then converts the
LaTeX into the solver's plain-text expression format.

The import is lazy: the rest of the app (typed input + solver) works
without the heavy model installed.
"""

import io
import re

_model = None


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
                inner, j = _read_braced(s, j)
                out.append(_convert(inner))
            # else: unknown bare command — drop it entirely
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
    for a, b in ((r"\left", ""), (r"\right", ""), (r"\cdot", "*"),
                 (r"\times", "*"), (r"\div", "/"), (r"\pi", "pi")):
        s = s.replace(a, b)
    s = re.sub(r"\\(sin|cos|tan|log|ln|exp)\b", r"\1", s)
    # \sin x (bare argument, no parentheses) -> sin(x): without this the
    # converter emits "sinx", which parses as s*i*n*x.
    s = re.sub(r"\b(sin|cos|tan|log|ln|exp)\s*([a-zA-Z0-9])", r"\1(\2)", s)
    s = _convert(s)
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


def recognize_image(image_data):
    """Recognize a math expression in an image.

    Accepts a numpy array (RGBA, from the drawable canvas), a PIL
    Image, or raw image bytes (an uploaded file). Returns a plain-text
    expression, or None if the OCR model is not installed."""
    try:
        from PIL import Image
    except Exception:
        return None
    try:
        model = _load_model()
    except Exception:
        return None
    if isinstance(image_data, (bytes, bytearray)):
        img = Image.open(io.BytesIO(image_data))
    elif hasattr(image_data, "astype"):  # numpy array from the canvas
        img = Image.fromarray(image_data.astype("uint8"))
    else:  # already a PIL Image
        img = image_data
    img = _preprocess(img)
    texts = []
    for variant in _variants(img):
        try:
            texts.append(_latex_to_plain(model(variant)))
        except Exception:
            continue
    return _pick_best(texts)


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
