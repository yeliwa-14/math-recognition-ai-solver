"""LaTeX -> solver-text converter tests (no OCR model needed)."""
import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ocr import _latex_to_plain as f
from solver import parse
import sympy as sp

class TestLatexBridge(unittest.TestCase):
    def test_nested_frac(self):
        self.assertEqual(f(r"\frac{x^{2}+1}{\frac{1}{2}}"), "((x**(2)+1)/(((1)/(2))))")
    def test_functions_and_powers(self):
        self.assertEqual(f(r"\sin(x^{2})"), "sin(x**(2))")
    def test_cdot_times(self):
        self.assertEqual(f(r"2 \cdot x"), "2*x")
        self.assertEqual(f(r"2 \times 3"), "2*3")
    def test_roundtrip_parses(self):
        for l in [r"\frac{1}{x+1}", r"3y^{2}", r"\sqrt{x+1}", r"2 \cdot x + 3"]:
            parse(f(l))  # must not raise

if __name__ == "__main__":
    unittest.main()


class TestImageInput(unittest.TestCase):
    """The OCR bridge accepts canvas arrays, PIL images and file bytes,
    preprocesses them, and degrades gracefully without the model."""

    def _sample(self):
        from PIL import Image, ImageDraw
        img = Image.new("RGB", (400, 300), "white")
        ImageDraw.Draw(img).rectangle([150, 120, 250, 160], fill="black")
        return img

    def test_preprocess_crops_to_ink(self):
        from ocr import _preprocess
        out = _preprocess(self._sample())
        self.assertLess(out.width, 400)
        self.assertLess(out.height, 300)

    def test_recognize_accepts_all_input_kinds(self):
        import io
        import numpy as np
        from ocr import recognize_image
        img = self._sample()
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        # pix2tex is not installed in the test environment, so every
        # input kind must return None instead of raising.
        self.assertIsNone(recognize_image(np.array(img)))
        self.assertIsNone(recognize_image(img))
        self.assertIsNone(recognize_image(buf.getvalue()))


class TestConverterOcrEdgeCases(unittest.TestCase):
    """LaTeX forms pix2tex actually emits that used to break."""

    def test_dfrac_is_a_fraction(self):
        self.assertEqual(f(r"\dfrac{1}{2}x"), "((1)/(2))x")

    def test_nth_root(self):
        self.assertEqual(f(r"\sqrt[3]{x}"), "((x)**(1/(3)))")

    def test_nested_dfrac_and_root_parse(self):
        x = sp.Symbol("x")
        expr = parse(f(r"\dfrac{\sqrt[3]{x}}{2}"))
        self.assertEqual(expr, x ** sp.Rational(1, 3) / 2)


class TestBareFunctionArgument(unittest.TestCase):
    def test_sin_bare_x(self):
        self.assertEqual(f(r"\sin x"), "sin(x)")
        import solver
        self.assertEqual(solver.parse(f(r"\sin x")), sp.sin(solver.x))
