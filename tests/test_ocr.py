"""LaTeX -> solver-text converter tests (no OCR model needed)."""
import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ocr import _latex_to_plain as f
from solver import parse
from solver import parse as solver_parse
import sympy as sp
X = sp.Symbol("x")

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
        import importlib.util
        import numpy as np
        from unittest import mock
        from ocr import recognize_image
        img = self._sample()
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        kinds = [np.array(img), img, buf.getvalue()]
        with mock.patch.dict("os.environ", {}, clear=False):
            import os
            os.environ.pop("GEMINI_API_KEY", None)
            self._check_kinds(kinds, recognize_image)

    def _check_kinds(self, kinds, recognize_image):
        import importlib.util
        if importlib.util.find_spec("pix2tex") is None:
            # No OCR model installed: every input kind must degrade
            # gracefully to None instead of raising.
            for kind in kinds:
                self.assertIsNone(recognize_image(kind))
        else:
            # With the model installed, the sample scribble may be
            # read as something (a filled black bar reads as "I");
            # the contract is only that every kind is accepted
            # without raising and returns None or text.
            for kind in kinds:
                result = recognize_image(kind)
                self.assertTrue(result is None
                                or isinstance(result, str))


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


class TestRecognitionWarnings(unittest.TestCase):
    def test_clean_expressions_pass(self):
        from ocr import recognition_warnings as w
        self.assertEqual(w("3*y^2"), [])
        self.assertEqual(w("2*x + 3 = 11"), [])
        self.assertEqual(w("sin(x) + cos(y)"), [])

    def test_hallucinated_letters_flagged(self):
        from ocr import recognition_warnings as w
        garbage = ("(a**5*g*i**3*l**3*o*p**3*r**3*s*t**3*v*w*exp(3))"
                   "/(V*k*n)")
        self.assertTrue(w(garbage))

    def test_unparseable_flagged(self):
        from ocr import recognition_warnings as w
        self.assertTrue(w("x +* 2"))


class TestUnknownCommandHygiene(unittest.TestCase):
    """LaTeX commands the converter does not know must never leak
    their names into the output as fake letter-symbols."""

    def test_mathbb_unwraps(self):
        self.assertEqual(f(r"\mathbb{R}"), "R")
        self.assertEqual(f(r"\frac{\mathbb{0}}{\hat{x}}"), "((0)/(x))")

    def test_underset_keeps_main_argument(self):
        self.assertEqual(f(r"\underset{n}{x}"), "x")

    def test_unknown_commands_never_leak_names(self):
        self.assertEqual(f(r"\foo{3}"), "3")
        self.assertNotIn("mathbb", f(r"\mathbb{b}\pi"))
        self.assertNotIn("smallsetminus",
                         f(r"\smallsetminus x"))


class TestBestCandidateSelection(unittest.TestCase):
    def test_prefers_clean_parseable_candidate(self):
        from ocr import _pick_best
        soup = "(a**5*g*i**3*l**3*o*p**3)/(V*k*n)"
        self.assertEqual(_pick_best([soup, "3*y**2"]), "3*y**2")
        self.assertEqual(_pick_best(["3*y**2", soup]), "3*y**2")

    def test_unparseable_loses_to_parseable(self):
        from ocr import _pick_best
        self.assertEqual(_pick_best(["x +* 2", "x + 2"]), "x + 2")


class TestDerivativePrefixStrip(unittest.TestCase):
    def test_strips_recognized_prefix(self):
        from ocr import strip_derivative_prefix as strip
        self.assertEqual(strip("((d)/(dx))3*y**2"), "3*y**2")

    def test_leaves_other_text_alone(self):
        from ocr import strip_derivative_prefix as strip
        self.assertEqual(strip("2*x + 3 = 11"), "2*x + 3 = 11")
        self.assertEqual(strip("((d)/(dx))"), "((d)/(dx))")


class TestVariants(unittest.TestCase):
    def test_variants_produced(self):
        from PIL import Image
        from ocr import _variants
        imgs = list(_variants(Image.new("RGB", (60, 20), "white")))
        self.assertGreaterEqual(len(imgs), 3)


class TestGeminiEngine(unittest.TestCase):
    """Gemini is the primary engine; pix2tex is the fallback."""

    def _img(self):
        from PIL import Image, ImageDraw
        img = Image.new("RGB", (400, 300), "white")
        ImageDraw.Draw(img).rectangle([150, 120, 250, 160], fill="black")
        return img

    def test_clean_latex_strips_fences_and_dollars(self):
        from ocr import _clean_latex as c
        self.assertEqual(c("```latex\n\\frac{1}{2}\n```"), "\\frac{1}{2}")
        self.assertEqual(c("$x^{2}+1$"), "x^{2}+1")
        self.assertEqual(c("  3y^{2}  "), "3y^{2}")
        self.assertEqual(c(None), "")

    def test_no_key_means_no_gemini_call(self):
        import os
        from unittest import mock
        from ocr import _gemini_latex
        with mock.patch.dict("os.environ", {}, clear=False):
            os.environ.pop("GEMINI_API_KEY", None)
            self.assertIsNone(_gemini_latex(self._img()))

    def test_gemini_result_is_used_and_converted(self):
        import ocr
        from unittest import mock
        with mock.patch.object(ocr, "_gemini_latex",
                               return_value=r"\frac{x^{2}}{2}"), \
             mock.patch.object(ocr, "_load_model") as pix:
            out = ocr.recognize_image(self._img())
        self.assertEqual(out, "((x**(2))/(2))")
        self.assertEqual(ocr.last_engine, "gemini")
        pix.assert_not_called()  # heavy model never loaded

    def test_falls_back_to_pix2tex_when_gemini_fails(self):
        import ocr
        from unittest import mock
        fake = mock.Mock(return_value="3y^{2}")
        with mock.patch.object(ocr, "_gemini_latex", return_value=None), \
             mock.patch.object(ocr, "_load_model", return_value=fake):
            out = ocr.recognize_image(self._img())
        self.assertEqual(out, "3y**(2)")
        self.assertEqual(ocr.last_engine, "pix2tex")

    def test_none_when_no_engine_at_all(self):
        import ocr
        from unittest import mock
        with mock.patch.object(ocr, "_gemini_latex", return_value=None), \
             mock.patch.object(ocr, "_load_model",
                               side_effect=ImportError):
            self.assertIsNone(ocr.recognize_image(self._img()))
        self.assertIsNone(ocr.last_engine)


class TestAuditLatexFixes(unittest.TestCase):
    """F-05: LaTeX that used to change meaning silently."""

    def test_sin_with_coefficient_argument(self):
        self.assertEqual(f(r"\sin 2x"), "sin(2x)")
        self.assertEqual(solver_parse(f(r"\sin 2x")), sp.sin(2 * X))

    def test_sin_squared(self):
        self.assertEqual(solver_parse(f(r"\sin^{2} x")), sp.sin(X) ** 2)

    def test_adjacent_functions(self):
        self.assertEqual(solver_parse(f(r"2\sin x\cos x")),
                         2 * sp.sin(X) * sp.cos(X))

    def test_pm_is_visible_not_dropped(self):
        self.assertIn("±", f(r"x \pm 1"))
        with self.assertRaises(Exception):
            solver_parse(f(r"x \pm 1"))

    def test_relations_are_visible_not_dropped(self):
        self.assertIn("≠", f(r"\frac{1}{x} \neq 0"))
        self.assertIn("≤", f(r"x \leq 3"))
        self.assertIn("≥", f(r"x \geq 3"))

    def test_unparseable_marker_triggers_warning(self):
        from ocr import recognition_warnings as w
        self.assertTrue(w(f(r"x \pm 1")))
        self.assertTrue(w(f(r"x \neq 0")))

    def test_dropped_commands_are_reported(self):
        import ocr
        f(r"\foo{3}")
        self.assertEqual(ocr.last_dropped, ["foo"])
        f(r"x+1")
        self.assertEqual(ocr.last_dropped, [])


class TestOcrFailureReasons(unittest.TestCase):
    """F-09: the UI can tell WHY recognition failed."""

    def _img(self):
        from PIL import Image, ImageDraw
        img = Image.new("RGB", (400, 300), "white")
        ImageDraw.Draw(img).rectangle([150, 120, 250, 160], fill="black")
        return img

    def test_bad_image_bytes(self):
        import ocr
        self.assertIsNone(ocr.recognize_image(b"not an image"))
        self.assertEqual(ocr.last_error, "image_error")

    def test_no_engine(self):
        import ocr
        from unittest import mock
        with mock.patch.object(ocr, "_gemini_latex", return_value=None), \
             mock.patch.object(ocr, "_load_model", side_effect=ImportError):
            ocr.last_gemini_error = None
            self.assertIsNone(ocr.recognize_image(self._img()))
        self.assertEqual(ocr.last_error, "no_engine")

    def test_gemini_failed_and_no_fallback(self):
        import ocr
        from unittest import mock

        def fail(img):
            ocr.last_gemini_error = "QuotaError: 429"
            return None
        with mock.patch.object(ocr, "_gemini_latex", side_effect=fail), \
             mock.patch.object(ocr, "_load_model", side_effect=ImportError):
            self.assertIsNone(ocr.recognize_image(self._img()))
        self.assertEqual(ocr.last_error, "gemini_failed_no_fallback")

    def test_installed_but_broken_model(self):
        import ocr
        from unittest import mock
        with mock.patch.object(ocr, "_gemini_latex", return_value=None), \
             mock.patch.object(ocr, "_load_model",
                               side_effect=RuntimeError("cuda")):
            self.assertIsNone(ocr.recognize_image(self._img()))
        self.assertEqual(ocr.last_error, "model_error")

    def test_success_clears_error(self):
        import ocr
        from unittest import mock
        with mock.patch.object(ocr, "_gemini_latex", return_value="3y^{2}"):
            self.assertEqual(ocr.recognize_image(self._img()), "3y**(2)")
        self.assertIsNone(ocr.last_error)
