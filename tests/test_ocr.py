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


class _NoKeysMixin:
    """Tests must never hit a real API, even if the developer has keys set."""

    def setUp(self):
        from unittest import mock
        p = mock.patch.dict("os.environ", {}, clear=False)
        p.start()
        self.addCleanup(p.stop)
        import os
        for k in ("GEMINI_API_KEY", "XAI_API_KEY", "GROK_API_KEY",
                  "GEMINI_MODEL", "XAI_MODEL"):
            os.environ.pop(k, None)


class TestGeminiEngine(_NoKeysMixin, unittest.TestCase):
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
            self.assertEqual(_gemini_latex(self._img()), (None, None))

    def test_default_models_are_not_the_retired_one(self):
        import os
        from unittest import mock
        from ocr import gemini_models
        with mock.patch.dict("os.environ", {}, clear=False):
            os.environ.pop("GEMINI_MODEL", None)
            self.assertNotIn("gemini-2.5-flash", gemini_models())
            os.environ["GEMINI_MODEL"] = "a-model, b-model"
            self.assertEqual(gemini_models(), ("a-model", "b-model"))

    def test_gemini_result_is_used_and_converted(self):
        import ocr
        from unittest import mock
        with mock.patch.object(ocr, "_gemini_latex",
                               return_value=(r"\frac{x^{2}}{2}", None)), \
             mock.patch.object(ocr, "_load_model") as pix:
            res = ocr.recognize(self._img())
        self.assertEqual(res.text, "((x**(2))/(2))")
        self.assertEqual(res.engine, "gemini")
        self.assertIsNone(res.error)
        pix.assert_not_called()  # heavy model never loaded

    def test_falls_back_to_pix2tex_when_gemini_fails(self):
        import ocr
        from unittest import mock
        fake = mock.Mock(return_value="3y^{2}")
        with mock.patch.object(ocr, "_gemini_latex",
                               return_value=(None, "quota")), \
             mock.patch.object(ocr, "_load_model", return_value=fake):
            res = ocr.recognize(self._img())
        self.assertEqual(res.text, "3y**(2)")
        self.assertEqual(res.engine, "pix2tex")

    def test_model_chain_tries_next_model(self):
        import ocr
        import sys
        import types
        from unittest import mock
        calls = []

        class FakeModels:
            def generate_content(self, model, contents):
                calls.append(model)
                if model == "bad-model":
                    raise RuntimeError("404 model not found")
                return types.SimpleNamespace(text="$3y^{2}$")

        class FakeClient:
            def __init__(self, api_key):
                self.models = FakeModels()

        fake_genai = types.SimpleNamespace(Client=FakeClient)
        fake_google = types.ModuleType("google")
        fake_google.genai = fake_genai
        env = {"GEMINI_API_KEY": "k", "GEMINI_MODEL": "bad-model,good-model"}
        with mock.patch.dict("os.environ", env), \
             mock.patch.dict(sys.modules, {"google": fake_google,
                                           "google.genai": fake_genai}):
            latex, err = ocr._gemini_latex(self._img())
        self.assertEqual(latex, "3y^{2}")
        self.assertEqual(calls, ["bad-model", "good-model"])


class TestOcrFailureReasons(_NoKeysMixin, unittest.TestCase):
    """F-09 / N-05: the UI can tell WHY recognition failed, and the
    answer travels in a returned object, never in shared module state."""

    def _img(self):
        from PIL import Image, ImageDraw
        img = Image.new("RGB", (400, 300), "white")
        ImageDraw.Draw(img).rectangle([150, 120, 250, 160], fill="black")
        return img

    def test_bad_image_bytes(self):
        import ocr
        res = ocr.recognize(b"not an image")
        self.assertIsNone(res.text)
        self.assertEqual(res.error, "image_error")

    def test_no_engine(self):
        import ocr
        from unittest import mock
        with mock.patch.object(ocr, "_gemini_latex",
                               return_value=(None, None)), \
             mock.patch.object(ocr, "_load_model", side_effect=ImportError):
            res = ocr.recognize(self._img())
        self.assertEqual(res.error, "no_engine")

    def test_gemini_failed_and_no_fallback(self):
        import ocr
        from unittest import mock
        with mock.patch.object(ocr, "_gemini_latex",
                               return_value=(None, "QuotaError: 429")), \
             mock.patch.object(ocr, "_load_model", side_effect=ImportError):
            res = ocr.recognize(self._img())
        self.assertEqual(res.error, "cloud_failed_no_fallback")
        self.assertEqual(res.gemini_error, "QuotaError: 429")

    def test_installed_but_broken_model(self):
        import ocr
        from unittest import mock
        with mock.patch.object(ocr, "_gemini_latex",
                               return_value=(None, None)), \
             mock.patch.object(ocr, "_load_model",
                               side_effect=RuntimeError("cuda")):
            res = ocr.recognize(self._img())
        self.assertEqual(res.error, "model_error")

    def test_dropped_commands_travel_with_the_result(self):
        import ocr
        from unittest import mock
        # _load_model is mocked out: with a real pix2tex installed, its
        # clean reading would legitimately beat the dropped-symbol
        # cloud reading, and the dropped list under test is Gemini's.
        with mock.patch.object(ocr, "_gemini_latex",
                               return_value=(r"\foo{3}+x", None)), \
             mock.patch.object(ocr, "_load_model",
                               side_effect=ImportError):
            res = ocr.recognize(self._img())
        self.assertEqual(res.dropped, ["foo"])

    def test_no_shared_mutable_state_left(self):
        import ocr
        for name in ("last_engine", "last_error", "last_dropped",
                     "last_gemini_error", "_dropped"):
            self.assertFalse(hasattr(ocr, name), name)

    def test_concurrent_results_do_not_mix(self):
        import ocr
        from concurrent.futures import ThreadPoolExecutor
        from unittest import mock
        latexes = [r"x^{2}", r"\foo{y}", r"\sin 2x", r"\bar{z}+1"] * 6
        expected = [ocr.latex_to_plain_ex(l) for l in latexes]
        with mock.patch.object(ocr, "_gemini_latex",
                               side_effect=lambda img: (
                                   latexes[self._n.pop()], None)), \
             mock.patch.object(ocr, "_load_model",
                               side_effect=ImportError):
            self._n = list(range(len(latexes)))[::-1]
            with ThreadPoolExecutor(4) as ex:
                results = list(ex.map(
                    lambda _: ocr.recognize(self._img()), latexes))
        # every recognition's dropped list matches ITS OWN latex
        got = sorted((r.text, tuple(r.dropped)) for r in results)
        want = sorted((t_, tuple(d)) for t_, d in expected)
        self.assertEqual(got, want)


class TestGrokEngine(_NoKeysMixin, unittest.TestCase):
    """Grok (xAI) is the second cloud engine."""

    def _img(self):
        from PIL import Image, ImageDraw
        img = Image.new("RGB", (400, 300), "white")
        ImageDraw.Draw(img).rectangle([150, 120, 250, 160], fill="black")
        return img

    @staticmethod
    def _response(text):
        import json
        from unittest import mock
        body = json.dumps({"choices": [{"message": {"content": text}}]})
        resp = mock.MagicMock()
        resp.read.return_value = body.encode()
        resp.__enter__.return_value = resp
        return resp

    def test_no_key_no_call(self):
        import ocr
        self.assertEqual(ocr._grok_latex(self._img()), (None, None))

    def test_request_shape_and_parsing(self):
        import json
        import os
        import ocr
        from unittest import mock
        os.environ["XAI_API_KEY"] = "xai-test"
        with mock.patch("urllib.request.urlopen",
                        return_value=self._response("$3y^{2}$")) as op:
            latex, err = ocr._grok_latex(self._img())
        self.assertEqual((latex, err), ("3y^{2}", None))
        req = op.call_args[0][0]
        self.assertEqual(req.full_url, "https://api.x.ai/v1/chat/completions")
        self.assertEqual(req.get_header("Authorization"), "Bearer xai-test")
        self.assertIn("math-recognition", req.get_header("User-agent"))
        body = json.loads(req.data)
        self.assertEqual(body["model"], "grok-4.7")
        parts = body["messages"][0]["content"]
        self.assertEqual(parts[0]["type"], "image_url")
        self.assertTrue(parts[0]["image_url"]["url"].startswith(
            "data:image/png;base64,"))

    def test_grok_model_chain_and_http_errors(self):
        import os
        import urllib.error
        import ocr
        from unittest import mock
        os.environ["XAI_API_KEY"] = "k"
        os.environ["XAI_MODEL"] = "bad,good"
        seen = []

        def fake(req, timeout):
            import json
            m = json.loads(req.data)["model"]
            seen.append(m)
            if m == "bad":
                raise urllib.error.HTTPError(req.full_url, 404, "nf", {}, None)
            return self._response("x^{2}")
        with mock.patch("urllib.request.urlopen", side_effect=fake):
            latex, err = ocr._grok_latex(self._img())
        self.assertEqual((latex, seen), ("x^{2}", ["bad", "good"]))

    def test_grok_reports_http_error(self):
        import os
        import urllib.error
        import ocr
        from unittest import mock
        os.environ["XAI_API_KEY"] = "k"
        err_ = urllib.error.HTTPError("u", 401, "unauthorized", {}, None)
        with mock.patch("urllib.request.urlopen", side_effect=err_):
            latex, err = ocr._grok_latex(self._img())
        self.assertIsNone(latex)
        self.assertIn("HTTP 401", err)

    def test_unreadable_answer_is_a_failure(self):
        from ocr import _clean_latex
        self.assertEqual(_clean_latex("UNREADABLE"), "")
        self.assertEqual(_clean_latex(" unreadable. "), "")

    # ---- the engine chain
    def test_chain_gemini_ok_grok_never_called(self):
        import ocr
        from unittest import mock
        with mock.patch.object(ocr, "_gemini_latex",
                               return_value=("3y^{2}", None)), \
             mock.patch.object(ocr, "_grok_latex") as grok:
            res = ocr.recognize(self._img())
        self.assertEqual((res.text, res.engine), ("3y**(2)", "gemini"))
        grok.assert_not_called()

    def test_chain_falls_to_grok_when_gemini_down(self):
        import ocr
        from unittest import mock
        with mock.patch.object(ocr, "_gemini_latex",
                               return_value=(None, "gemini: HTTP 429")), \
             mock.patch.object(ocr, "_grok_latex",
                               return_value=("x^{2}-4=0", None)):
            res = ocr.recognize(self._img())
        self.assertEqual((res.text, res.engine), ("x**(2)-4=0", "grok"))
        self.assertEqual(res.gemini_error, "gemini: HTTP 429")

    def test_chain_unparseable_gemini_answer_gets_a_second_opinion(self):
        import ocr
        from unittest import mock
        with mock.patch.object(ocr, "_gemini_latex",
                               return_value=(r"x \pm 1", None)), \
             mock.patch.object(ocr, "_grok_latex",
                               return_value=("x+1", None)):
            res = ocr.recognize(self._img())
        self.assertEqual((res.text, res.engine), ("x+1", "grok"))

    def test_unparseable_cloud_answers_do_not_fall_through_to_pix2tex(self):
        """Product rule (user, 2026-12-02): pix2tex runs ONLY when every
        cloud engine produced nothing. If Gemini/Grok returned text —
        even unparseable text — that text is the (doubtful) result and
        the local model is never consulted."""
        import ocr
        from unittest import mock
        fake = mock.Mock(return_value="3y^{2}")
        with mock.patch.object(ocr, "_gemini_latex",
                               return_value=(r"3y^{\uparrow}", None)), \
             mock.patch.object(ocr, "_grok_latex",
                               return_value=(r"3y^{\uparrow}", None)), \
             mock.patch.object(ocr, "_load_model",
                               return_value=fake) as load:
            res = ocr.recognize(self._img())
        load.assert_not_called()
        self.assertEqual(res.engine, "gemini")
        self.assertTrue(res.doubtful)
        self.assertIn("uparrow", res.dropped)

    def test_uparrow_case_without_pix2tex_is_flagged_doubtful(self):
        import ocr
        from unittest import mock
        with mock.patch.object(ocr, "_gemini_latex",
                               return_value=(r"3y^{\uparrow}", None)), \
             mock.patch.object(ocr, "_grok_latex", return_value=(None, None)), \
             mock.patch.object(ocr, "_load_model", side_effect=ImportError):
            res = ocr.recognize(self._img())
        self.assertTrue(res.doubtful)
        self.assertEqual(res.engine, "gemini")
        self.assertIn("uparrow", res.dropped)

    def test_doubtful_cloud_answer_kept_and_pix2tex_not_consulted(self):
        import ocr
        from unittest import mock
        bad = mock.Mock(return_value=r"\foo{@}")
        with mock.patch.object(ocr, "_gemini_latex",
                               return_value=(r"x \pm 1", None)), \
             mock.patch.object(ocr, "_grok_latex", return_value=(None, None)), \
             mock.patch.object(ocr, "_load_model",
                               return_value=bad) as load:
            res = ocr.recognize(self._img())
        load.assert_not_called()
        self.assertEqual((res.text, res.engine), ("x±1", "gemini"))
        self.assertTrue(res.doubtful)

    def test_dropped_symbols_also_trigger_the_next_engine(self):
        import ocr
        from unittest import mock
        with mock.patch.object(ocr, "_gemini_latex",
                               return_value=(r"\foo{3}+x", None)), \
             mock.patch.object(ocr, "_grok_latex",
                               return_value=("3+x", None)):
            res = ocr.recognize(self._img())
        self.assertEqual((res.text, res.engine), ("3+x", "grok"))
        self.assertFalse(res.doubtful)

    def test_prompt_explains_superscripts(self):
        import ocr
        self.assertIn("EXPONENT", ocr._OCR_PROMPT)
        self.assertIn("uparrow", ocr._OCR_PROMPT)

    def test_chain_both_cloud_engines_fail_no_pix2tex(self):
        import ocr
        from unittest import mock
        with mock.patch.object(ocr, "_gemini_latex",
                               return_value=(None, "g-err")), \
             mock.patch.object(ocr, "_grok_latex",
                               return_value=(None, "x-err")), \
             mock.patch.object(ocr, "_load_model", side_effect=ImportError):
            res = ocr.recognize(self._img())
        self.assertEqual(res.error, "cloud_failed_no_fallback")
        self.assertEqual((res.gemini_error, res.grok_error),
                         ("g-err", "x-err"))

    def test_slow_engine_times_out_instead_of_freezing(self):
        import time
        import ocr
        from unittest import mock

        def slow(img):
            time.sleep(2)
            return "x", None
        started = time.time()
        with mock.patch.object(ocr, "OCR_TIMEOUT", 0.1), \
             mock.patch.object(ocr, "_OCR_GRACE", 0.0), \
             mock.patch.object(ocr, "_gemini_latex", side_effect=slow), \
             mock.patch.object(ocr, "_grok_latex",
                               return_value=("x+1", None)):
            res = ocr.recognize(self._img())
        self.assertLess(time.time() - started, 1.5)  # did not wait 2 s
        self.assertEqual((res.text, res.engine), ("x+1", "grok"))
        self.assertIn("timed out", res.gemini_error)

    def test_cloud_image_is_downscaled(self):
        from PIL import Image
        import ocr
        big = Image.new("RGB", (3000, 1500), "white")
        small = ocr._cloud_image(big)
        self.assertEqual(max(small.size), ocr.MAX_CLOUD_SIDE)

    def test_available_engines_reports_keys(self):
        import os
        import ocr
        os.environ["XAI_API_KEY"] = "k"
        eng = ocr.available_engines()
        self.assertTrue(eng["grok"])
        self.assertFalse(eng["gemini"])


class TestEngineSelection(_NoKeysMixin, unittest.TestCase):
    """recognize(engines=...) restricts the chain — the app's
    "try another engine" button re-reads an image with ONE engine."""

    def _img(self):
        from PIL import Image, ImageDraw
        img = Image.new("RGB", (400, 300), "white")
        ImageDraw.Draw(img).rectangle([150, 120, 250, 160], fill="black")
        return img

    def test_grok_only_never_calls_gemini(self):
        import ocr
        from unittest import mock
        with mock.patch.object(ocr, "_gemini_latex") as gem, \
             mock.patch.object(ocr, "_grok_latex",
                               return_value=("x+2", None)):
            res = ocr.recognize(self._img(), engines=("grok",))
        gem.assert_not_called()
        self.assertEqual((res.text, res.engine), ("x+2", "grok"))

    def test_pix2tex_only_never_calls_cloud(self):
        import ocr
        from unittest import mock
        fake = mock.Mock(return_value="3y^{2}")
        with mock.patch.object(ocr, "_gemini_latex") as gem, \
             mock.patch.object(ocr, "_grok_latex") as grok, \
             mock.patch.object(ocr, "_load_model", return_value=fake):
            res = ocr.recognize(self._img(), engines=("pix2tex",))
        gem.assert_not_called()
        grok.assert_not_called()
        self.assertEqual((res.text, res.engine), ("3y**(2)", "pix2tex"))

    def test_single_engine_doubtful_does_not_fall_through(self):
        import ocr
        from unittest import mock
        fake = mock.Mock(return_value="3y^{2}")
        with mock.patch.object(ocr, "_gemini_latex",
                               return_value=(r"3y^{\uparrow}", None)), \
             mock.patch.object(ocr, "_load_model",
                               return_value=fake) as load:
            res = ocr.recognize(self._img(), engines=("gemini",))
        load.assert_not_called()  # pix2tex excluded from this re-read
        self.assertTrue(res.doubtful)
        self.assertEqual(res.engine, "gemini")

    def test_single_engine_failure_reports_error(self):
        import ocr
        from unittest import mock
        with mock.patch.object(ocr, "_grok_latex",
                               return_value=(None, "x-err")):
            res = ocr.recognize(self._img(), engines=("grok",))
        self.assertIsNone(res.text)
        self.assertEqual(res.error, "cloud_failed_no_fallback")
        self.assertEqual(res.grok_error, "x-err")


class TestGroqEngine(_NoKeysMixin, unittest.TestCase):
    """Groq is the second cloud engine (free tier, GROQ_API_KEY)."""

    def _img(self):
        from PIL import Image, ImageDraw
        img = Image.new("RGB", (400, 300), "white")
        ImageDraw.Draw(img).rectangle([150, 120, 250, 160], fill="black")
        return img

    @staticmethod
    def _response(text):
        import json
        from unittest import mock
        body = json.dumps({"choices": [{"message": {"content": text}}]})
        resp = mock.MagicMock()
        resp.read.return_value = body.encode()
        resp.__enter__.return_value = resp
        return resp

    def test_no_key_no_call(self):
        import ocr
        self.assertEqual(ocr._groq_latex(self._img()), (None, None))

    def test_request_shape_and_parsing(self):
        import json
        import os
        import ocr
        from unittest import mock
        os.environ["GROQ_API_KEY"] = "gsk-test"
        with mock.patch("urllib.request.urlopen",
                        return_value=self._response("$x+2$")) as op:
            latex, err = ocr._groq_latex(self._img())
        self.assertEqual((latex, err), ("x+2", None))
        req = op.call_args[0][0]
        self.assertEqual(req.full_url,
                         "https://api.groq.com/openai/v1/chat/completions")
        self.assertEqual(req.get_header("Authorization"),
                         "Bearer gsk-test")
        body = json.loads(req.data)
        self.assertEqual(body["model"], ocr.DEFAULT_GROQ_MODELS[0])

    def test_chain_gemini_down_groq_used_grok_skipped(self):
        import ocr
        from unittest import mock
        with mock.patch.object(ocr, "_gemini_latex",
                               return_value=(None, "gemini: HTTP 429")), \
             mock.patch.object(ocr, "_groq_latex",
                               return_value=("x^{2}-4=0", None)), \
             mock.patch.object(ocr, "_grok_latex") as grok:
            res = ocr.recognize(self._img())
        self.assertEqual((res.text, res.engine), ("x**(2)-4=0", "groq"))
        self.assertEqual(res.gemini_error, "gemini: HTTP 429")
        grok.assert_not_called()

    def test_available_engines_reports_groq(self):
        import os
        import ocr
        os.environ["GROQ_API_KEY"] = "k"
        self.assertTrue(ocr.available_engines()["groq"])
