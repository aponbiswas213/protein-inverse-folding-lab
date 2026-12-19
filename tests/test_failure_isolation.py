"""Tests for streamlit_app/failure_isolation.py (pure stdlib helpers).

Run:  .venv/bin/python -m pytest streamlit_app/tests/test_failure_isolation.py
  or: .venv/bin/python -m unittest streamlit_app.tests.test_failure_isolation
No Streamlit/NumPy needed: the helpers must work when optional deps do not.
"""
import json
import os
import sys
import tempfile
import unittest
import urllib.error

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from failure_isolation import (  # noqa: E402
    BoundedCache, LazyLoader, LoadStatus, cache_key, classify_exception,
    load_json_file, optional_asset, require_keys, safe_load, timed_load,
    user_message,
)


class TestClassify(unittest.TestCase):
    def test_missing_asset_and_dependency_are_unavailable(self):
        for exc in (FileNotFoundError("x.npz"), ImportError("skimage"),
                    ModuleNotFoundError("scipy"), PermissionError("x"),
                    ConnectionRefusedError(), TimeoutError(),
                    urllib.error.URLError("dns")):
            self.assertIs(classify_exception(exc), LoadStatus.UNAVAILABLE, exc)

    def test_corrupt_and_unexpected_are_errors(self):
        for exc in (ValueError("bad"), KeyError("verts"),
                    json.JSONDecodeError("x", "doc", 0), RuntimeError("boom")):
            self.assertIs(classify_exception(exc), LoadStatus.ERROR, exc)

    def test_http_4xx_unavailable_5xx_error(self):
        e404 = urllib.error.HTTPError("u", 404, "no", {}, None)
        e503 = urllib.error.HTTPError("u", 503, "down", {}, None)
        self.assertIs(classify_exception(e404), LoadStatus.UNAVAILABLE)
        self.assertIs(classify_exception(e503), LoadStatus.ERROR)


class TestSafeLoad(unittest.TestCase):
    def test_success(self):
        r = safe_load("Library index", lambda: [1, 2])
        self.assertTrue(r.ok)
        self.assertEqual(r.value, [1, 2])
        self.assertEqual(r.user_message(), "")
        self.assertIsNotNone(r.elapsed_s)

    def test_missing_is_unavailable_not_error_and_no_fake_value(self):
        def boom():
            raise FileNotFoundError("assets/library/P02788.npz")
        r = safe_load("Lactoferrin library entry", boom)
        self.assertIs(r.status, LoadStatus.UNAVAILABLE)
        self.assertIsNone(r.value)
        self.assertFalse(r.used_fallback)
        self.assertIn("unavailable", r.user_message())
        self.assertIn("rest of the platform still works", r.user_message())

    def test_corrupt_is_error_with_detail(self):
        def boom():
            raise ValueError("truncated npz")
        r = safe_load("Surface mesh", boom)
        self.assertIs(r.status, LoadStatus.ERROR)
        self.assertEqual(r.error_type, "ValueError")
        self.assertIn("failed unexpectedly", r.user_message())
        self.assertIn("truncated npz", r.user_message())

    def test_fallback_never_masquerades_as_success(self):
        r = safe_load("L4 offsets", lambda: 1 / 0, fallback={})
        self.assertFalse(r.ok)
        self.assertTrue(r.used_fallback)
        self.assertEqual(r.unwrap_or({"x": 1}), {})  # fallback, not default
        self.assertNotEqual(r.user_message(), "")

    def test_domain_unavailable_exceptions(self):
        class RetrievalError(Exception):
            pass
        def boom():
            raise RetrievalError("no AlphaFold model for X")
        r = safe_load("AlphaFold fetch", boom,
                      unavailable_exceptions=(RetrievalError,))
        self.assertIs(r.status, LoadStatus.UNAVAILABLE)
        # Without the declaration the same exception is an error: the
        # call site, not this module, decides what is "expected".
        r2 = safe_load("AlphaFold fetch", boom)
        self.assertIs(r2.status, LoadStatus.ERROR)

    def test_keyboard_interrupt_not_swallowed(self):
        with self.assertRaises(KeyboardInterrupt):
            safe_load("x", lambda: (_ for _ in ()).throw(KeyboardInterrupt()))

    def test_timed_load_records_elapsed(self):
        r = timed_load("GNN", lambda: sum(range(1000)))
        self.assertTrue(r.ok)
        self.assertGreaterEqual(r.elapsed_s, 0.0)
        self.assertEqual(r.to_dict()["status"], "ok")
        self.assertNotIn("value", r.to_dict())


class TestAssetHelpers(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_load_json_missing_vs_corrupt_vs_ok(self):
        missing = load_json_file(os.path.join(self.tmp.name, "no.json"),
                                 "Results summary")
        self.assertIs(missing.status, LoadStatus.UNAVAILABLE)

        bad = os.path.join(self.tmp.name, "bad.json")
        with open(bad, "w") as fh:
            fh.write("{not json")
        self.assertIs(load_json_file(bad, "Results summary").status,
                      LoadStatus.ERROR)

        good = os.path.join(self.tmp.name, "good.json")
        with open(good, "w") as fh:
            json.dump({"a": 1}, fh)
        r = load_json_file(good, "Results summary")
        self.assertTrue(r.ok)
        self.assertEqual(r.value, {"a": 1})

    def test_optional_asset(self):
        missing = optional_asset(os.path.join(self.tmp.name, "fig.png"),
                                 "L3 figure")
        self.assertIs(missing.status, LoadStatus.UNAVAILABLE)
        empty = os.path.join(self.tmp.name, "empty.png")
        open(empty, "w").close()
        self.assertIs(optional_asset(empty, "L3 figure").status,
                      LoadStatus.UNAVAILABLE)
        real = os.path.join(self.tmp.name, "real.png")
        with open(real, "wb") as fh:
            fh.write(b"\x89PNG")
        r = optional_asset(real, "L3 figure")
        self.assertTrue(r.ok)
        self.assertEqual(r.value, real)

    def test_require_keys(self):
        ok = require_keys({"verts": 1, "faces": 2}, ["verts", "faces"], "Mesh")
        self.assertTrue(ok.ok)
        bad = require_keys({"verts": 1}, ["verts", "faces", "colors"], "Mesh")
        self.assertIs(bad.status, LoadStatus.ERROR)
        self.assertIn("faces", bad.detail)
        self.assertIn("colors", bad.detail)


class TestCacheKey(unittest.TestCase):
    def test_deterministic_and_order_insensitive(self):
        a = cache_key("P02788", {"chain": "A", "lo": 0}, namespace="protein")
        b = cache_key("P02788", {"lo": 0, "chain": "A"}, namespace="protein")
        self.assertEqual(a, b)
        self.assertTrue(a.startswith("protein:"))

    def test_distinguishes_inputs_and_versions(self):
        self.assertNotEqual(cache_key("P02788", 0), cache_key("P02788", 1))
        self.assertNotEqual(cache_key("x", version=1), cache_key("x", version=2))
        self.assertNotEqual(cache_key(0.3), cache_key(0.30000000004))

    def test_bytes_digested_not_embedded(self):
        key = cache_key(b"\x00\x01secret-upload-bytes", namespace="upload")
        self.assertNotIn("secret", key)
        self.assertEqual(key, cache_key(b"\x00\x01secret-upload-bytes",
                                        namespace="upload"))


class TestLazyLoader(unittest.TestCase):
    def test_nothing_loads_until_get_and_success_cached(self):
        calls = []
        lazy = LazyLoader("GNN weights", lambda: calls.append(1) or {"w": 1})
        self.assertEqual(calls, [])
        self.assertFalse(lazy.is_loaded)
        self.assertIsNone(lazy.peek())
        self.assertEqual(lazy.get().value, {"w": 1})
        self.assertEqual(lazy.get().value, {"w": 1})
        self.assertEqual(lazy.load_count, 1)
        self.assertTrue(lazy.is_loaded)

    def test_failure_not_cached_by_default_then_recovers(self):
        state = {"fail": True}
        def loader():
            if state["fail"]:
                raise FileNotFoundError("gnn_weights.npz")
            return "weights"
        lazy = LazyLoader("GNN weights", loader)
        self.assertIs(lazy.get().status, LoadStatus.UNAVAILABLE)
        state["fail"] = False
        self.assertTrue(lazy.get().ok)
        self.assertEqual(lazy.load_count, 2)

    def test_cache_failure_opt_in_and_reset(self):
        lazy = LazyLoader("Optional dep", lambda: (_ for _ in ()).throw(
            ImportError("skimage")), cache_failure=True)
        lazy.get(); lazy.get()
        self.assertEqual(lazy.load_count, 1)
        lazy.reset()
        lazy.get()
        self.assertEqual(lazy.load_count, 2)

    def test_value_or_default(self):
        lazy = LazyLoader("x", lambda: 1 / 0)
        self.assertEqual(lazy.value_or("fallback"), "fallback")


class TestBoundedCache(unittest.TestCase):
    def test_lru_eviction_bounds_growth(self):
        cache = BoundedCache(max_entries=2)
        for acc in ("P00698", "P02788", "P02768"):
            r = cache.get_or_load(acc, f"Protein {acc}", lambda a=acc: {"acc": a})
            self.assertTrue(r.ok)
        self.assertEqual(len(cache), 2)
        self.assertNotIn("P00698", cache)       # least recently used evicted
        self.assertEqual(cache.keys(), ["P02788", "P02768"])

    def test_hit_does_not_reload_and_refreshes_recency(self):
        cache = BoundedCache(max_entries=2)
        calls = []
        load = lambda: calls.append(1) or "P"  # noqa: E731
        cache.get_or_load("a", "A", load)
        cache.get_or_load("b", "B", load)
        cache.get_or_load("a", "A", load)       # hit: no reload, 'a' now newest
        self.assertEqual(len(calls), 2)
        cache.get_or_load("c", "C", load)
        self.assertEqual(cache.keys(), ["a", "c"])

    def test_failed_load_returned_not_cached(self):
        cache = BoundedCache(max_entries=2)
        r = cache.get_or_load("x", "X", lambda: (_ for _ in ()).throw(
            FileNotFoundError("x.npz")))
        self.assertIs(r.status, LoadStatus.UNAVAILABLE)
        self.assertEqual(len(cache), 0)

    def test_invalid_capacity(self):
        with self.assertRaises(ValueError):
            BoundedCache(max_entries=0)


class TestUserMessage(unittest.TestCase):
    def test_unavailable_and_error_wording_differ(self):
        un = user_message("ΔΔG head", LoadStatus.UNAVAILABLE,
                          hint="Use a library protein instead.")
        er = user_message("ΔΔG head", LoadStatus.ERROR, detail="KeyError: 'x'")
        self.assertIn("unavailable", un)
        self.assertIn("Use a library protein", un)
        self.assertIn("failed unexpectedly", er)
        self.assertIn("no result is shown", er)
        self.assertEqual(user_message("ΔΔG head", LoadStatus.OK), "")


if __name__ == "__main__":
    unittest.main()
