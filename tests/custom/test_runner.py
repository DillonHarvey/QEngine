"""Tests of the test runner itself: selection, command construction and honest results."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import run


class RunnerTests(unittest.TestCase):
    def test_registry_and_selection(self):
        self.assertEqual(len(run.CASES), len(run.INDEX))
        self.assertTrue(all(c.suite == "cpu" for c in run.select([], None)))
        self.assertEqual([c.name for c in run.select(["token-cache"], None)], ["token-cache"])
        self.assertTrue(all(c.suite == "native" for c in run.select([], "native")))
        for c in run.CASES:
            if c.kind == "ctest":
                self.assertTrue((run.HERE / (c.script + ".cpp")).is_file(), c.name)
            else:
                self.assertTrue((run.HERE / c.script).is_file(), c.name)
        for names, suite in ((["missing"], None), (["adapter", "adapter"], None), (["adapter"], "cpu")):
            with self.assertRaises(ValueError):
                run.select(names, suite)

    def test_skip_and_failure_never_pass(self):
        for code, out, expected in ((0, "OK", "PASS"), (1, "OK", "FAIL"),
                                     (77, "", "SKIP"), (0, "OK (skipped=1)", "PARTIAL"),
                                     (0, "SKIP native test", "PARTIAL"), (0, "***Skipped", "PARTIAL"),
                                     (0, "part 2 skipped: no tokenizer", "PARTIAL"),
                                     (0, "ok, parts 2 and 4 SKIPPED (no tokenizer)", "PARTIAL"),
                                     (1, "part 2 skipped: no tokenizer", "FAIL"),
                                     (0, "OK (skipped=0)", "PASS")):
            self.assertEqual(run.classify(code, out), expected)

    def test_native_exact_selection(self):
        configure, build, ctest = run.commands(run.INDEX["hybrid-kv"], Path("build"), "Release")
        self.assertIn("-S", configure)
        self.assertEqual(build[-1], "custom_kv_hybrid_unit")
        self.assertIn("^custom_kv_hybrid_unit$", ctest)
        self.assertIn("--no-tests=error", ctest)

    def test_actual_subprocess_failure_and_timeout(self):
        for code, expected in (("print('ok')", "PASS"), ("raise SystemExit(3)", "FAIL"),
                               ("import time; time.sleep(3)", "TIMEOUT")):
            result = run.execute([sys.executable, "-c", code], run.ROOT, 1)
            self.assertEqual(result["status"], expected)
        self.assertEqual(run.execute(["qe-no-such-executable-98bb"], run.ROOT, 1)["status"], "BLOCKED")

    def test_report_and_fail_fast(self):
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()):
            path = Path(d) / "report.json"
            failed = {"name": "adapter", "suite": "cpu", "status": "FAIL", "seconds": 0, "steps": []}
            with patch.object(run, "run_case", return_value=failed) as called:
                self.assertEqual(run.main(["adapter", "completion", "--fail-fast", "--report", str(path)]), 1)
                self.assertEqual(called.call_count, 1)
            report = json.loads(path.read_text())
            self.assertEqual(report["counts"]["FAIL"], 1)
            self.assertEqual(report["not_run"], ["completion"])

    def test_live_and_full_access_are_opt_in(self):
        for args in (["live-model-probe"], ["host-full-access-patch"],
                     ["host-native-patch", "--", "--full-access"]):
            with self.subTest(args=args), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                run.main(args)


if __name__ == "__main__":
    unittest.main()
