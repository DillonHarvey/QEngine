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
from codex_host_version import HostVersionBlocked, require_host_version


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

    def test_codex_version_gate(self):
        with patch("codex_host_version.subprocess.check_output", return_value="codex-cli 0.175.0\n"):
            self.assertEqual(require_host_version("codex", "auto"), "0.175.0")
            self.assertEqual(require_host_version("codex", "0.175.0"), "0.175.0")
            with self.assertRaisesRegex(HostVersionBlocked, "Expected Codex 0.174.0"):
                require_host_version("codex", "0.174.0")
        with patch("codex_host_version.subprocess.check_output", return_value="codex-cli 0.176.0"):
            with self.assertRaisesRegex(HostVersionBlocked, "not in the automatic"):
                require_host_version("codex", "auto")
            self.assertEqual(require_host_version("codex", "0.176.0"), "0.176.0")
        with self.assertRaises(HostVersionBlocked):
            require_host_version(None, "auto")
        with patch("codex_host_version.subprocess.check_output", return_value="bad"):
            with self.assertRaises(HostVersionBlocked):
                require_host_version("codex", "auto")
        self.assertEqual(run.classify(2, "BLOCKED: Expected Codex 0.174.0, found 0.175.0"), "BLOCKED")
        self.assertEqual(run.classify(1, "native patch assertion failed"), "FAIL")

    def test_version_option_propagation(self):
        passed = {"name": "host", "suite": "host", "status": "PASS", "seconds": 0, "steps": []}
        with patch.object(run, "run_case", return_value=passed) as called, contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(run.main(["--suite", "host", "--codex-version", "0.175.0"]), 0)
            self.assertEqual(len(called.call_args_list), 7)
            for call in called.call_args_list:
                self.assertEqual(call.args[-1], ["--expect-version", "0.175.0"])
            self.assertEqual(run.main(["host-native-patch"]), 0)
            self.assertEqual(called.call_args.args[-1], ["--expect-version", "auto"])
            self.assertEqual(run.main(["host-full-access-patch", "--allow-full-access", "--codex-version", "0.175.0"]), 0)
            self.assertEqual(called.call_args.args[-1], ["--expect-version", "0.175.0"])
            self.assertEqual(run.main(["host-cli", "--", "--expect-version", "0.175.0"]), 0)
            self.assertEqual(called.call_args.args[-1], ["--expect-version", "0.175.0"])
            self.assertEqual(run.main(["adapter"]), 0)
            self.assertEqual(called.call_args.args[-1], [])
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            run.main(["host-full-access-patch", "--codex-version", "0.175.0"])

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
