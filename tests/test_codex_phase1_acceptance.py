"""A plausible final answer alone cannot pass the real file-edit gate."""
from pathlib import Path
import sys
import json
import tempfile
import time
import unittest
from unittest.mock import patch
from codex_phase1_acceptance import (fixture, verify_edit, stress_patch, stress_payload, OLD, NEW,
                                     live_stop_reason, run_cli_bounded, file_state, host_result_signals,
                                     case_workspace, capture_scripted_host, apply_scripted_evidence,
                                     fixture_cli_args, fixture_permission_settings, scripted_exec_source, preflight_code)


class FileEditAcceptanceTests(unittest.TestCase):
    def test_full_access_is_explicit_scripted_native_only(self):
        workspace = Path("workspace")
        normal = fixture_cli_args("codex", workspace, [])
        full = fixture_cli_args("codex", workspace, [], full_access=True)
        self.assertEqual(normal[normal.index("--sandbox") + 1], "workspace-write")
        self.assertEqual(full[full.index("--sandbox") + 1], "danger-full-access")
        self.assertNotIn("--add-dir", full)
        self.assertEqual(full[full.index("--cd") + 1], str(workspace))
        self.assertEqual(fixture_permission_settings(None, False, False, True, "nt"),
                         ({"windows.sandbox": "unelevated"}, "unelevated"))
        self.assertEqual(fixture_permission_settings(None, True, True, True, "nt"), ({}, "not_requested"))
        for scripted, native_patch in ((False, True), (True, False), (False, False)):
            with self.assertRaises(ValueError):
                fixture_permission_settings(None, True, scripted, native_patch, "nt")
        with self.assertRaises(ValueError):
            fixture_permission_settings("unelevated", True, True, True, "nt")

    def test_explicit_workspace_scope_and_read_probe(self):
        with tempfile.TemporaryDirectory() as parent:
            with case_workspace({}, parent=parent) as tmp:
                root = Path(tmp).resolve()
                self.assertEqual(root.parent, Path(parent).resolve())
                workspace = root / "workspace with spaces"
                workspace.mkdir()
                (workspace / "qwen.config.toml").write_bytes(fixture("0123456789abcdef"))
                args = fixture_cli_args("codex", workspace, [])
                self.assertEqual(args[args.index("--cd") + 1], str(workspace))
                self.assertEqual(args[args.index("--add-dir") + 1], str(workspace))
                self.assertEqual(args[args.index("--sandbox") + 1], "workspace-write")
                code = preflight_code(workspace)
                self.assertNotIn(str(workspace), code)
                source = scripted_exec_source(code, workspace)
                tool_args = json.loads(source.removeprefix("text(await tools.exec_command(").removesuffix("));"))
                self.assertEqual(tool_args["workdir"], str(workspace))
                import subprocess
                result = subprocess.run([sys.executable, "-c", code], cwd=workspace,
                                        capture_output=True, text=True, check=True)
                record = {}
                apply_scripted_evidence(record, {"call_p0_preflight": result.stdout})
                for key in ("cwd_matches", "relative_target_visible", "absolute_target_visible", "original_readable"):
                    self.assertIs(record["host_preflight_" + key], True)
                self.assertNotIn("server_observed_preflight_output", record)
            self.assertFalse(root.exists())

    def test_permission_error_does_not_discard_case(self):
        record = {"passed": True, "harness_stage": "transcript_read", "host_evidence": True}
        with case_workspace(record):
            raise PermissionError(13, "private path")
        self.assertFalse(record["passed"])
        self.assertTrue(record["host_evidence"])
        self.assertEqual(record["harness_errors"], [{"stage": "transcript_read", "type": "PermissionError", "errno": 13}])
        with patch.object(Path, "read_bytes", side_effect=PermissionError(13, "private path")):
            self.assertEqual(file_state(Path("fixture"), b"expected"), "permission_denied")

    def test_server_evidence_survives_unreadable_transcript(self):
        evidence = {}
        capture_scripted_host({"messages": [{"role": "tool", "tool_call_id": "call_p0_patch",
                                            "content": "sandbox: access is denied"}]}, evidence)
        record = {}
        apply_scripted_evidence(record, evidence)
        self.assertEqual(record["server_observed_patch_signals"], ["permission_or_access_denied", "sandbox"])
        self.assertNotIn("server_observed_patch_output", record)
        apply_scripted_evidence(record, evidence, host_details=True)
        self.assertEqual(record["server_observed_patch_output"], "sandbox: access is denied")

    def test_host_signals_and_file_states(self):
        self.assertEqual(host_result_signals("Access is denied (os error 5)"), {"permission_or_access_denied"})
        self.assertEqual(host_result_signals("unrelated private string"), set())
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.txt"
            self.assertEqual(file_state(path, b"new\n", b"old\n"), "missing")
            for actual, state in [(b"old\n", "unchanged"), (b"new\r\n", "line_endings_only"),
                                  (b"new\n", "exact"), (b"other", "different")]:
                path.write_bytes(actual)
                self.assertEqual(file_state(path, b"new\n", b"old\n"), state)

    def test_live_stop_classifies_reported_failures(self):
        before = {"instance_id": "one", "requests": 100, "generated_tokens": 1000}
        self.assertIsNone(live_stop_reason(before, before, "http", 12, 16384))
        for fields, expected in [
            ({"instance_id": "two"}, "server_restarted"),
            ({"websocket_requests": 1}, "transport_mismatch_or_concurrent_traffic"),
            ({"invalid_tool_attempts": 1}, "model_envelope_or_adapter_validation"),
            ({"requests": 112}, "request_budget_reached"),
            ({"generated_tokens": 17384}, "generated_token_budget_reached"),
        ]:
            self.assertEqual(live_stop_reason(before, dict(before, **fields), "http", 12, 16384), expected)

    def test_bounded_child_retains_partial_events(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            started = time.monotonic()
            code = "import time; print('{\"type\":\"started\"}', flush=True); time.sleep(60)"
            _, events, stop = run_cli_bounded([sys.executable, "-c", code], "", root, root / "home", root, 2)
            self.assertEqual(stop, "wall_timeout")
            self.assertEqual(events, [{"type": "started"}])
            self.assertLess(time.monotonic() - started, 15)


    def test_native_patch_fixture_and_byte_gate(self):
        tag = "abcdef0123456789"
        original = fixture(tag)
        for large in (False, True):
            payload = stress_payload(large)
            patch = stress_patch(large)
            lines = patch.split("*** Add File: payload.txt\n", 1)[1].removesuffix("*** End Patch\n").splitlines(keepends=True)
            self.assertEqual("".join(line[1:] for line in lines).encode(), payload)
            if large:
                self.assertGreater(len(payload), 32768)
            with tempfile.TemporaryDirectory() as tmp:
                workspace = Path(tmp)
                (workspace / "qwen.config.toml").write_bytes(original.replace(OLD, NEW, 1))
                (workspace / "untouched.txt").write_bytes(b"unrelated file\n")
                (workspace / "payload.txt").write_bytes(payload)
                verify_edit(workspace, original, tag, "VERIFIED " + tag, payload)
                (workspace / "payload.txt").write_bytes(payload[:-1])
                with self.assertRaisesRegex(AssertionError, "byte-for-byte"):
                    verify_edit(workspace, original, tag, "VERIFIED " + tag, payload)

    def test_verification_checks_real_file_and_confirmation(self):
        tag = "abcdef0123456789"
        original = fixture(tag)
        with tempfile.TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            target, untouched = workspace / "qwen.config.toml", workspace / "untouched.txt"
            target.write_bytes(original)
            untouched.write_bytes(b"unrelated file\n")
            with self.assertRaisesRegex(AssertionError, "not changed"):
                verify_edit(workspace, original, tag, "VERIFIED " + tag)
            target.write_bytes(original.replace(OLD, NEW, 1))
            with self.assertRaisesRegex(AssertionError, "confirmation"):
                verify_edit(workspace, original, tag, "Done")
            verify_edit(workspace, original, tag, "VERIFIED " + tag)
            target.write_bytes(original.replace(OLD, NEW, 1).replace(b"max_depth = 1", b"max_depth = 2"))
            with self.assertRaisesRegex(AssertionError, "not changed"):
                verify_edit(workspace, original, tag, "VERIFIED " + tag)
            target.write_bytes(original.replace(OLD, NEW, 1))
            untouched.write_bytes(b"changed")
            with self.assertRaisesRegex(AssertionError, "Unrelated"):
                verify_edit(workspace, original, tag, "VERIFIED " + tag)


if __name__ == "__main__":
    unittest.main()
