"""A plausible final answer alone cannot pass the real file-edit gate."""
from pathlib import Path
import tempfile
import unittest
from codex_phase1_acceptance import fixture, verify_edit, stress_patch, stress_payload, OLD, NEW


class FileEditAcceptanceTests(unittest.TestCase):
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
