"""CPU regressions for task-local Codex repetition evidence."""
import copy
import json
import os
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".." , "..", "server"))
from codex_repetition import repetition_report, host_rejection_report, MAX_BATCH_CHARS


class RepetitionTests(unittest.TestCase):
    def setUp(self):
        self.history = [{"role": "user", "content": "Fix the workspace"}]
        self.i = 0
        self.env = patch.dict(os.environ, {"QE_CODEX_REPETITION_GUIDANCE": "1",
                                          "QE_CODEX_PROGRESS_GUIDANCE": "1"})
        self.env.start()
        self.addCleanup(self.env.stop)

    def turn(self, name, args, output, *, state=None, caption=None, reasoning=None):
        self.i += 1
        cid = "call_" + str(self.i)
        self.history.extend([
            {"role": "assistant", "phase": "commentary", "content": caption,
             "reasoning_content": reasoning,
             "tool_calls": [{"id": cid, "function": {"name": name, "arguments": json.dumps(args)}}]},
            {"role": "tool", "tool_call_id": cid, "content": output,
             "_qe_codex_result_state": state or {}},
        ])
        return repetition_report(self.history)

    def shell(self, cmd, output, **kw):
        return self.turn("exec_command", {"cmd": cmd, "workdir": "workspace"}, output, **kw)

    def kinds(self, report):
        return dict(report.findings)

    def test_exact_command_and_backoff(self):
        for i in range(1, 13):
            r = self.shell("python probe.py", "identical")
            self.assertEqual("command" in self.kinds(r), i in (3, 6, 12))
        self.assertNotIn("command", self.kinds(self.shell("python probe.py", "changed")))

    def test_opaque_command_cycle(self):
        for i in range(3):
            r = self.shell("python probe_a.py", "same a")
            self.assertEqual("command" in self.kinds(r), i == 2)
            r = self.shell("python probe_b.py", "same b")
            self.assertEqual("command" in self.kinds(r), i == 2)

    def test_read_aliases_and_shell_envelopes(self):
        for i, cmd in enumerate(("cat config.toml", "Get-Content -LiteralPath config.toml -Raw", "cat config.toml")):
            output = f"Chunk ID: chunk{i}\nWall time: 0.{i} seconds\nProcess exited with code 0\nFinal output:\nvalue = 5\n"
            r = self.shell(cmd, output)
        self.assertEqual(self.kinds(r)["read"], 3)
        self.assertNotIn("read", self.kinds(self.shell("cat config.toml", "value = 6\n")))
        self.assertNotIn("read", self.kinds(self.shell("cat other.toml", "value = 5\n")))

    def test_native_javascript_wrappers(self):
        for i, cmd in enumerate(("cat config.toml", "Get-Content config.toml -Raw", "cat config.toml")):
            src = 'const r = await tools.exec_command({cmd:' + json.dumps(cmd) + ',workdir:"workspace"}); text(r);'
            result = {"chunk_id": str(i), "wall_time_seconds": i / 100, "exit_code": 0,
                      "output": "same file", "session_id": None, "original_token_count": 2}
            r = self.turn("exec", {"input": src},
                          f"Script completed\nWall time 0.{i} seconds\nOutput:\n\n" + json.dumps(result))
        self.assertEqual(self.kinds(r)["read"], 3)
        for i in range(3):
            r = self.turn("exec", {"input": 'text(await tools.exec_command({cmd:"cat config.toml"}));'}, "other file")
        self.assertEqual(self.kinds(r)["read"], 3)

    def test_test_duration_and_mutation_invalidation(self):
        for i in range(3):
            r = self.shell("python -m pytest tests/test_api.py",
                           f"=== 3 passed in 0.{i}s ===", state={"exit_code": 0})
        self.assertEqual(self.kinds(r)["test"], 3)
        self.turn("apply_patch", {"input": "*** Update File: api.py\n+fixed"}, "Success.", state={"success": True})
        for i in range(2):
            r = self.shell("python -m pytest tests/test_api.py", "=== 3 passed in 0.1s ===", state={"exit_code": 0})
            self.assertNotIn("test", self.kinds(r))

    def test_changed_test_selection_and_results(self):
        for i in range(5):
            self.assertFalse(self.shell(f"pytest tests/test_{i}.py", "1 passed").findings)
        for i in range(5):
            self.assertFalse(self.shell("pytest", f"{i} passed").findings)

    def test_failed_edits_semantic_cause_and_target(self):
        for i in range(3):
            r = self.turn("exec", {"input": "text(await tools.apply_patch(" + json.dumps(
                f"*** Begin Patch\n*** Update File: config.toml\n-old{i}\n+new{i}\n*** End Patch") + "));"},
                f"Script failed\nWall time 0.{i} seconds\nOutput:\nScript error:\nError: failed to find expected lines at attempt {i}")
        self.assertEqual(self.kinds(r)["failed_edit"], 3)
        self.assertNotIn("failed_edit", self.kinds(self.turn("apply_patch",
            {"input": "*** Update File: other.toml\n+x"}, "Error: failed to find expected lines")))
        self.turn("apply_patch", {"input": "*** Update File: config.toml\n+x"}, "Success.")
        self.assertNotIn("failed_edit", self.kinds(self.turn("apply_patch",
            {"input": "*** Update File: config.toml\n+x"}, "Error: failed to find expected lines")))

    def test_real_host_failed_write_and_json_pending(self):
        for i in range(3):
            source = "text(await tools.apply_patch(" + json.dumps(
                f"*** Begin Patch\n*** Update File: config.toml\n-old{i}\n+new{i}\n*** End Patch") + "));"
            r = self.turn("exec", {"input": source},
                f"Script failed\nWall time 0.{i} seconds\nOutput:\n\nScript error:\n"
                f"Exit code: 1\nWall time: 0.{i} seconds\nOutput:\nFailed to write file config.toml\n")
        self.assertEqual(self.kinds(r)["failed_edit"], 3)
        for i in range(3):
            result = {"chunk_id": str(i), "wall_time_seconds": 0.2, "exit_code": None,
                      "session_id": 123, "output": "same pending output"}
            r = self.turn("exec", {"input": 'text(await tools.exec_command({cmd:"build"}));'},
                          "Script completed\nWall time 0.2 seconds\nOutput:\n\n" + json.dumps(result))
            self.assertTrue(r.polling)
            self.assertFalse(r.findings)

    def test_failed_agents_shared_cause_not_ids(self):
        for i in range(3):
            r = self.turn("spawn_agent", {"message": f"task {i}"}, f"Error: permission denied for agent {i}")
        self.assertEqual(self.kinds(r)["failed_agent"], 3)
        for i in range(4):
            r = self.turn("wait_agent", {"ids": [str(i)]}, "still waiting")
            self.assertTrue(r.polling)
            self.assertFalse(r.findings)

    def test_poll_and_transient_exempt(self):
        for i in range(8):
            for name, args, result, state in (
                ("wait", {"cell_id": "cell"}, "pending", {}),
                ("write_stdin", {"session_id": 12, "chars": ""}, "still compiling", {}),
                ("exec_command", {"cmd": "Get-Process"}, "same process", {}),
                ("exec_command", {"cmd": "build"}, "HTTP 503 service unavailable", {"exit_code": 1}),
                ("exec_command", {"cmd": "build"}, "Process running with session ID 123\n", {}),
                ("exec", {"input": "text(await tools.exec_command({cmd:\"build\"}));"},
                 "Script running with cell ID cell\nWall time 1 seconds\nOutput:\n", {}),
            ):
                r = self.turn(name, args, result, state=state,
                              caption="I need to inspect the process and check its current state.")
                self.assertTrue(r.polling)
                self.assertFalse(r.findings)

    def test_plan_completion_and_reopen(self):
        step = "Inspect configuration parser error handling"
        self.turn("update_plan", {"plan": [{"step": step, "status": "completed"}]}, "Plan updated")
        for _ in range(3):
            r = self.shell("rg parser config.py", "same matches", caption="Check configuration parser error handling")
        self.assertEqual(self.kinds(r)["resolved_investigation"], 3)
        self.turn("update_plan", {"plan": [{"step": step, "status": "in_progress"}]}, "Plan updated")
        for _ in range(3):
            r = self.shell("rg parser config.py", "same matches", caption="Check configuration parser error handling")
        self.assertNotIn("resolved_investigation", self.kinds(r))

    def test_paraphrased_commentary_and_reasoning(self):
        captions = ("I will inspect the configuration parser error handling details.",
                    "I need to review the configuration parser error handling details.",
                    "We should examine configuration parser error handling details.")
        for caption in captions:
            r = self.shell("cat config.py", "same", caption=caption,
                           reasoning="Need to check configuration parser error handling before editing.")
        self.assertEqual(self.kinds(r)["commentary"], 3)
        self.assertEqual(self.kinds(r)["reasoning"], 3)
        self.assertIn("Continue necessary polling", r.note)

    def test_short_generic_commentary_across_different_reads(self):
        for i, caption in enumerate(("I need to investigate this further.",
                                     "Let me check the details.",
                                     "I'll look into this further")):
            r = self.shell("cat file%d.txt" % i, "different evidence %d" % i,
                           caption=caption)
        self.assertEqual(self.kinds(r).get("commentary"), 3)
        self.assertIn("generic progress narration", r.note)
        self.assertNotIn("read", self.kinds(r))
        self.history.append({"role": "user", "content": "Next task"})
        self.assertNotIn("commentary", self.kinds(self.shell(
            "cat new.txt", "new", caption="I need to investigate this further.")))

    def test_unknown_mutations_and_new_tasks_clear_evidence(self):
        for _ in range(2):
            self.shell("cat file.txt", "unchanged")
        self.shell("python maybe_writes.py", "done")
        self.assertFalse(self.shell("cat file.txt", "unchanged").findings)
        self.history.append({"role": "user", "content": "Read it again"})
        for _ in range(2):
            self.assertFalse(self.shell("cat file.txt", "unchanged").findings)

    def test_result_identity_partial_and_parallel(self):
        calls = [{"id": f"p{i}", "function": {"name": "read_file", "arguments": '{"path":"a"}'}} for i in range(3)]
        self.history.append({"role": "assistant", "tool_calls": calls})
        for c in calls:
            self.history.append({"role": "tool", "tool_call_id": c["id"], "content": "same"})
            self.assertFalse(repetition_report(self.history).findings)
        for _ in range(2):
            self.turn("read_file", {"path": "b"}, "same")
        self.history.extend([{"role": "assistant", "tool_calls": [{"id": "right", "function": calls[0]["function"]}]},
                             {"role": "tool", "tool_call_id": "wrong", "content": "same"}])
        self.assertFalse(repetition_report(self.history).findings)

    def test_large_multimodal_and_pending_are_not_evidence(self):
        for result in ("x" * (MAX_BATCH_CHARS + 1), [{"type": "image_url", "image_url": {}}]):
            for _ in range(3):
                self.assertFalse(self.turn("read_file", {"path": "a"}, result).findings)
        for _ in range(3):
            self.assertFalse(self.turn("read_file", {"path": "a"}, "same", state={"status": "in_progress"}).findings)

    def test_exact_content_and_no_cross_task_leak(self):
        for output in ("a  b", "a b", "a  b"):
            self.assertFalse(self.turn("read_file", {"path": "a"}, output).findings)
        for _ in range(2):
            self.turn("read_file", {"path": "a"}, "a  b")
        before = copy.deepcopy(self.history)
        self.assertEqual(self.kinds(repetition_report(self.history))["read"], 3)
        self.assertEqual(self.history, before)
        self.assertFalse(repetition_report([{"role": "user", "content": "Another thread"}]).findings)
        with patch.dict(os.environ, {"QE_CODEX_REPETITION_GUIDANCE": "0"}):
            self.assertFalse(repetition_report(self.history).findings)

    def test_host_rejections_exact_and_varied_mcp_arguments(self):
        def rejected(i, step):
            source = "text(await tools.mcp__qe_bench__read_step(" + json.dumps(
                {"step": step, "receipt": "private-value"}) + "));"
            output = "Script completed\nWall time 0.1 seconds\nOutput:\n" + json.dumps(
                {"isError": True, "content": [{"type": "text", "text": "Rejected: wrong step or receipt."}]})
            self.turn("exec", {"input": source}, output)
            return self.history[-2]["tool_calls"][0]
        for i in range(6):
            call = rejected(i, 2)
        report = host_rejection_report(self.history)
        self.assertEqual(report.count, 6)
        self.assertEqual(report.category, "host_rejection")
        self.assertTrue(report.blocks([call], {}))
        self.assertNotIn("private-value", report.note)
        other = copy.deepcopy(call)
        other["function"]["arguments"] = json.dumps({"input": "text(await tools.mcp__other__read({}));"})
        self.assertFalse(report.blocks([other], {}))
        changed = copy.deepcopy(call)
        changed["function"]["arguments"] = changed["function"]["arguments"].replace('private-value', 'corrected')
        self.assertFalse(report.blocks([changed], {}))
        for i in range(6):
            rejected(i, i + 3)
        report = host_rejection_report(self.history)
        self.assertEqual(report.count, 12)
        self.assertTrue(report.block_family)
        self.assertTrue(report.blocks([changed], {}))
        self.assertFalse(report.blocks([other], {}))
        before = copy.deepcopy(self.history)
        host_rejection_report(self.history)
        self.assertEqual(self.history, before)
        with patch.dict(os.environ, QE_CODEX_HOST_REJECTION_GUARD="0"):
            self.assertFalse(host_rejection_report(self.history).note)

    def test_changed_rejection_and_opaque_success_data_are_not_a_stall(self):
        source = 'text(await tools.mcp__fixture__read({}));'
        for i in range(12):
            self.turn("exec", {"input": source}, "Script completed\nWall time 0.1 seconds\nOutput:\n" +
                json.dumps({"isError": True, "content": [{"type": "text", "text": "Rejected: distinct cause " + str(i)}]}))
        report = host_rejection_report(self.history)
        self.assertEqual(report.count, 1)
        self.assertFalse(report.block_family)
        for _ in range(6):
            self.turn("exec", {"input": "text(await readSomething());"},
                      "Script completed\nWall time 0.1 seconds\nOutput:\n" +
                      json.dumps({"isError": True, "content": [{"type": "text", "text": "Rejected: example data"}]}))
        self.assertEqual(host_rejection_report(self.history).count, 0)
        for _ in range(6):
            self.shell("pytest", "Rejected: environment unavailable", state={"exit_code": 1})
        self.assertEqual(host_rejection_report(self.history).count, 0)

    def test_host_rejection_resets_and_does_not_treat_success_as_failure(self):
        args = {"input": 'text(await tools.mcp__fixture__read({}));'}
        failure = "Script completed\nWall time 0.1 seconds\nOutput:\n" + json.dumps(
            {"isError": True, "content": [{"type": "text", "text": "Rejected: invalid receipt"}]})
        for _ in range(6):
            self.turn("exec", args, failure)
        self.assertEqual(host_rejection_report(self.history).count, 6)
        self.turn("exec", args, "Script completed\nWall time 0.1 seconds\nOutput:\n" +
                  json.dumps({"content": [{"type": "text", "text": "Rejected: example from a file"}]}))
        self.assertEqual(host_rejection_report(self.history).count, 0)
        for _ in range(6):
            self.turn("exec", args, "Script failed\nWall time 0.1 seconds\nOutput:\nHTTP 503 service unavailable")
        self.assertEqual(host_rejection_report(self.history).count, 0)
        for _ in range(6):
            self.turn("exec", args, "Script running with cell ID xyz\nWall time 0.1 seconds\nOutput:\n")
        self.assertEqual(host_rejection_report(self.history).count, 0)
        for _ in range(6):
            self.turn("exec", args, failure)
        self.history.extend(copy.deepcopy(self.history[-2:]))
        self.assertEqual(host_rejection_report(self.history).count, 0)
        self.history.append({"role": "user", "content": "New task"})
        self.assertEqual(host_rejection_report(self.history).count, 0)

    def test_adapter_guidance_and_metrics_without_wire_mutation(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from codex_responses import install_responses
        observed = []

        async def chat(req):
            observed.append(await req.json())
            return {"choices": [{"message": {"role": "assistant", "content": "Verified."},
                                 "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 2, "total_tokens": 14}}

        app = FastAPI()
        install_responses(app, chat, "test")
        items = [{"role": "user", "content": "Verify configuration"}]
        for i in range(3):
            items += [{"type": "function_call", "name": "exec_command", "call_id": f"c{i}",
                       "arguments": '{"cmd":"cat config.toml"}'},
                      {"type": "function_call_output", "call_id": f"c{i}", "output": "value=5"}]
        body = {"input": items, "tools": [{"type": "function", "name": "exec_command"}]}
        with TestClient(app) as client:
            response = client.post("/v1/responses", json=body)
            self.assertEqual(response.status_code, 200)
            self.assertIn("same read", observed[-1]["messages"][-1]["content"])
            self.assertFalse(observed[-1]["loop_guard"])
            self.assertNotIn("workflow guidance", json.dumps(response.json()))
            stats = client.get("/v1/codex/diagnostics").json()
            self.assertEqual(stats["repetition_guidance_requests"], 1)
            self.assertEqual(stats["repetition_read"], 1)
            self.assertNotIn("config.toml", json.dumps(stats))
            follow = client.post("/v1/responses", json={"previous_response_id": response.json()["id"],
                                                       "input": "New task"})
            self.assertEqual(follow.status_code, 200)
            self.assertNotIn("workflow guidance", json.dumps(observed[-1]["messages"]))


if __name__ == "__main__":
    unittest.main()
