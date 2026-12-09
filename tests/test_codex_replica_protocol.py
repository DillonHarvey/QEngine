"""Replica Responses transport with in-process HTTP workers and split SSE data."""
import asyncio
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
import httpx
from fastapi import FastAPI
from fastapi.testclient import TestClient

from codex_responses import install_responses
from replica import build_router_app, relay_responses


def worker(seen, cache_dir=None):
    async def chat(req):
        seen.append(await req.json())
        return {"choices": [{"message": {"role": "assistant", "content": "ack"}, "finish_reason": "stop"}]}
    app = FastAPI()
    install_responses(app, chat, "test", cache_dir=cache_dir)
    return app


class Router:
    def __init__(self, apps):
        self.n = len(apps)
        self.load, self.served = [0] * self.n, [0] * self.n
        self.up, self.ready = [True] * self.n, True
        self.clients = [httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://worker")
                        for app in apps]
        self.target = 0

    async def supervise(self):
        await asyncio.Event().wait()

    def route(self, chain):
        return self.target, "test"

    def remember(self, chain, replica):
        pass


class ReplicaProtocolTests(unittest.TestCase):
    def test_session_scoped_owner_probe_and_compaction(self):
        for identity in ({"headers": {"session-id": "s", "thread-id": "a"}, "metadata": {}},
                         {"headers": {}, "metadata": {"session_id": "雪"}}):
            with self.subTest(identity=identity):
                seen = [[], []]
                rt = Router([worker(s) for s in seen])
                with TestClient(build_router_app(rt)) as c:
                    rt.target = 1
                    payload = {"metadata": identity["metadata"], "input": "remember"}
                    r = c.post("/v1/responses", headers=identity["headers"], json=payload)
                    self.assertEqual(r.status_code, 200, r.text)
                    rid = r.json()["id"]
                    rt.target = 0
                    payload.update(input="continue", previous_response_id=rid)
                    for path in ("/v1/responses", "/v1/responses/compact"):
                        r = c.post(path, headers=identity["headers"], json=payload)
                        self.assertEqual(r.status_code, 200, r.text)
                    self.assertEqual(len(seen[0]), 0)
                    self.assertEqual(len(seen[1]), 3)
                    self.assertEqual(c.post("/v1/responses/compact", headers={"thread-id": "other"},
                                            json=payload).status_code, 404)
                    self.assertEqual(rt.load, [0, 0])
                asyncio.run(self.close(rt))

    @staticmethod
    async def close(rt):
        for client in rt.clients:
            await client.aclose()

    def test_scoped_compaction_across_durable_workers(self):
        with tempfile.TemporaryDirectory() as d:
            apps = []
            for i in range(2):
                with patch.dict(os.environ, {"QE_REPLICA_COMPACTION_DIR": d + "/shared", "QE_REPLICA_ID": str(i)}):
                    apps.append(worker([], d + "/r" + str(i)))
            with TestClient(apps[0]) as a, TestClient(apps[1]) as b:
                h = {"thread-id": "owner"}
                comp = a.post("/v1/responses/compact", headers=h, json={"input": "original"})
                self.assertEqual(comp.status_code, 200, comp.text)
                payload = {"input": comp.json()["output"]}
                self.assertEqual(b.post("/v1/responses", headers={"thread-id": "other"}, json=payload).status_code, 400)
                self.assertEqual(b.post("/v1/responses", headers=h, json=payload).status_code, 200)

    def test_memory_only_compaction_routes_back_without_affinity(self):
        with patch.dict(os.environ, {"QE_REPLICA_ID": "1", "QE_REPLICA_COMPACTION_DIR": ""}):
            seen = [[], []]
            rt = Router([worker(s) for s in seen])
            with TestClient(build_router_app(rt)) as c:
                rt.target = 1
                comp = c.post("/v1/responses/compact", json={"input": "original"})
                payload = {"input": comp.json()["output"]}
                self.assertTrue(payload["input"][0]["encrypted_content"].startswith("qe_r1:"))
                rt.target = 0
                self.assertEqual(c.post("/v1/responses", json=payload).status_code, 200)
                self.assertEqual(len(seen[0]), 0)
                rt.up[1] = False
                self.assertEqual(c.post("/v1/responses", json=payload).status_code, 503)
            asyncio.run(self.close(rt))


class RelayTests(unittest.IsolatedAsyncioTestCase):
    async def test_terminal_event_on_torn_frame_and_clean_premature_eof(self):
        rid = "resp_existing"
        created = {"type": "response.created", "response": {"id": rid}, "sequence_number": 0}
        done = {"type": "response.completed", "response": {"id": rid}, "sequence_number": 1}
        frame = lambda data: "event: " + data["type"] + "\r\ndata: " + json.dumps(data) + "\r\n\r\n"
        for tail, interrupt, terminal in (("event: response.output_item.done\r\ndata: {", True, "response.failed"),
                                          ("", False, "response.failed"), (frame(done), True, "response.completed")):
            async def raw():
                for value in (frame(created), tail):
                    for byte in value.encode():
                        yield bytes([byte])
                if interrupt:
                    raise httpx.ReadError("worker closed")
            up = httpx.Response(200, content=raw())
            try:
                data = b"".join([f async for f in relay_responses(up)]).decode()
            finally:
                await up.aclose()
            events = [json.loads(l[6:]) for l in data.splitlines() if l.startswith("data: ")]
            self.assertEqual([(e["type"], e["sequence_number"]) for e in events],
                             [("response.created", 0), (terminal, 1)])
            self.assertEqual(events[-1]["response"]["id"], rid)


if __name__ == "__main__":
    unittest.main()
