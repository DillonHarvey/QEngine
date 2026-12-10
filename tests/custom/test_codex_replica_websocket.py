"""Exercise the actual worker WebSocket relay over loopback TCP."""
import asyncio
import json
from pathlib import Path
import socket
import sys
import threading
import time
import unittest
from fastapi import FastAPI
from websockets.sync.client import connect
from fastapi.responses import StreamingResponse
import uvicorn

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "server"))
from codex_responses import install_responses
from codex_replica_websocket import relay_socket
from fastapi import WebSocket


class RelayTests(unittest.TestCase):
    def test_real_worker_sockets_sticky_and_isolated(self):
        workers = []
        seen = [[], []]
        socks = []
        class RT:
            load = [0, 0]
            served = [0, 0]
            up = [True, True]
        rt = RT()
        rt.socks = socks
        try:
            for i in range(2):
                app = FastAPI()
                async def chat(req, index=i):
                    body = await req.json()
                    seen[index].append(body["messages"])
                    async def chunks():
                        yield "data: " + json.dumps({"choices":[{"delta":{"content":"worker"+str(index)},"finish_reason":"stop"}]}) + "\n\n"
                        yield "data: [DONE]\n\n"
                    return StreamingResponse(chunks())
                install_responses(app, chat, "test")
                sock = socket.socket()
                sock.bind(("127.0.0.1",0))
                socks.append("tcp:"+str(sock.getsockname()[1]))
                server = uvicorn.Server(uvicorn.Config(app, log_level="error", lifespan="on"))
                thread = threading.Thread(target=server.run,kwargs={"sockets":[sock]},daemon=True)
                workers.append((server,thread,sock))
                thread.start()
                end = time.monotonic()+5
                while not server.started and time.monotonic()<end:
                    time.sleep(.01)
                self.assertTrue(server.started)
            router = FastAPI()
            choices = iter([0, 1, 1])
            async def choose(body, ws):
                return next(choices), None
            @router.websocket("/v1/responses")
            async def endpoint(ws:WebSocket):
                await relay_socket(ws, rt, choose)
            def run(ws, **body):
                ws.send(json.dumps(dict(type="response.create",model="test",store=False,**body)))
                while True:
                    event=json.loads(ws.recv(timeout=10))
                    if event["type"] in ("response.completed","response.failed","error"):
                        return event
            # Exercise a real downstream network socket too: TestClient's
            # immediate ASGI cancellation is not a WebSocket close handshake.
            sock = socket.socket()
            sock.bind(("127.0.0.1", 0))
            uri = "ws://127.0.0.1:" + str(sock.getsockname()[1]) + "/v1/responses"
            server = uvicorn.Server(uvicorn.Config(router, log_level="error", lifespan="on"))
            thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
            workers.append((server, thread, sock))
            thread.start()
            end = time.monotonic() + 5
            while not server.started and time.monotonic() < end:
                time.sleep(.01)
            self.assertTrue(server.started)
            with connect(uri, proxy=None, close_timeout=2) as first:
                a=run(first,input="alpha")
                self.assertEqual(a["type"],"response.completed")
                rid=a["response"]["id"]
                with connect(uri, proxy=None, close_timeout=2) as second:
                    b=run(second,input="beta")
                    self.assertEqual(b["type"],"response.completed")
                    self.assertIn("worker1",json.dumps(b))
                c=run(first,input="continued",previous_response_id=rid)
                self.assertEqual(c["type"],"response.completed")
                self.assertIn("worker0",json.dumps(c))
                self.assertEqual([m["content"] for m in seen[0][-1]],["alpha","worker0","continued"])
            with connect(uri, proxy=None, close_timeout=2) as third:
                err=run(third,input="unrelated",previous_response_id=rid)
                self.assertEqual(err["error"]["code"],"previous_response_not_found")
            self.assertEqual(rt.load,[0,0])
            self.assertEqual(rt.served,[2,2])
        finally:
            for server,thread,sock in workers:
                server.should_exit=True
                thread.join(5)
                sock.close()


if __name__=="__main__":
    unittest.main()
