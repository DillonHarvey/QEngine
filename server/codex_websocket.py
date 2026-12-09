"""Native Responses WebSocket transport; share the HTTP adapter's validation and scheduler."""
import asyncio
import anyio
from collections import OrderedDict
import importlib.util
import json
import logging
import os
import re

from fastapi import Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, StreamingResponse
from codex_prompt_prefix import RenderedPrefixCache

log = logging.getLogger(__name__)
TERMINAL = {"response.completed", "response.incomplete", "response.failed"}
MAX_BYTES = 16 * 1024 * 1024
MAX_RECORD_BYTES = 128 * 1024 * 1024
MAX_PENDING = 32
MAX_LANES = 32
MAX_ACTIVE = 16


def websocket_enabled():
    return (os.environ.get("QE_CODEX_WEBSOCKETS", "1") != "0"
            and importlib.util.find_spec("websockets") is not None)


def error_event(message, *, code="invalid_request_error", status=400, param=None):
    return {"type": "error", "status": status,
            "error": {"type": "server_error" if status >= 500 else "invalid_request_error",
                      "code": code, "message": message, "param": param}}


class ParsedResponseRequest(Request):
    """The WebSocket JSON frame has already been decoded and validated."""
    def __init__(self, scope, receive, body):
        super().__init__(scope, receive)
        self.parsed = body

    async def json(self):
        return self.parsed

    async def body(self):
        # Only needed by non-native consumers. The Responses adapter uses
        # the measured original frame byte count, not a re-serialization.
        return json.dumps(self.parsed, ensure_ascii=False, separators=(",", ":")).encode()


def install_websocket(app, responses, metrics):
    if not websocket_enabled():
        return

    @app.websocket("/v1/responses")
    async def response_socket(ws: WebSocket):
        # Codex is a native client. Do not expose an unauthenticated local model
        # to arbitrary web pages via cross-site WebSocket connections.
        if ws.headers.get("origin"):
            await ws.close(code=1008)
            return
        await ws.accept()
        metrics.add(websocket_connections=1, websocket_active_connections=1)
        disconnected = asyncio.Event()
        send_lock = asyncio.Lock()
        active = asyncio.Semaphore(MAX_ACTIVE)
        lanes = {}
        records = OrderedDict()   # lane -> latest successful response (including store=false)
        prefixes = RenderedPrefixCache()
        tasks = set()
        pending_bytes = 0
        record_bytes = 0

        def lookup(rid):
            for record in records.values():
                if record[1]["id"] == rid:
                    return record
            return None

        def save(lane, record):
            nonlocal record_bytes
            old = records.pop(lane, None)
            if old is not None:
                record_bytes -= old[2]
            if record[2] > MAX_RECORD_BYTES:
                return
            records[lane] = record
            record_bytes += record[2]
            while record_bytes > MAX_RECORD_BYTES:
                _, evicted = records.popitem(last=False)
                record_bytes -= evicted[2]

        async def send(event, lane=None):
            if disconnected.is_set():
                raise WebSocketDisconnect()
            if lane is not None:
                event = dict(event, stream_id=lane)
            async with send_lock:
                await ws.send_json(event)

        async def run(body, lane, predecessor, size):
            nonlocal pending_bytes
            scope = None
            stream = None
            terminal = False
            started = False
            try:
                # The default lane and each named lane are FIFO. Different
                # lanes can run simultaneously on the shared inference scheduler.
                if predecessor is not None:
                    await predecessor
                async with active:
                    if disconnected.is_set():
                        return
                    metrics.add(websocket_requests=1,
                                websocket_continuations=int(body.get("previous_response_id") is not None),
                                websocket_warmups=int(body.get("generate") is False),
                                websocket_wire_bytes=size)
                    # Present the already parsed object directly to the adapter.
                    # No redundant JSON encoding/decoding or synthetic body frame.
                    scope = dict(ws.scope, type="http", method="POST",
                                 path="/v1/responses", raw_path=b"/v1/responses",
                                 query_string=b"", http_version="1.1",
                                 scheme="https" if ws.url.scheme == "wss" else "http")
                    scope["qe_ws_lookup"] = lookup
                    scope["qe_ws_save"] = lambda record: save(lane, record)
                    scope["qe_ws_native_events"] = True
                    scope["qe_ws_wire_bytes"] = size
                    scope["qe_ws_prompt_prefix_cache"] = prefixes
                    scope["qe_ws_prompt_lane"] = lane

                    async def receive():
                        await disconnected.wait()
                        return {"type": "http.disconnect"}

                    metrics.add(websocket_parsed_requests=1)
                    req = ParsedResponseRequest(scope, receive, body)
                    result = await responses(req)
                    if isinstance(result, JSONResponse):
                        data = json.loads(result.body)
                        err = data.get("error") or {}
                        await send({"type": "error", "status": result.status_code, "error": err}, lane)
                        terminal = True
                        metrics.add(websocket_errors=1)
                        return
                    if not isinstance(result, StreamingResponse):
                        raise RuntimeError("Responses handler did not return a stream")
                    stream = result.body_iterator
                    started = True
                    async for event in stream:
                        if event is None:   # HTTP SSE keepalive/retry comment
                            continue
                        await send(event, lane)
                        if event.get("type") in TERMINAL:
                            terminal = True
                            if event["type"] == "response.failed":
                                metrics.add(websocket_errors=1)
                            break
                    if not terminal:
                        await send(error_event("Response stream ended before a terminal event",
                                               code="server_error", status=502), lane)
                        metrics.add(websocket_errors=1)
            except (WebSocketDisconnect, OSError):
                disconnected.set()
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("Responses WebSocket request failed")
                metrics.add(websocket_errors=1)
                if not disconnected.is_set():
                    try:
                        await send(error_event("QEngine WebSocket request failed",
                                               code="server_error", status=500), lane)
                    except (WebSocketDisconnect, OSError, RuntimeError):
                        disconnected.set()
            finally:
                try:
                    if stream is not None:
                        await stream.aclose()
                finally:
                    if scope is not None:
                        rid = scope.pop("qe_codex_budget_id", None)
                        if rid is not None:
                            metrics.budget.end(rid, terminal)
                    if scope is not None and "qe_codex_metrics_scope" in scope:
                        if started and not terminal:
                            metrics.add(stream_disconnects=1)
                        metrics.end(scope.pop("qe_codex_metrics_scope"))
                    pending_bytes -= size

        try:
            while not disconnected.is_set():
                message = await ws.receive()
                if message["type"] == "websocket.disconnect":
                    break
                raw = message.get("text")
                if raw is None:
                    await send(error_event("Expected a JSON text frame", code="invalid_event"))
                    continue
                size = len(raw.encode("utf-8"))
                if size > MAX_BYTES:
                    await send(error_event("WebSocket request is too large", code="request_too_large", status=413))
                    continue
                try:
                    body = json.loads(raw)
                except ValueError:
                    await send(error_event("Malformed JSON", code="invalid_json"))
                    continue
                if not isinstance(body, dict) or body.pop("type", None) != "response.create":
                    await send(error_event("Expected response.create", code="invalid_event"))
                    continue
                lane = body.pop("stream_id", None)
                if lane is not None and (not isinstance(lane, str)
                        or re.fullmatch(r"[A-Za-z0-9_.-]{1,256}", lane) is None):
                    await send(error_event("Invalid stream_id", code="invalid_stream_id", param="stream_id"))
                    continue
                if lane is not None and lane not in lanes and sum(k is not None for k in lanes) >= MAX_LANES:
                    await send(error_event("Maximum named streams reached",
                                           code="websocket_stream_limit_reached"), lane)
                    continue
                if "generate" in body and type(body["generate"]) is not bool:
                    await send(error_event("generate must be boolean", param="generate"), lane)
                    continue
                if body.get("background"):
                    await send(error_event("background is not supported over WebSocket", param="background"), lane)
                    continue
                if len(tasks) >= MAX_PENDING or pending_bytes + size > 2 * MAX_BYTES:
                    await send(error_event("Too many pending WebSocket requests", code="rate_limit_exceeded", status=429), lane)
                    continue
                body["stream"] = True   # pinned Codex also sends stream:true
                predecessor = lanes.get(lane)
                if predecessor is not None and predecessor.done():
                    predecessor = None
                pending_bytes += size
                task = asyncio.create_task(run(body, lane, predecessor, size))
                tasks.add(task)
                lanes[lane] = task
                task.add_done_callback(tasks.discard)
        except (WebSocketDisconnect, OSError):
            pass
        finally:
            disconnected.set()
            for task in tuple(tasks):
                task.cancel()
            # A disconnect may cancel the enclosing ASGI scope while the
            # inference iterator is closing. Give cancelled requests a chance
            # to release scheduler/diagnostic state before discarding history.
            with anyio.CancelScope(shield=True):
                try:
                    with anyio.move_on_after(5):
                        await asyncio.gather(*tuple(tasks), return_exceptions=True)
                finally:
                    records.clear()
                    prefixes.clear()
                    metrics.add(websocket_active_connections=-1)
