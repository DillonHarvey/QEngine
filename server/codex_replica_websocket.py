"""Native WS relay for independent workers, pinned to one worker per socket.

Ephemeral previous_response_id state belongs to the upstream connection, not
a global router cache. A broken worker requires a full replay on a new socket.
"""
import asyncio
import json
import logging
import re

import anyio

from fastapi import WebSocketDisconnect
from codex_websocket import MAX_BYTES, MAX_PENDING, MAX_LANES, TERMINAL, error_event

log = logging.getLogger(__name__)


async def connect_worker(rt, worker, headers):
    from websockets.asyncio.client import connect, unix_connect
    forwarded = [(k, v) for k, v in headers.items()
                 if k.lower() not in {"host", "connection", "upgrade", "origin",
                                      "content-length", "transfer-encoding", "keep-alive",
                                      "proxy-connection", "proxy-authorization"}
                 and not k.lower().startswith("sec-websocket-")]
    options = dict(additional_headers=forwarded, compression=None,
                   max_size=MAX_BYTES, open_timeout=10, close_timeout=2,
                   ping_interval=20, ping_timeout=20)
    sock = rt.socks[worker]
    if sock.startswith("tcp:"):
        return await connect("ws://127.0.0.1:" + sock[4:] + "/v1/responses",
                             proxy=None, **options)
    return await unix_connect(path=sock, uri="ws://localhost/v1/responses", proxy=None, **options)


async def relay_socket(ws, rt, choose):
    if ws.headers.get("origin"):
        await ws.close(code=1008)
        return
    await ws.accept()
    upstream = None
    worker = None
    inflight = {}
    known_lanes = set()
    outstanding = 0
    send_lock = asyncio.Lock()

    async def send_error(message, code, status=400, lane=None):
        event = error_event(message, code=code, status=status)
        if lane is not None:
            event["stream_id"] = lane
        async with send_lock:
            await ws.send_json(event)

    def finish(lane):
        nonlocal outstanding
        if inflight.get(lane, 0):
            inflight[lane] -= 1
            outstanding -= 1
            rt.load[worker] -= 1
            if not inflight[lane]:
                del inflight[lane]

    async def relay_back():
        async for raw in upstream:
            if not isinstance(raw, str):
                raise RuntimeError("non-text worker response")
            event = json.loads(raw)
            lane = event.get("stream_id")
            if event.get("type") in TERMINAL or event.get("type") == "error":
                finish(lane)
            async with send_lock:
                await ws.send_text(raw)
        raise ConnectionError("worker WebSocket ended")

    async def receive_body():
        message = await ws.receive()
        if message["type"] == "websocket.disconnect":
            raise WebSocketDisconnect()
        raw = message.get("text")
        if raw is None:
            await send_error("Expected a text frame", "invalid_event")
            return None
        if len(raw.encode("utf-8")) > MAX_BYTES:
            await send_error("WebSocket frame too large", "request_too_large", 413)
            return None
        try:
            body = json.loads(raw)
        except ValueError:
            await send_error("Malformed JSON", "invalid_json")
            return None
        if not isinstance(body, dict) or body.get("type") != "response.create":
            await send_error("Expected response.create", "invalid_event")
            return None
        lane = body.get("stream_id")
        if lane is not None and (not isinstance(lane, str) or re.fullmatch(r"[A-Za-z0-9_.-]{1,256}", lane) is None):
            await send_error("Invalid stream_id", "invalid_stream_id")
            return None
        if lane is not None and lane not in known_lanes and len(known_lanes) >= MAX_LANES:
            await send_error("Maximum named streams reached", "websocket_stream_limit_reached", lane=lane)
            return None
        if outstanding >= MAX_PENDING:
            await send_error("Too many pending requests", "rate_limit_exceeded", 429, lane)
            return None
        if "generate" in body and type(body["generate"]) is not bool:
            await send_error("generate must be boolean", "invalid_request_error", lane=lane)
            return None
        if body.get("background"):
            await send_error("background is not supported", "invalid_request_error", lane=lane)
            return None
        return raw, body, lane

    async def forward(raw, lane):
        nonlocal outstanding
        if lane is not None:
            known_lanes.add(lane)
        inflight[lane] = inflight.get(lane, 0) + 1
        outstanding += 1
        rt.load[worker] += 1
        rt.served[worker] += 1
        await upstream.send(raw)

    async def relay_front():
        while True:
            frame = await receive_body()
            if frame is None:
                continue
            raw, body, lane = frame
            # Do not switch an established socket to a different worker: a
            # store=false response ID is meaningful only in that socket.
            from codex_history import compaction_owner
            items = body.get("input")
            owners = set()
            if isinstance(items, list):
                for item in items:
                    if isinstance(item, dict) and item.get("type") in ("compaction", "compaction_summary", "context_compaction"):
                        owner, _ = compaction_owner(item.get("encrypted_content"))
                        if owner is not None:
                            owners.add(owner)
            if owners - {worker}:
                await send_error("Compaction belongs to a different replica; reconnect and replay",
                                 "previous_response_not_found", lane=lane)
                continue
            await forward(raw, lane)

    tasks = []
    try:
        while upstream is None:
            frame = await receive_body()
            if frame is None:
                continue
            raw, body, lane = frame
            worker, failure = await choose(body, ws)
            if failure:
                await send_error(*failure, lane=lane)
                continue
            if worker is None or not rt.up[worker]:
                await send_error("No replica is serving", "server_error", 503, lane)
                continue
            # Reserve one unit while opening so simultaneous first requests do
            # not all observe the same idle replica.
            rt.load[worker] += 1
            try:
                upstream = await connect_worker(rt, worker, ws.headers)
            except Exception:
                await send_error("Replica WebSocket unavailable; reconnect or replay",
                                 "server_error", 503, lane)
                return
            finally:
                rt.load[worker] -= 1
            await forward(raw, lane)
        tasks = [asyncio.create_task(relay_front()), asyncio.create_task(relay_back())]
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            task.result()
    except (WebSocketDisconnect, asyncio.CancelledError):
        pass
    except Exception:
        log.warning("Replica WebSocket disconnected", exc_info=True)
        # A torn response must never be reported as complete. Closing the
        # connection tells the native Codex client to replay on retry.
        try:
            await ws.close(code=1011)
        except Exception:
            pass
    finally:
        for task in tasks:
            task.cancel()
        # ASGI cancellation may arrive immediately after disconnect. Release
        # counts even in that case, then shield bounded socket/task cleanup.
        with anyio.CancelScope(shield=True):
            try:
                if tasks:
                    await asyncio.gather(*tasks, return_exceptions=True)
            finally:
                if worker is not None:
                    rt.load[worker] -= outstanding
                if upstream is not None:
                    with anyio.move_on_after(4):
                        await upstream.close()
