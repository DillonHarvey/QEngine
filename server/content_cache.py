"""Immutable UTF-8 content references on the shared persistent token store.

Source bytes are model-independent. Expand only explicit reference objects
before existing prompt rendering, marker protection and tokenization. Never
splice standalone token IDs or let a reference choose its message role.
"""
import hmac
import json
import re
import sqlite3

from shared_token_cache import CacheError, ENTRY_LIMIT, sha

CONTENT_NS = "content-utf8-v1"
CONTENT_PREFIX = "qec_"
REF_TYPE = "qengine_content"
MAX_REFERENCES = 256
MAX_EXPANDED_BYTES = 16 << 20
MAX_WIRE_BYTES = ENTRY_LIMIT * 6 + 4096  # worst-case JSON escaping
_ID = re.compile(r"qec_[0-9a-f]{64}\Z")


class ContentError(CacheError):
    def __init__(self, message, code="qengine_content_invalid", status=400):
        super().__init__(message)
        self.code, self.status = code, status


def _key(ref):
    if not isinstance(ref, str) or not _ID.fullmatch(ref):
        raise ContentError("invalid content ID (expected qec_ followed by 64 lowercase hex digits)")
    return ref[len(CONTENT_PREFIX):]


def _payload(text):
    if not isinstance(text, str):
        raise ContentError("text must be a UTF-8 string")
    if len(text) > ENTRY_LIMIT:
        raise ContentError("content exceeds the 4 MiB entry limit", "qengine_content_too_large", 413)
    try:
        data = text.encode("utf-8")
    except UnicodeError as ex:
        raise ContentError("text is not valid UTF-8") from ex
    if len(data) > ENTRY_LIMIT:
        raise ContentError("content exceeds the 4 MiB entry limit", "qengine_content_too_large", 413)
    return data


def _info(ref, size):
    return {"id": ref, "object": "qengine.content", "bytes": size, "encoding": "utf-8"}


class ContentCache:
    """One namespace inside SharedTokenCache, not another file or budget."""
    def __init__(self, store):
        self.store = store
        with store.lock:
            for key in ("content_registers", "content_deduplicated", "content_hits", "content_misses",
                        "content_bytes_loaded", "content_probe_hits", "content_probe_misses",
                        "content_references", "content_reference_bytes", "content_request_memo_hits"):
                store.counters.setdefault(key, 0)

    def _note(self, **delta):
        with self.store.lock:
            for key, value in delta.items():
                self.store.counters[key] += value

    def _read(self, key, touch=True):
        # The store checks its stored checksum; also verify the content address
        # itself so a checksum-valid row copied under another key cannot hit.
        data = self.store._read(CONTENT_NS, key, touch=False)
        if data is None or len(data) > ENTRY_LIMIT or not hmac.compare_digest(sha(data), key):
            return None
        if touch:
            self.store.note_access(CONTENT_NS, key)
        return data

    def register(self, text, expected_id=None):
        data = _payload(text)
        key = sha(data)
        ref = CONTENT_PREFIX + key
        if expected_id is not None and _key(expected_id) != key:
            raise ContentError("expected_id does not match the supplied text", "qengine_content_hash_mismatch")
        duplicate = self._read(key, touch=False) == data
        if not duplicate and not self.store._write(CONTENT_NS, key, data):
            raise ContentError("content storage unavailable or entry exceeds its budget", "qengine_content_unavailable", 503)
        self._note(content_registers=1, content_deduplicated=int(duplicate))
        return dict(_info(ref, len(data)), deduplicated=duplicate)

    def _lookup(self, ref, probe=False):
        key = _key(ref)
        data = self._read(key, touch=not probe)
        text = None
        if data is not None:
            try:
                text = data.decode("utf-8")
            except UnicodeError:
                pass
        if text is None:
            self._note(**{"content_probe_misses" if probe else "content_misses": 1})
            raise ContentError(f"content {ref} missing or evicted; register the original text and retry",
                               "qengine_content_missing", 404)
        if probe:
            self._note(content_probe_hits=1)
        else:
            self._note(content_hits=1, content_bytes_loaded=len(data))
        return text, len(data)

    def info(self, ref):
        _, size = self._lookup(ref, probe=True)
        return _info(ref, size)

    def get(self, ref):
        return self._lookup(ref)

    def note_request(self, count, size, memo_hits):
        self._note(content_references=count, content_reference_bytes=size, content_request_memo_hits=memo_hits)

    def stats(self):
        with self.store.lock:
            try:
                n, size = self.store.db.execute(
                    "SELECT COUNT(*),COALESCE(SUM(length(payload)),0) FROM entries WHERE ns=?",
                    (CONTENT_NS,)).fetchone()
                return {"entries": n, "payload_bytes": size, "max_entry_bytes": ENTRY_LIMIT,
                        "max_references": MAX_REFERENCES, "max_expanded_bytes": MAX_EXPANDED_BYTES}
            except sqlite3.Error:
                return {"unavailable": True}


def _is_ref(value):
    return isinstance(value, dict) and value.get("type") == REF_TYPE


def resolve_content_request(body, cache, anthropic=False, max_references=MAX_REFERENCES,
                            max_expanded_bytes=MAX_EXPANDED_BYTES):
    """Resolve explicit whole content or text blocks, with no mutation or recursive expansion.

    OpenAI: message content (also tool messages), including mixed text blocks.
    Anthropic: system, message content and one-level tool_result content.
    Tool call arguments and normal strings are never interpreted as references.
    """
    if not isinstance(body, dict):
        return body
    memo = {}
    count = size = memo_hits = 0

    def fetch(ref):
        nonlocal count, size, memo_hits
        if set(ref) != {"type", "id"}:
            raise ContentError("content reference must contain only type and id")
        key = ref["id"]
        _key(key)
        if cache is None:
            raise ContentError("persistent content references are disabled", "qengine_content_disabled", 503)
        count += 1
        if count > max_references:
            raise ContentError("too many content references", "qengine_content_too_large", 413)
        if key not in memo:
            memo[key] = cache.get(key)
        else:
            memo_hits += 1
        text, n = memo[key]
        size += n  # count every expansion, including duplicate references
        if size > max_expanded_bytes:
            raise ContentError("expanded content exceeds the request reference budget", "qengine_content_too_large", 413)
        return text

    def value(v, tool_results=False):
        if _is_ref(v):
            return fetch(v)
        if not isinstance(v, list):
            return v  # existing shape validator handles ordinary fields
        changed = False
        out = []
        for part in v:
            new = part
            if _is_ref(part):
                new = {"type": "text", "text": fetch(part)}
            elif tool_results and isinstance(part, dict) and part.get("type") == "tool_result" and "content" in part:
                old_content = part["content"]
                new_content = value(old_content)
                if new_content is not old_content:
                    new = dict(part, content=new_content)
            changed |= new is not part
            out.append(new)
        return out if changed else v

    result = body
    if anthropic and "system" in body:
        new = value(body["system"])
        if new is not body["system"]:
            result = dict(result, system=new)
    messages = body.get("messages")
    if isinstance(messages, list):
        out = []
        changed = False
        for message in messages:
            new = message
            if isinstance(message, dict) and "content" in message:
                old = message["content"]
                content = value(old, tool_results=anthropic and message.get("role") == "user")
                if content is not old:
                    new = dict(message, content=content)
            changed |= new is not message
            out.append(new)
        if changed:
            result = dict(result, messages=out)
    if count:
        cache.note_request(count, size, memo_hits)
    return result


def content_error_response(ex, anthropic=False, for_request=False):
    from fastapi.responses import JSONResponse
    status = 400 if for_request and ex.status == 404 else ex.status
    err = {"message": str(ex), "type": "invalid_request_error" if status < 500 else "api_error",
           "code": ex.code}
    if anthropic:
        return JSONResponse({"type": "error", "error": err}, status_code=status)
    param = "qengine_prompt" if ex.code.startswith("qengine_prompt_") else REF_TYPE
    return JSONResponse({"error": dict(err, param=param)}, status_code=status)


def install_content_routes(app, cache):
    from fastapi import Request
    from starlette.concurrency import run_in_threadpool

    def unavailable():
        return ContentError("persistent content references are disabled", "qengine_content_disabled", 503)

    @app.post("/v1/qengine/content")
    async def register_content(req: Request):
        if cache is None:
            return content_error_response(unavailable())
        try:
            raw = bytearray()
            async for chunk in req.stream():
                if len(raw) + len(chunk) > MAX_WIRE_BYTES:
                    raise ContentError("content registration body too large", "qengine_content_too_large", 413)
                raw.extend(chunk)
            try:
                body = json.loads(raw)
            except (ValueError, UnicodeError, RecursionError) as ex:
                raise ContentError("content registration must be valid JSON") from ex
            if not isinstance(body, dict) or "text" not in body or set(body) - {"text", "expected_id"}:
                raise ContentError("register content with text and optional expected_id only")
            return await run_in_threadpool(cache.register, body["text"], body.get("expected_id"))
        except ContentError as ex:
            return content_error_response(ex)

    @app.get("/v1/qengine/content/{ref}")
    async def content_info(ref: str):
        if cache is None:
            return content_error_response(unavailable())
        try:
            # Metadata only; not an unrestricted download endpoint.
            return await run_in_threadpool(cache.info, ref)
        except ContentError as ex:
            return content_error_response(ex)
