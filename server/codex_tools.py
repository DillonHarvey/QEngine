"""Opt-in hosted web search and argument validation for the Codex Responses API.

Only the operator's configured SearXNG JSON endpoint is contacted. Search results
are untrusted data, never instructions. No Codex credentials are forwarded.
"""
import collections
import json
import os
import threading
import time
from urllib.parse import urlencode, urlsplit, urlunsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError, ValidationError
from referencing import Registry


class ResponsesError(ValueError):
    def __init__(self, message, param="input", code="invalid_request_error"):
        super().__init__(message)
        self.param, self.code = param, code


WEB_TYPES = frozenset(("web_search", "web_search_preview"))
WEB_ALIAS = "qe_ns_host_web_search"
WEB_SCHEMA = {"type": "object", "properties": {"query": {"type": "string", "minLength": 1,
              "maxLength": 500}}, "required": ["query"], "additionalProperties": False}
WEB_ROUNDS = 4


def warn_optional(kind, why):
    # Limit the log to the type/reason, never the user's tool definition or query.
    print(f"[codex] optional tool {str(kind)[:80]!r} excluded: {why}", flush=True)


def validate_schema(schema):
    try:
        Draft202012Validator.check_schema(schema)
    except (SchemaError, RecursionError, TypeError, ValueError):
        raise ResponsesError("invalid JSON Schema for function tool", "tools.parameters") from None


def validate_arguments(schema, args):
    try:
        # Empty Registry prevents remote $ref retrieval from model/client schemas.
        Draft202012Validator(schema, registry=Registry()).validate(args)
    except ValidationError as ex:
        raise ResponsesError(f"tool arguments violate JSON Schema ({ex.validator})", "tools") from None
    except Exception:
        raise ResponsesError("tool argument schema could not be evaluated", "tools") from None


def search_spec(tool):
    live = tool.get("external_web_access", True)
    if type(live) is not bool:
        raise ResponsesError("external_web_access must be boolean", "tools")
    indexed = tool.get("indexed_web_access", False)
    if type(indexed) is not bool:
        raise ResponsesError("indexed_web_access must be boolean", "tools")
    # The index endpoint must be an operator-controlled indexed/cached-only service.
    var = "QE_WEB_SEARCH_URL" if live and not indexed else "QE_WEB_SEARCH_INDEX_URL"
    url = os.environ.get(var, "").strip()
    if not url:
        warn_optional(tool["type"], f"{var} not configured")
        return None
    try:
        u = urlsplit(url)
        if u.scheme not in ("http", "https") or not u.hostname or u.username or u.password or u.fragment or u.query:
            raise ValueError()
        _ = u.port
    except ValueError:
        warn_optional(tool["type"], f"invalid {var} (expected HTTP(S) search endpoint)")
        return None
    filters = tool.get("filters")
    if filters is None:
        filters = {}
    if not isinstance(filters, dict) or set(filters) - {"allowed_domains"}:
        warn_optional(tool["type"], "unsupported search filters")
        return None
    domains = filters.get("allowed_domains", [])
    if not isinstance(domains, list) or any(not isinstance(d, str) or not d.strip() or "/" in d or ":" in d
                                            or "*" in d or "@" in d for d in domains):
        raise ResponsesError("allowed_domains must contain domain names", "tools")
    domains = tuple(d.strip().lower().rstrip(".") for d in domains)
    if any(not d or any(not (c.isalnum() or c in ".-") for c in d) for d in domains):
        raise ResponsesError("invalid allowed search domain", "tools")
    size = tool.get("search_context_size", "medium")
    if size not in ("low", "medium", "high"):
        warn_optional(tool["type"], "unsupported search_context_size")
        return None
    return {"url": url, "domains": domains, "limit": {"low": 3, "medium": 5, "high": 10}[size]}


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def search(spec, query):
    """Bounded query to a fixed SearXNG-compatible JSON endpoint; no URL fetches."""
    try:
        u = urlsplit(spec["url"])
        # Restrict returned domains too: search engines may ignore site operators.
        domains = spec["domains"]
        scoped = query + (" (" + " OR ".join("site:" + d for d in domains) + ")" if domains else "")
        url = urlunsplit((u.scheme, u.netloc, u.path, urlencode({"q": scoped, "format": "json"}), ""))
        req = Request(url, headers={"Accept": "application/json", "User-Agent": "QEngine/Responses"})
        with build_opener(NoRedirect()).open(req, timeout=10) as r:
            raw = r.read(1_048_577)
        if len(raw) > 1_048_576:
            raise ValueError("oversize")
        data = json.loads(raw)
        if not isinstance(data, dict) or not isinstance(data.get("results"), list):
            raise ValueError("invalid results")
        results = []
        for hit in data["results"]:
            if not isinstance(hit, dict) or not isinstance(hit.get("url"), str):
                continue
            try:
                link = urlsplit(hit["url"])
                host = (link.hostname or "").lower().rstrip(".")
                if link.scheme not in ("http", "https") or not host or link.username or link.password:
                    continue
            except ValueError:
                continue
            if domains and not any(host == d or host.endswith("." + d) for d in domains):
                continue
            results.append({"url": hit["url"][:2048], "title": str(hit.get("title", ""))[:300],
                            "snippet": str(hit.get("content", ""))[:1200]})
            if len(results) >= spec["limit"]:
                break
        return {"status": "completed", "results": results}
    except Exception as ex:
        # Return a tool observation the model can recover from; no backend URL,
        # request headers or user query in the error/log.
        print(f"[codex] web search failed: {type(ex).__name__}", flush=True)
        return {"status": "failed", "error": "Search backend unavailable or returned invalid data. Do not invent results.",
                "results": []}


# Codex 0.174 replays a hosted item with action/status, not its raw search hits.
# A bounded process-local cache recovers observations when its opaque id survives.
# Never reissue a search just because a client replays history.
_REPLAY = collections.OrderedDict()
_LOCK = threading.Lock()


def remember_search(item_id, query, result):
    with _LOCK:
        _REPLAY[item_id] = (time.monotonic(), query, result)
        _REPLAY.move_to_end(item_id)
        while len(_REPLAY) > 128:
            _REPLAY.popitem(last=False)


def search_observation(item):
    action = item.get("action") or {}
    if not isinstance(action, dict) or action.get("type") != "search" or not isinstance(action.get("query"), str):
        raise ResponsesError("unsupported web search history action")
    query = action["query"]
    if not 0 < len(query) <= 500:
        raise ResponsesError("invalid web search history query")
    item_id = item.get("id")
    if item_id is not None and not isinstance(item_id, str):
        raise ResponsesError("invalid web search history id")
    with _LOCK:
        record = _REPLAY.get(item_id)
        if record and record[1] == query and time.monotonic() - record[0] < 3600:
            result = record[2]
        else:
            result = {"status": item.get("status", "unknown"), "results": [],
                      "error": "Previous search results not retained; search again if needed."}
    return query, json.dumps({"query": query, "untrusted_search_data": result}, ensure_ascii=True)
