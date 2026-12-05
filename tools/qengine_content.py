#!/usr/bin/env python3
"""Register local UTF-8 content with QEngine; upload only on a cache miss."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import urllib.error
import urllib.request

ENTRY_LIMIT = 4 << 20


def reference_id(text):
    data = text.encode("utf-8")
    if len(data) > ENTRY_LIMIT:
        raise ValueError("content exceeds 4 MiB; split it into ordered text blocks")
    return "qec_" + hashlib.sha256(data).hexdigest()


def _request(url, body=None, api_key=None, timeout=30):
    headers = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    data = None
    if body is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    with urllib.request.urlopen(urllib.request.Request(url, data=data, headers=headers), timeout=timeout) as res:
        return json.load(res)


def register_text(text, base_url="http://127.0.0.1:8080", api_key=None, timeout=30):
    ref = reference_id(text)
    base = base_url.rstrip("/")
    url = base + ("" if base.endswith("/v1") else "/v1") + "/qengine/content"
    try:
        info = _request(url + "/" + ref, api_key=api_key, timeout=timeout)
    except urllib.error.HTTPError as ex:
        if ex.code != 404:
            raise
        info = _request(url, {"text": text, "expected_id": ref}, api_key, timeout)
    if not isinstance(info, dict) or info.get("id") != ref or info.get("bytes") != len(text.encode("utf-8")):
        raise ValueError("QEngine returned inconsistent content metadata")
    return ref


def register_file(path, **kwargs):
    # Read current bytes, not mtime/path aliases. Preserve CRLF, BOM and
    # whitespace. A changed file necessarily produces a different reference.
    with Path(path).open("rb") as f:
        data = f.read(ENTRY_LIMIT + 1)
    if len(data) > ENTRY_LIMIT:
        raise ValueError("content exceeds 4 MiB; split it into ordered text blocks")
    return register_text(data.decode("utf-8"), **kwargs)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("files", nargs="+")
    p.add_argument("--base-url", default=os.environ.get("QE_BASE_URL", "http://127.0.0.1:8080"))
    p.add_argument("--block", action="store_true", help="print JSON content-reference block(s) instead of IDs")
    args = p.parse_args(argv)
    try:
        refs = [register_file(path, base_url=args.base_url, api_key=os.environ.get("QE_API_KEY")) for path in args.files]
    except (OSError, ValueError) as ex:
        print(f"qengine content: {ex}", file=sys.stderr)
        return 1
    if args.block:
        blocks = [{"type": "qengine_content", "id": ref} for ref in refs]
        print(json.dumps(blocks[0] if len(blocks) == 1 else blocks))
    else:
        print("\n".join(refs))
    return 0


if __name__ == "__main__":
    sys.exit(main())
