#!/usr/bin/env python3
"""Build a qengine_prompt layout from ordered local UTF-8 files."""
import argparse
import json
import os
import sys

from qengine_content import register_file


def build_layout(shared_paths, agent_paths=(), shared_tool_names=None, **kwargs):
    if not shared_paths:
        raise ValueError("at least one shared instruction file is required")
    if len(shared_paths) + len(agent_paths) > 256:
        raise ValueError("at most 256 instruction files")
    if shared_tool_names is not None and (len(shared_tool_names) > 256 or
            any(not isinstance(n, str) or not n for n in shared_tool_names) or
            len(set(shared_tool_names)) != len(shared_tool_names)):
        raise ValueError("shared tool names must be distinct and nonempty (at most 256)")

    def blocks(paths):
        return [{"type": "qengine_content", "id": register_file(path, **kwargs)} for path in paths]

    plan = {"shared": blocks(shared_paths), "agent": blocks(agent_paths)}
    if shared_tool_names is not None:
        plan["shared_tool_names"] = list(shared_tool_names)
    return plan


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shared", action="append", required=True, help="shared file, repeat in stable order")
    p.add_argument("--agent", action="append", default=[], help="agent-specific file, repeat in order")
    p.add_argument("--shared-tool", action="append", help="common available tool name, repeat as needed")
    p.add_argument("--base-url", default=os.environ.get("QE_BASE_URL", "http://127.0.0.1:8080"))
    args = p.parse_args(argv)
    try:
        plan = build_layout(args.shared, args.agent, args.shared_tool, base_url=args.base_url,
                            api_key=os.environ.get("QE_API_KEY"))
    except (OSError, ValueError) as ex:
        print(f"qengine prompt: {ex}", file=sys.stderr)
        return 1
    print(json.dumps({"qengine_prompt": plan}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
