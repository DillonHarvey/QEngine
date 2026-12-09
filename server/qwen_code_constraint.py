"""Request-local token grammar for Qwen Code Mode, using the existing engine mask ABI.

Inside JavaScript every ordinary vocabulary token is available. A real tool-close
token becomes legal only when the decoded envelope is complete. Validation reads
the tokenizer's whole payload at a possible end so split UTF-8 characters and
BPE merges never change the script. Draft checks roll back the same matcher used
by the target sampler.
"""
import ctypes
from collections import deque
from functools import lru_cache

import numpy as np

from qwen_tool_envelope import EnvelopeError, parse_body, tool_schemas


class CodeModeMatcher:
    def __init__(self, tok, eos, tools, exec_name, choice, parallel, thinking):
        self.tok = tok
        self.eos = set(eos)
        self.open = tok.token_to_id("<tool_call>")
        self.close = tok.token_to_id("</tool_call>")
        self.think = tok.token_to_id("<think>")
        self.end_think = tok.token_to_id("</think>")
        self.im_start = tok.token_to_id("<|im_start|>")
        self.schemas = tool_schemas(tools)
        self.parallel = parallel
        self.exec_name = exec_name
        self.required = bool(choice and choice.get("mode") == "required")
        self.state = "thinking" if thinking else "required" if self.required else "text"
        self.root = {}
        for name in (choice["names"] if self.required else self.schemas):
            header = "\n<function=" + name + ">\n"
            if name == exec_name or (name == "apply_patch" and self.schemas[name].get("required") == ["input"]
                                      and self.schemas[name].get("properties") == {"input": {"type": "string"}}):
                header += "<parameter=input>\n"
            node = self.root
            for token in tok.encode(header, add_special_tokens=False).ids:
                node = node.setdefault(token, {})
            node[None] = (name, header)
        self.separators = set()
        for whitespace in ("\n", "\n\n", " ", "\r\n"):
            ids = tok.encode(whitespace, add_special_tokens=False).ids
            self.separators.update(t for t in ids if tok.decode([t], skip_special_tokens=False).isspace())
        self.node = self.name = self.header = None
        self.body = []
        self.can_close = False
        # Constraint.plan verifies <=7 drafts, legal_prefix <=32. Keep enough
        # snapshots across a complete call boundary without retaining all turns.
        self.history = deque(maxlen=64)
        self.error = None
        self.rows = {}
        self.ends_in_lf = lru_cache(maxsize=512)(
            lambda t: tok.decode([t], skip_special_tokens=False).endswith("\n"))

    def _valid_end(self, token):
        if not self.ends_in_lf(token):
            return False
        # The delimiter may span individual byte/character tokens. This cheap
        # suffix check avoids re-decoding a growing script at each newline.
        if not self.tok.decode(self.body[-16:], skip_special_tokens=False).endswith("</function>\n"):
            return False
        block = self.header + self.tok.decode(self.body, skip_special_tokens=False)
        try:
            call = parse_body(block, self.schemas)
        except EnvelopeError:
            return False
        args = call["arguments"]
        schema = self.schemas[self.name]
        if self.name == self.exec_name:
            return set(args) == {"input"} and isinstance(args["input"], str) and bool(args["input"].strip())
        if schema.get("additionalProperties") is False and args.keys() - (schema.get("properties") or {}).keys():
            return False
        return all(key in args for key in schema.get("required", []))

    def _limits(self):
        """(allowlist or None, banlist) in the current grammar state."""
        if self.state == "header":
            return self.node.keys(), ()
        if self.state == "between":
            return self.separators | self.eos | ({self.open} if self.parallel else set()), ()
        if self.state == "required":
            return self.separators | {self.open}, ()
        if self.state == "thinking":
            return None, {self.open, self.close, self.im_start} | (self.eos if self.required else set())
        if self.state == "body":
            return None, self.eos | {self.im_start, self.think, self.end_think, self.open} | (
                set() if self.can_close else {self.close})
        return None, {self.close, self.im_start}

    def consume_token(self, token):
        token = int(token)
        allowed, banned = self._limits()
        if token in banned or (allowed is not None and token not in allowed):
            self.error = "token rejected by Code Mode envelope"
            return False
        self.history.append((self.state, self.node, self.name, self.header,
                             self.body, len(self.body), self.can_close))
        if self.state == "thinking":
            if token == self.end_think:
                self.state = "required" if self.required else "text"
        elif self.state == "header":
            self.node = self.node[token]
            if None in self.node:
                self.name, self.header = self.node[None]
                self.state, self.body, self.can_close = "body", [], False
        elif self.state == "body":
            if token == self.close:
                self.state = "between"
            else:
                self.body.append(token)
                self.can_close = self._valid_end(token)
        elif token == self.open:
            self.node, self.state = self.root, "header"
        elif self.state == "text" and token == self.think:
            self.state = "thinking"
        return True

    def rollback(self, count):
        for _ in range(count):
            self.state, self.node, self.name, self.header, self.body, length, self.can_close = self.history.pop()
            del self.body[length:]
        self.error = None

    def compute_ff_tokens(self):
        node = self.node
        out = []
        if self.state == "header":
            while len(node) == 1 and None not in node:
                (token, node), = node.items()
                out.append(token)
        return out

    def unsafe_compute_mask_ptr(self, ptr, nbytes):
        allowed, banned = self._limits()
        # Static masks for free text, raw code and inter-call separators. The
        # header nodes also repeat during lookahead and rollback.
        key = (self.state, id(self.node) if self.state == "header" else self.can_close, nbytes)
        row = self.rows.get(key)
        if row is None:
            row = np.full(nbytes // 4, 0xFFFFFFFF if allowed is None else 0, np.uint32)
            for t in banned if allowed is None else allowed:
                if t is None or not 0 <= t < len(row) * 32:
                    continue
                bit = 1 << (t % 32)
                if allowed is None:
                    row[t // 32] &= np.uint32(0xFFFFFFFF ^ bit)
                else:
                    row[t // 32] |= np.uint32(bit)
            # Each row is vocabulary-sized. Do not keep one per tool-name token
            # on large deferred catalogs.
            if self.state != "header":
                self.rows[key] = row
        ctypes.memmove(ptr, row.ctypes.data, nbytes)

    def is_accepting(self):
        return self.state in ("between", "text") or (self.state == "thinking" and not self.required)

    def is_stopped(self):
        return False

    def get_error(self):
        return self.error or ""
