"""Measure the pinned Qwen4 runtime's actual prompt IDs on isolated real-CLI smoke requests."""
import argparse
import collections
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
from types import SimpleNamespace
from urllib.request import urlopen


MODEL = "Qwen/Qwen4-35B-A3B"
REVISION = "419177ea04cb65420652f61bbf7a37ae66b53a9b"
TOKENIZER_SHA256 = "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e"


def fetch(model):
    """Download only the two public compatibility files that QEngine copies during conversion."""
    base = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/tokenizer-compat"
    model.mkdir(parents=True, exist_ok=True)
    for name in ("tokenizer.json", "chat_template.jinja"):
        with urlopen(base + "/" + name, timeout=90) as response:
            data = response.read(32_000_001)
            revision = response.headers.get("x-repo-commit")
        if len(data) > 32_000_000 or revision and revision != REVISION:
            raise ValueError("Unexpected Hugging Face fixture response")
        if name == "tokenizer.json" and hashlib.sha256(data).hexdigest() != TOKENIZER_SHA256:
            raise ValueError("Qwen4 tokenizer SHA-256 mismatch")
        (model / name).write_bytes(data)
    # Profile.tokenizer() selects and patches this family's tokenizer from the model directory.
    (model / "config.json").write_text('{"model_type":"qwen4_moe"}', encoding="utf-8")


def measure(source, model, requests):
    # Run once per checkout in a separate process, using that revision's real application code.
    sys.path.insert(0, str(source.resolve() / "server"))
    from app import Generator, Template, openai_messages, template_kwargs
    from codex_history import prepare_history
    from codex_responses import translate
    from codex_tool_protocol import ToolRegistry
    from content_markers import Markers
    from model_profile import Profile
    from think_budget import QWEN4_RULES

    gen = Generator.__new__(Generator)
    gen.profile = Profile(model)
    assert gen.profile.q35
    gen.tok, spec, _ = gen.profile.tokenizer()
    gen.marks = Markers(gen.tok, spec)
    gen.tmpl = Template(model / "chat_template.jinja")
    gen.seg_cache, gen.gen_turns = collections.OrderedDict(), {}
    gen.seg_lock, gen.seg_tokens = threading.Lock(), 0
    gen.args = SimpleNamespace(sort_tools=1, merge_system=gen.profile.defaults["merge_system"],
                               drop_empty_turns=gen.profile.defaults["drop_empty_turns"])
    gen.vision = None
    counts, prefix, previous = [], [], []
    for body in json.loads(requests.read_text(encoding="utf-8")):
        registry = ToolRegistry()
        ctx = prepare_history(body, None, {})
        chat, _ = translate(ctx.body, ctx.history, None, registry)
        tools = chat["tools"]
        if (source / "server" / "qwen_tool_envelope.py").exists():
            from qwen_tool_envelope import prompt_tools
            tools = prompt_tools(tools, registry.code_mode_exec, registry.code_mode_shell,
                                 registry.code_mode_wait, registry.code_mode_discovery)
        kw = QWEN4_RULES.client_effort(template_kwargs(chat, True, "xhigh", off=QWEN4_RULES.off))
        ids, _ = gen.prompt(openai_messages(chat["messages"]), tools, kw)
        counts.append(len(ids))
        prefix.append(next((i for i, (a, b) in enumerate(zip(ids, previous)) if a != b),
                           min(len(ids), len(previous))))
        previous = list(ids)
    return {"prompt_tokens": counts, "previous_prefix_tokens": prefix}


def compare(baseline, model, requests):
    script = Path(__file__).resolve()
    stats = {}
    for name, source in (("before", baseline), ("current", script.parents[1])):
        command = [sys.executable, str(script), "measure", str(source), str(model), str(requests)]
        result = subprocess.check_output(command, text=True)
        stats[name] = json.loads(result)
    report = {"model": MODEL, "revision": REVISION, "tokenizer_sha256": TOKENIZER_SHA256, **stats}
    print(json.dumps(report, sort_keys=True))
    if "GITHUB_STEP_SUMMARY" in os.environ:
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as summary:
            summary.write("### Isolated Codex requests with the Qwen4 checkpoint template\n\n")
            summary.write("| Turn | Baseline prompt tokens | Current prompt tokens | Current shared prefix |\n")
            summary.write("| --- | ---: | ---: | ---: |\n")
            for i, (a, b, p) in enumerate(zip(stats["before"]["prompt_tokens"], stats["current"]["prompt_tokens"],
                                               stats["current"]["previous_prefix_tokens"]), 1):
                summary.write(f"| {i} | {a} | {b} | {p} |\n")
    if len(stats["current"]["prompt_tokens"]) != 3:
        raise AssertionError("Expected initial, yielded-cell replay, and resumed-cell replay")
    if stats["current"]["prompt_tokens"][0] >= stats["before"]["prompt_tokens"][0]:
        raise AssertionError("Code Mode's initial prompt did not shrink on the fixed real-CLI workload")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="command", required=True)
    cmds.add_parser("fetch").add_argument("model", type=Path)
    for name, source_name in (("measure", "source"), ("compare", "baseline")):
        sub = cmds.add_parser(name)
        for arg in (source_name, "model", "requests"):
            sub.add_argument(arg, type=Path)
    options = parser.parse_args()
    if options.command == "fetch":
        fetch(options.model)
    elif options.command == "measure":
        print(json.dumps(measure(options.source, options.model, options.requests)))
    else:
        compare(options.baseline, options.model, options.requests)
