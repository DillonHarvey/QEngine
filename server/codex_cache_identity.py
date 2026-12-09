"""Compatibility signature for Qwen's persisted KV manifests.

Per-request tools and instructions enter the native prefix key as rendered token
IDs. Keeping them out of the global signature preserves common-prefix reuse.
"""
import hashlib
from pathlib import Path


def prompt_cache_signature(model_directory, tokenizer_json, template_path):
    model = Path(model_directory)
    digest = hashlib.sha256()

    def include(label, data):
        digest.update(label.encode("utf-8") + b"\0")
        digest.update(len(data).to_bytes(8, "big"))
        digest.update(data)

    include("layout", b"qwen-codex-xml-v2")
    include("tokenizer", tokenizer_json.encode("utf-8"))
    include("template", Path(template_path).read_bytes())
    for name in ("config.json", "model.safetensors.index.json", "quantization_config.json"):
        if (model / name).is_file():
            include(name, (model / name).read_bytes())
    for shard in sorted(model.glob("*.safetensors")):
        stat = shard.stat()
        # The engine also fingerprints path, native build and tensor layout.
        include(shard.name, str((stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino)).encode())
    return digest.hexdigest()
