#!/usr/bin/env python3
"""Check the RadixArk Qwen4 DFlash2 BF16 artifact without CUDA or loading tensors.

Expected schema derived from the published config and SGLang DFlash2 modules.
A passing check establishes metadata compatibility, not numerical/model parity.
"""
import argparse
import hashlib
import json
import math
import struct
import sys
from pathlib import Path

H, I, NQ, NKV, D, L, V = 2048, 6144, 16, 2, 128, 5, 248320
BLOCK, WINDOW, MASK, RANK, TOPK = 8, 2048, 248077, 256, 16
TAPS = [19, 23, 27, 31, 35]
EXPECTED_PARAMS = 395_158_784
MAX_HEADER = 100_000_000


class CheckpointError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise CheckpointError(message)


def unique_object(pairs):
    result = {}
    for k, v in pairs:
        require(k not in result, f"duplicate JSON key: {k}")
        result[k] = v
    return result


def parse_json(data):
    def invalid_constant(value):
        raise CheckpointError(f"invalid JSON constant: {value}")
    obj = json.loads(data, object_pairs_hook=unique_object,
                     parse_constant=invalid_constant)
    require(isinstance(obj, dict), "JSON root must be an object")
    return obj


def expected_shapes():
    shapes = {
        "fc.weight": (H, len(TAPS) * H),
        "hidden_norm.weight": (H,), "norm.weight": (H,),
        "candidate_selector.hidden_projection.weight": (RANK, H),
        "candidate_selector.predecessor_codebook": (V, RANK),
        "candidate_selector.successor_codebook": (V, RANK),
    }
    per_layer = {
        "input_layernorm.weight": (H,), "post_attention_layernorm.weight": (H,),
        "self_attn.q_norm.weight": (D,), "self_attn.k_norm.weight": (D,),
        "self_attn.q_proj.weight": (NQ * D, H),
        "self_attn.k_proj.weight": (NKV * D, H),
        "self_attn.v_proj.weight": (NKV * D, H),
        "self_attn.o_proj.weight": (H, NQ * D),
        "mlp.gate_proj.weight": (I, H), "mlp.up_proj.weight": (I, H),
        "mlp.down_proj.weight": (H, I),
    }
    for side in ("attention_conv", "mlp_conv"):
        per_layer[f"{side}.base_kernel"] = (2, 2, H)
        per_layer[f"{side}.kernel_projection.weight"] = (4 * H // 16, H)
    for layer in range(L):
        shapes.update({f"layers.{layer}.{name}": shape for name, shape in per_layer.items()})
    return shapes


def config_fields():
    return {
        "architectures": ["DFlash2DraftModel"], "model_type": "qwen3",
        "hidden_size": H, "intermediate_size": I, "num_hidden_layers": L,
        "num_attention_heads": NQ, "num_key_value_heads": NKV, "head_dim": D,
        "vocab_size": V, "draft_vocab_size": V, "block_size": BLOCK,
        "max_position_embeddings": 1048576, "hidden_act": "silu",
        "rms_norm_eps": 1e-6, "use_gemma_norm": False,
        "is_causal": True, "sliding_window": WINDOW, "use_sliding_window": True,
        "layer_types": ["sliding_attention"] * L, "max_window_layers": L,
        "rope_theta": 10000000, "partial_rotary_factor": 1.0,
        "rope_is_neox_style": True, "is_neox_style": True,
        "attention_bias": False, "attention_dropout": 0.0,
        "attention_sink_bias": False, "has_embed_tokens": False,
        "tie_word_embeddings": False, "torch_dtype": "bfloat16",
    }


def draft_fields():
    return {
        "target_layer_ids": TAPS, "mask_token_id": MASK,
        "block_size": BLOCK, "attention_mode": "gqa", "conv_kernel_size": 2,
        "conv_group_size": 16, "selector_rank": RANK, "selector_top_k": TOPK,
        "output_multiplier": 1.0, "final_logit_softcapping": None,
        "projector_type": None, "attention_sink_bias": False,
        "attention_value_scale": None,
    }


def check_fields(actual, fields, label):
    require(isinstance(actual, dict), f"{label} must be an object")
    for key, value in fields.items():
        require(key in actual, f"missing {label}.{key}")
        got = actual[key]
        # JSON bool must not masquerade as an integer, and vice versa.
        if type(value) is bool or type(got) is bool:
            require(type(got) is type(value), f"{label}.{key}: wrong type")
        require(got == value, f"{label}.{key}: expected {value!r}, got {got!r}")


def check_config(config):
    check_fields(config, config_fields(), "config")
    check_fields(config.get("dflash_config"), draft_fields(), "dflash_config")
    for key in ("rope_scaling", "rope_parameters"):
        check_fields(config.get(key), {
            "rope_theta": 10000000, "partial_rotary_factor": 1.0,
            "rope_type": "default", "use_fope": False,
        }, key)
    require(config.get("dtype", "bfloat16") == "bfloat16", "unsupported draft dtype")


def check_header(path):
    shapes = expected_shapes()
    with path.open("rb") as f:
        size = path.stat().st_size
        raw = f.read(8)
        require(len(raw) == 8, "truncated safetensors header length")
        hlen = struct.unpack("<Q", raw)[0]
        require(2 <= hlen <= MAX_HEADER and hlen <= size - 8,
                "invalid or truncated safetensors header")
        header = parse_json(f.read(hlen))
    require(set(header) - {"__metadata__"} == set(shapes),
            f"tensor names differ: missing={sorted(set(shapes)-set(header))}; "
            f"unexpected={sorted(set(header)-set(shapes)-{'__metadata__'})}")
    spans = []
    total = 0
    for name, shape in shapes.items():
        entry = header[name]
        require(isinstance(entry, dict), f"{name}: invalid metadata")
        require(entry.get("dtype") == "BF16", f"{name}: expected BF16")
        actual = entry.get("shape")
        require(isinstance(actual, list) and all(type(n) is int for n in actual)
                and tuple(actual) == shape, f"{name}: expected shape {shape}, got {actual}")
        offsets = entry.get("data_offsets")
        require(isinstance(offsets, list) and len(offsets) == 2
                and all(type(n) is int for n in offsets), f"{name}: invalid offsets")
        start, end = offsets
        elements = math.prod(shape)
        require(0 <= start <= end <= size - 8 - hlen and end - start == 2 * elements,
                f"{name}: invalid byte range")
        spans.append((start, end, name))
        total += elements
    previous = 0
    for start, end, name in sorted(spans):
        require(start == previous, f"{name}: tensor ranges overlap or leave a hole")
        previous = end
    require(previous == size - 8 - hlen, "unexpected data after final tensor")
    require(total == EXPECTED_PARAMS, "parameter count mismatch")
    return {"tensors": len(shapes), "parameters": total, "weight_bytes": 2 * total,
            "file_bytes": size, "kv_bytes_per_token": 2 * 2 * L * NKV * D,
            "ring_bytes": (WINDOW + 64) * (2 * 2 * L * NKV * D + 4)}


def check_checkpoint(directory, expected_sha256=None):
    path = Path(directory)
    check_config(parse_json((path / "config.json").read_bytes()))
    weights = path / "model.safetensors"
    report = check_header(weights)
    if expected_sha256 is not None:
        require(len(expected_sha256) == 64 and all(c in "0123456789abcdefABCDEF" for c in expected_sha256),
                "expected SHA-256 must contain 64 hexadecimal characters")
        with weights.open("rb") as f:
            actual = hashlib.file_digest(f, "sha256").hexdigest()
        require(actual == expected_sha256.lower(), "checkpoint SHA-256 mismatch")
        report["sha256"] = actual
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--sha256", help="optional trusted expected digest of model.safetensors")
    args = parser.parse_args()
    try:
        print(json.dumps(check_checkpoint(args.directory, args.sha256), indent=2))
    except (OSError, ValueError) as error:
        print(f"Q35 DFlash2 checkpoint rejected: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
