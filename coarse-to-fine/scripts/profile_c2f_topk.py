#!/usr/bin/env python3
"""Profile C2F Top-K tradeoffs against a no-C2F baseline."""

import argparse
import copy
import csv
import gc
import json
import math
import os
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

SCRIPT_DIR = Path(__file__).resolve().parent
C2F_ROOT = SCRIPT_DIR.parent
PROJECT_ROOT = C2F_ROOT.parent
PROJECT_TEST_DIR = PROJECT_ROOT / "test"
C2F_TEST_DIR = C2F_ROOT / "test"

for path in (str(C2F_ROOT), str(C2F_TEST_DIR), str(PROJECT_TEST_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)

import torch
from PIL import Image, ImageDraw

from config import DEFAULT_MODEL, MODEL_CONFIGS
from model_ottc import OTTCQwen3VLModel


def parse_args() -> argparse.Namespace:
    default_output = PROJECT_ROOT / "output" / "c2f-ottc"
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    default_json = default_output / f"profile_topk_{timestamp}.json"
    default_csv = default_output / f"profile_topk_{timestamp}.csv"

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL, choices=sorted(MODEL_CONFIGS.keys()))
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--ottc-weights", default=str(default_output / "ottc_weights.pt"))
    parser.add_argument("--ottc-config", default=str(default_output / "ottc_config.json"))
    parser.add_argument("--c2f-weights", default=str(default_output / "c2f_weights.pt"))
    parser.add_argument("--c2f-config", default=str(default_output / "c2f_config.json"))
    parser.add_argument("--lora-adapter", default=str(default_output))
    parser.add_argument("--topk-list", nargs="+", type=int, default=[128, 64, 16, 4])
    parser.add_argument("--num-frames", type=int, default=7)
    parser.add_argument("--image-size", type=int, default=1024)
    parser.add_argument("--decode-steps", type=int, default=32,
                        help="Number of one-token decode forwards after prefill.")
    parser.add_argument("--warmup-runs", type=int, default=1)
    parser.add_argument("--repeat-runs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--system-prompt", default=(
        "You are a remote sensing temporal analysis assistant. "
        "Answer with a single option letter when possible."
    ))
    parser.add_argument("--prompt-text", default=(
        "Given the 7 yearly satellite images, what is the dominant temporal trend in the scene?"
    ))
    parser.add_argument("--options-text", default="A. Expansion, B. Decline, C. Stable, D. Mixed")
    parser.add_argument("--max-topk", type=int, default=None,
                        help="Optional safety cap applied before running each requested topk.")
    parser.add_argument("--save-json", default=str(default_json))
    parser.add_argument("--save-csv", default=str(default_csv))
    parser.add_argument("--skip-baseline", action="store_true")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_optional_path(path_str: Optional[str]) -> Optional[str]:
    if not path_str:
        return None
    path = Path(path_str)
    return str(path) if path.exists() else None


def build_model_config(args: argparse.Namespace) -> Dict[str, Any]:
    cfg = copy.deepcopy(MODEL_CONFIGS[args.model])
    if args.model_path:
        cfg["model_path"] = args.model_path
    cfg["device_map"] = args.device_map
    cfg["ottc_weights_path"] = resolve_optional_path(args.ottc_weights)
    cfg["ottc_config_path"] = resolve_optional_path(args.ottc_config)
    cfg["c2f_weights_path"] = resolve_optional_path(args.c2f_weights)
    cfg["c2f_config_path"] = resolve_optional_path(args.c2f_config)
    cfg["lora_adapter_path"] = resolve_optional_path(args.lora_adapter)

    if cfg["ottc_weights_path"] is None:
        raise FileNotFoundError(f"Missing OTTC weights: {args.ottc_weights}")
    if cfg["c2f_weights_path"] is None and cfg["c2f_config_path"] is None:
        raise FileNotFoundError(
            "Need C2F weights or config so the profiling model can build the C2F path."
        )
    return cfg


def build_synthetic_messages(
    num_frames: int,
    image_size: int,
    system_prompt: str,
    prompt_text: str,
    options_text: str,
) -> List[Dict[str, Any]]:
    content: List[Dict[str, Any]] = []
    for idx in range(num_frames):
        year = 2018 + idx
        prefix = f"{year}:" if idx == 0 else f"\n{year}:"
        content.append({"type": "text", "text": prefix})
        content.append({"type": "image", "image": make_synthetic_image(idx, image_size)})

    content.append({
        "type": "text",
        "text": f"\n\n{prompt_text}\nChoose from: {options_text}",
    })
    return [
        {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
        {"role": "user", "content": content},
    ]


def make_synthetic_image(index: int, image_size: int) -> Image.Image:
    base = (40 + 23 * index) % 255
    image = Image.new("RGB", (image_size, image_size), (base, (base * 2) % 255, (base * 3) % 255))
    draw = ImageDraw.Draw(image)
    line_step = max(image_size // 12, 8)
    width = max(image_size // 256, 2)
    accent = ((base + 80) % 255, (base + 140) % 255, (base + 200) % 255)
    for offset in range(0, image_size, line_step):
        draw.line((0, offset, image_size, (offset + image_size // 5) % image_size), fill=accent, width=width)
        draw.line((offset, 0, (offset + image_size // 4) % image_size, image_size), fill=accent[::-1], width=width)
    rect = image_size // 8
    draw.rectangle((rect, rect, image_size - rect, image_size - rect), outline=(255, 255, 255), width=width)
    return image


def prepare_inputs(wrapper: OTTCQwen3VLModel, messages: List[Dict[str, Any]]) -> Dict[str, Any]:
    inputs = wrapper.processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )
    model_device = wrapper.model.device
    return {
        key: value.to(model_device) if hasattr(value, "to") else value
        for key, value in inputs.items()
    }


def infer_metric_device(model: torch.nn.Module) -> Optional[torch.device]:
    if not torch.cuda.is_available():
        return None

    hf_device_map = getattr(model, "hf_device_map", None)
    devices = set()
    if hf_device_map:
        for value in hf_device_map.values():
            if isinstance(value, int):
                devices.add(f"cuda:{value}")
            elif isinstance(value, str) and value.startswith("cuda"):
                devices.add(value)
    if not devices:
        device = next(model.parameters()).device
        if device.type == "cuda":
            return device
        return None
    if len(devices) != 1:
        raise RuntimeError(
            f"Profiling script expects a single CUDA device, but model spans: {sorted(devices)}"
        )
    return torch.device(next(iter(devices)))


def clone_inputs(inputs: Dict[str, Any]) -> Dict[str, Any]:
    cloned: Dict[str, Any] = {}
    for key, value in inputs.items():
        if torch.is_tensor(value):
            cloned[key] = value.clone()
        else:
            cloned[key] = value
    return cloned


def run_profile_case(
    wrapper: OTTCQwen3VLModel,
    base_inputs: Dict[str, Any],
    metric_device: Optional[torch.device],
    topk: Optional[int],
    disable_c2f: bool,
    decode_steps: int,
) -> Dict[str, Any]:
    model = wrapper.model
    model.eval()
    model._disable_c2f_for_profile = disable_c2f
    if hasattr(model, "c2f") and model.c2f is not None and topk is not None:
        model.c2f.topk = int(topk)

    inputs = clone_inputs(base_inputs)
    if metric_device is not None:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(metric_device)
        torch.cuda.synchronize(metric_device)

    with torch.no_grad():
        prefill_start = time.perf_counter()
        outputs = model(**inputs, use_cache=True, return_dict=True)
        if metric_device is not None:
            torch.cuda.synchronize(metric_device)
        prefill_ms = (time.perf_counter() - prefill_start) * 1000.0

        past_kv = outputs.past_key_values
        next_logits = outputs.logits[:, -1, :]
        decode_start = time.perf_counter()
        current_token = next_logits.argmax(dim=-1, keepdim=True)
        for _ in range(decode_steps):
            kv_len = past_kv.get_seq_length()
            cache_position = torch.arange(kv_len, kv_len + 1, device=current_token.device)
            decode_out = model(
                input_ids=current_token,
                past_key_values=past_kv,
                cache_position=cache_position,
                use_cache=True,
                return_dict=True,
            )
            past_kv = decode_out.past_key_values
            next_logits = decode_out.logits[:, -1, :]
            current_token = next_logits.argmax(dim=-1, keepdim=True)
        if metric_device is not None:
            torch.cuda.synchronize(metric_device)
        decode_ms = (time.perf_counter() - decode_start) * 1000.0

    profile = copy.deepcopy(getattr(model, "_last_c2f_profile", None)) or {}
    profile.update({
        "prefill_ms": prefill_ms,
        "decode_ms": decode_ms,
        "total_ms": prefill_ms + decode_ms,
        "decode_steps": int(decode_steps),
    })
    if metric_device is not None:
        profile["peak_alloc_mb"] = torch.cuda.max_memory_allocated(metric_device) / (1024 ** 2)
        profile["peak_reserved_mb"] = torch.cuda.max_memory_reserved(metric_device) / (1024 ** 2)
    else:
        profile["peak_alloc_mb"] = None
        profile["peak_reserved_mb"] = None
    return profile


def linear_flops(tokens: int, dim_in: int, dim_out: int) -> float:
    return float(2 * tokens * dim_in * dim_out)


def attention_flops(query_len: int, key_len: int, hidden_size: int) -> float:
    return float(4 * query_len * key_len * hidden_size)


def estimate_transformer_prefill_flops(
    seq_len: int,
    hidden_size: int,
    intermediate_size: int,
    num_layers: int,
    vocab_size: Optional[int],
) -> float:
    per_layer = (
        8 * seq_len * hidden_size * hidden_size
        + 6 * seq_len * hidden_size * intermediate_size
        + 4 * seq_len * seq_len * hidden_size
    )
    total = float(num_layers * per_layer)
    if vocab_size:
        total += linear_flops(seq_len, hidden_size, vocab_size)
    return total


def estimate_transformer_decode_flops(
    prefill_seq_len: int,
    decode_steps: int,
    hidden_size: int,
    intermediate_size: int,
    num_layers: int,
    vocab_size: Optional[int],
) -> float:
    total = 0.0
    for step in range(decode_steps):
        context_len = prefill_seq_len + step
        per_layer = (
            8 * hidden_size * hidden_size
            + 6 * hidden_size * intermediate_size
            + 4 * context_len * hidden_size
        )
        total += float(num_layers * per_layer)
        if vocab_size:
            total += linear_flops(1, hidden_size, vocab_size)
    return total


def estimate_qwen_vision_flops(profile: Dict[str, Any], model_config: Any) -> Optional[float]:
    per_image = profile.get("per_image_original_tokens") or []
    if not per_image:
        return None
    seq_len = int(per_image[0])
    num_images = len(per_image)
    hidden_size = getattr(model_config, "hidden_size", None)
    intermediate_size = getattr(model_config, "intermediate_size", None)
    num_layers = getattr(model_config, "depth", None) or getattr(model_config, "num_hidden_layers", None)
    if hidden_size is None or num_layers is None:
        return None
    if intermediate_size is None:
        intermediate_size = 4 * hidden_size
    per_image_flops = estimate_transformer_prefill_flops(
        seq_len=seq_len,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_layers=num_layers,
        vocab_size=None,
    )
    return float(num_images * per_image_flops)


def estimate_c2f_flops(profile: Dict[str, Any], text_tokens: int, c2f_module: Any) -> float:
    if not profile.get("has_c2f"):
        return 0.0

    num_frames = int(profile.get("num_frames") or 0)
    original_per_image = profile.get("per_image_original_tokens") or []
    fine_tokens = int(original_per_image[0]) if original_per_image else 0
    coarse_block_count = int(profile.get("coarse_block_count") or 0)
    if num_frames <= 0 or fine_tokens <= 0 or coarse_block_count <= 0:
        return 0.0

    d_model = int(c2f_module.d_model)
    flops = 0.0
    block_size = int(getattr(c2f_module, "block_size", 1))

    if getattr(c2f_module, "use_spatial_conv", False):
        kernel = int(c2f_module.spatial_conv.kernel_size[0])
        flops += float(2 * num_frames * fine_tokens * d_model * kernel * kernel)

    pool_factor = max(block_size * block_size, 1)
    flops += float(2 * num_frames * coarse_block_count * d_model * pool_factor)

    saliency = c2f_module.saliency
    if getattr(saliency, "variance_only", False):
        if num_frames > 1:
            flops += float(num_frames * coarse_block_count * d_model)
        return flops

    n_visual = num_frames * coarse_block_count
    flops += linear_flops(n_visual, d_model, d_model)  # q
    flops += linear_flops(text_tokens, d_model, d_model) * 2  # k, v
    flops += linear_flops(n_visual, d_model, d_model)  # o
    flops += attention_flops(n_visual, text_tokens, d_model)

    hidden_dim = max(int(d_model * 0.25), 1)
    flops += linear_flops(n_visual, d_model, hidden_dim)
    flops += linear_flops(n_visual, hidden_dim, 1)

    if getattr(saliency, "use_temporal_fusion", False):
        fusion_hidden = int(getattr(saliency.temporal_fusion[0], "out_features", 16))
        flops += linear_flops(coarse_block_count, 2, fusion_hidden)
        flops += linear_flops(coarse_block_count, fusion_hidden, 1)
    return flops


def estimate_ottc_flops(profile: Dict[str, Any], text_tokens: int, ottc_module: Any) -> float:
    num_frames = int(profile.get("num_frames") or 0)
    mixed_tokens = int(profile.get("mixed_visual_tokens") or 0)
    if num_frames <= 0 or mixed_tokens <= 0:
        return 0.0

    d_model = int(ottc_module.d_model)
    num_layers = int(ottc_module.num_layers)
    per_image_tokens = profile.get("per_image_n_mixed") or []
    homogeneous = bool(per_image_tokens) and len(set(per_image_tokens)) == 1
    seq_per_frame = int(per_image_tokens[0]) if homogeneous and per_image_tokens else None
    skip_spatial_conv = bool(profile.get("has_c2f"))

    flops = 0.0
    if num_frames > 1 and homogeneous and seq_per_frame is not None:
        if not skip_spatial_conv:
            kernel = int(ottc_module.spatial_conv.kernel_size[0])
            flops += float(2 * num_frames * seq_per_frame * d_model * kernel * kernel)
        for _ in range(num_layers):
            flops += linear_flops(num_frames * seq_per_frame, d_model, d_model) * 4
            flops += float(4 * seq_per_frame * num_frames * num_frames * d_model)
    for _ in range(num_layers):
        flops += linear_flops(mixed_tokens, d_model, d_model) * 2  # q, o
        flops += linear_flops(text_tokens, d_model, d_model) * 2  # k, v
        flops += attention_flops(mixed_tokens, text_tokens, d_model)
    return flops


def estimate_flops(
    profile: Dict[str, Any],
    wrapper: OTTCQwen3VLModel,
    text_tokens: int,
    decode_steps: int,
) -> Dict[str, Optional[float]]:
    text_cfg = wrapper.model.config.text_config
    hidden_size = int(text_cfg.hidden_size)
    intermediate_size = int(getattr(text_cfg, "intermediate_size", 4 * hidden_size))
    num_layers = int(text_cfg.num_hidden_layers)
    vocab_size = int(getattr(wrapper.model.config, "vocab_size", 0) or getattr(text_cfg, "vocab_size", 0) or 0)

    prefill_seq_len = int(profile.get("trimmed_seq_len") or 0)
    llm_prefill = estimate_transformer_prefill_flops(
        seq_len=prefill_seq_len,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_layers=num_layers,
        vocab_size=vocab_size,
    )
    llm_decode = estimate_transformer_decode_flops(
        prefill_seq_len=prefill_seq_len,
        decode_steps=decode_steps,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_layers=num_layers,
        vocab_size=vocab_size,
    )
    c2f_flops = estimate_c2f_flops(profile, text_tokens, getattr(wrapper.model, "c2f", None)) \
        if hasattr(wrapper.model, "c2f") and wrapper.model.c2f is not None else 0.0
    ottc_flops = estimate_ottc_flops(profile, text_tokens, wrapper.model.ottc)
    vision_flops = estimate_qwen_vision_flops(profile, wrapper.model.config.vision_config)

    dynamic_prefill = llm_prefill + c2f_flops + ottc_flops
    dynamic_total = dynamic_prefill + llm_decode
    total_prefill = dynamic_prefill + (vision_flops or 0.0)
    total_all = dynamic_total + (vision_flops or 0.0)
    return {
        "vision_constant_flops": vision_flops,
        "c2f_flops": c2f_flops,
        "ottc_flops": ottc_flops,
        "llm_prefill_flops": llm_prefill,
        "llm_decode_flops": llm_decode,
        "dynamic_prefill_flops": dynamic_prefill,
        "dynamic_total_flops": dynamic_total,
        "total_prefill_flops": total_prefill,
        "total_estimated_flops": total_all,
    }


def safe_mean(values: List[Optional[float]]) -> Optional[float]:
    filtered = [float(v) for v in values if v is not None]
    return statistics.mean(filtered) if filtered else None


def safe_std(values: List[Optional[float]]) -> Optional[float]:
    filtered = [float(v) for v in values if v is not None]
    if len(filtered) < 2:
        return 0.0 if filtered else None
    return statistics.pstdev(filtered)


def summarize_case(
    label: str,
    requested_topk: Optional[int],
    runs: List[Dict[str, Any]],
    flops_runs: List[Dict[str, Optional[float]]],
) -> Dict[str, Any]:
    summary: Dict[str, Any] = {
        "mode": label,
        "requested_topk": requested_topk,
        "num_runs": len(runs),
        "runs": runs,
    }

    numeric_keys = [
        "effective_topk",
        "selected_blocks",
        "coarse_block_count",
        "block_size",
        "num_frames",
        "original_visual_tokens",
        "mixed_visual_tokens",
        "original_seq_len",
        "trimmed_seq_len",
        "prefill_ms",
        "decode_ms",
        "total_ms",
        "peak_alloc_mb",
        "peak_reserved_mb",
    ]
    for key in numeric_keys:
        values = [run.get(key) for run in runs]
        summary[key] = safe_mean(values)
        summary[f"{key}_std"] = safe_std(values)

    status = runs[0].get("status") if runs else None
    summary["status"] = status
    summary["decode_steps"] = runs[0].get("decode_steps") if runs else None
    summary["per_image_original_tokens"] = runs[0].get("per_image_original_tokens") if runs else None
    summary["per_image_n_mixed"] = runs[0].get("per_image_n_mixed") if runs else None

    flop_keys = [
        "vision_constant_flops",
        "c2f_flops",
        "ottc_flops",
        "llm_prefill_flops",
        "llm_decode_flops",
        "dynamic_prefill_flops",
        "dynamic_total_flops",
        "total_prefill_flops",
        "total_estimated_flops",
    ]
    for key in flop_keys:
        values = [run.get(key) for run in flops_runs]
        summary[key] = safe_mean(values)
    return summary


def add_relative_metrics(results: List[Dict[str, Any]]) -> None:
    if not results:
        return
    baseline = results[0]
    base_visual = baseline.get("mixed_visual_tokens")
    base_seq = baseline.get("trimmed_seq_len")
    base_prefill_ms = baseline.get("prefill_ms")
    base_total_ms = baseline.get("total_ms")
    base_alloc = baseline.get("peak_alloc_mb")
    base_reserved = baseline.get("peak_reserved_mb")
    base_dynamic_prefill = baseline.get("dynamic_prefill_flops")
    base_dynamic_total = baseline.get("dynamic_total_flops")
    base_total_estimated = baseline.get("total_estimated_flops")

    for row in results:
        row["visual_compression_ratio"] = ratio_reduction(row.get("mixed_visual_tokens"), base_visual)
        row["seq_compression_ratio"] = ratio_reduction(row.get("trimmed_seq_len"), base_seq)
        row["prefill_speedup"] = ratio_speedup(base_prefill_ms, row.get("prefill_ms"))
        row["total_speedup"] = ratio_speedup(base_total_ms, row.get("total_ms"))
        row["alloc_memory_reduction"] = ratio_reduction(row.get("peak_alloc_mb"), base_alloc)
        row["reserved_memory_reduction"] = ratio_reduction(row.get("peak_reserved_mb"), base_reserved)
        row["dynamic_prefill_flops_reduction"] = ratio_reduction(
            row.get("dynamic_prefill_flops"), base_dynamic_prefill
        )
        row["dynamic_total_flops_reduction"] = ratio_reduction(
            row.get("dynamic_total_flops"), base_dynamic_total
        )
        row["total_flops_reduction"] = ratio_reduction(
            row.get("total_estimated_flops"), base_total_estimated
        )


def ratio_reduction(current: Optional[float], baseline: Optional[float]) -> Optional[float]:
    if current is None or baseline in (None, 0):
        return None
    return 1.0 - (float(current) / float(baseline))


def ratio_speedup(baseline: Optional[float], current: Optional[float]) -> Optional[float]:
    if baseline is None or current in (None, 0):
        return None
    return float(baseline) / float(current)


def save_results(results: List[Dict[str, Any]], save_json: str, save_csv: str) -> None:
    json_path = Path(save_json)
    csv_path = Path(save_csv)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    csv_fields = [
        "mode",
        "status",
        "requested_topk",
        "effective_topk",
        "coarse_block_count",
        "selected_blocks",
        "num_frames",
        "original_visual_tokens",
        "mixed_visual_tokens",
        "visual_compression_ratio",
        "original_seq_len",
        "trimmed_seq_len",
        "seq_compression_ratio",
        "prefill_ms",
        "decode_ms",
        "total_ms",
        "prefill_speedup",
        "total_speedup",
        "peak_alloc_mb",
        "peak_reserved_mb",
        "alloc_memory_reduction",
        "reserved_memory_reduction",
        "vision_constant_flops",
        "c2f_flops",
        "ottc_flops",
        "llm_prefill_flops",
        "llm_decode_flops",
        "dynamic_prefill_flops",
        "dynamic_total_flops",
        "dynamic_prefill_flops_reduction",
        "dynamic_total_flops_reduction",
        "total_estimated_flops",
        "total_flops_reduction",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        for row in results:
            writer.writerow({field: row.get(field) for field in csv_fields})


def count_text_tokens(inputs: Dict[str, Any], model: torch.nn.Module) -> int:
    ids = inputs["input_ids"]
    image_token_id = model.config.image_token_id
    video_token_id = model.config.video_token_id
    mask = (ids != image_token_id) & (ids != video_token_id)
    return int(mask.sum().item())


def print_summary_table(results: List[Dict[str, Any]]) -> None:
    print("\n=== Top-K Profile Summary ===")
    for row in results:
        print(
            f"{row['mode']:>8} | status={row.get('status')} | "
            f"req={row.get('requested_topk')} eff={row.get('effective_topk')} | "
            f"visual={row.get('mixed_visual_tokens'):.1f}/{row.get('original_visual_tokens'):.1f} | "
            f"prefill_ms={row.get('prefill_ms'):.2f} | total_ms={row.get('total_ms'):.2f} | "
            f"prefill_speedup={format_optional(row.get('prefill_speedup'))} | "
            f"total_speedup={format_optional(row.get('total_speedup'))}"
        )


def format_optional(value: Optional[float]) -> str:
    if value is None:
        return "n/a"
    return f"{value:.3f}"


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    cfg = build_model_config(args)
    wrapper = OTTCQwen3VLModel(args.model, cfg)
    wrapper.load()

    if not hasattr(wrapper.model, "ottc"):
        raise RuntimeError("Loaded model does not contain OTTC.")
    if not hasattr(wrapper.model, "c2f") or wrapper.model.c2f is None:
        raise RuntimeError("Loaded model does not contain C2F; cannot compare Top-K settings.")

    metric_device = infer_metric_device(wrapper.model)
    messages = build_synthetic_messages(
        num_frames=args.num_frames,
        image_size=args.image_size,
        system_prompt=args.system_prompt,
        prompt_text=args.prompt_text,
        options_text=args.options_text,
    )
    base_inputs = prepare_inputs(wrapper, messages)
    text_tokens = count_text_tokens(base_inputs, wrapper.model)

    cases: List[Dict[str, Any]] = []
    if not args.skip_baseline:
        cases.append({"label": "no_c2f", "topk": None, "disable_c2f": True})
    for requested_topk in args.topk_list:
        topk = min(requested_topk, args.max_topk) if args.max_topk is not None else requested_topk
        cases.append({
            "label": f"topk_{requested_topk}",
            "topk": topk,
            "disable_c2f": False,
            "requested_topk": requested_topk,
        })

    results: List[Dict[str, Any]] = []
    for case in cases:
        label = case["label"]
        requested_topk = case.get("requested_topk", case.get("topk"))
        topk = case.get("topk")
        disable_c2f = bool(case["disable_c2f"])
        print(f"\n[profile] {label} (disable_c2f={disable_c2f}, topk={topk})")

        for _ in range(args.warmup_runs):
            run_profile_case(
                wrapper=wrapper,
                base_inputs=base_inputs,
                metric_device=metric_device,
                topk=topk,
                disable_c2f=disable_c2f,
                decode_steps=max(args.decode_steps, 0),
            )

        case_runs: List[Dict[str, Any]] = []
        flop_runs: List[Dict[str, Optional[float]]] = []
        for run_idx in range(args.repeat_runs):
            run = run_profile_case(
                wrapper=wrapper,
                base_inputs=base_inputs,
                metric_device=metric_device,
                topk=topk,
                disable_c2f=disable_c2f,
                decode_steps=max(args.decode_steps, 0),
            )
            flop_estimate = estimate_flops(
                profile=run,
                wrapper=wrapper,
                text_tokens=text_tokens,
                decode_steps=max(args.decode_steps, 0),
            )
            run.update(flop_estimate)
            case_runs.append(run)
            flop_runs.append(flop_estimate)
            print(
                f"  run {run_idx + 1}/{args.repeat_runs}: "
                f"prefill={run['prefill_ms']:.2f} ms, total={run['total_ms']:.2f} ms, "
                f"visual={run.get('mixed_visual_tokens')}"
            )

        results.append(summarize_case(label, requested_topk, case_runs, flop_runs))

    add_relative_metrics(results)
    save_results(results, args.save_json, args.save_csv)
    print_summary_table(results)
    print(f"\nSaved JSON: {args.save_json}")
    print(f"Saved CSV : {args.save_csv}")


if __name__ == "__main__":
    main()
