"""
Convert remote sensing temporal analysis training data (choice/text/short variants)
to LLaVA format for SFT training with per-sample system prompts.

Output: /path/to/data/train/qwen3vl_mixed_train_v2.json
"""

import json
import random
import importlib.util
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
OUTPUT = BASE_DIR / "../../qwen3vl_mixed_train_v2.json"

# ============================================================================
# Load system_prompt modules dynamically
# ============================================================================

def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

choice_sp_mod = load_module("sp_c", BASE_DIR / "system_prompt.py")
text_sp_mod   = load_module("sp_t", BASE_DIR / "train_data_text/system_prompt.py")
short_sp_mod  = load_module("sp_s", BASE_DIR / "train_data_text_short/system_prompt.py")

CHOICE_PROMPTS = choice_sp_mod.SYSTEM_PROMPTS
TEXT_PROMPTS   = text_sp_mod.SYSTEM_PROMPTS
SHORT_PROMPTS  = short_sp_mod.SYSTEM_PROMPTS

# ============================================================================
# Variant definitions: (directory, answer_field, has_options, sp_dict, suffix_pattern)
# ============================================================================

VARIANTS = [
    {
        "name": "choice",
        "dir": BASE_DIR,
        "glob": "*_train.json",
        "answer_field": "ground_truth_option",
        "has_options": True,
        "sp_dict": CHOICE_PROMPTS,
        "id_code": "C",
    },
    {
        "name": "text",
        "dir": BASE_DIR / "train_data_text",
        "glob": "*_Train_Text.json",
        "answer_field": "nl_answer",
        "has_options": False,
        "sp_dict": TEXT_PROMPTS,
        "id_code": "T",
    },
    {
        "name": "short",
        "dir": BASE_DIR / "train_data_text_short",
        "glob": "*_Train_Short.json",
        "answer_field": "short_answer",
        "has_options": False,
        "sp_dict": SHORT_PROMPTS,
        "id_code": "S",
    },
]

# ============================================================================
# Format helpers
# ============================================================================

def is_cross_view(filename):
    return "Cross_View" in filename


def format_single(time_stamps, question, options_str=None):
    imgs = [f"{ts[:4]}:<image>" for ts in time_stamps]
    temporal = "\n".join(imgs)
    if options_str:
        return f"{temporal}\n\n{question}\nChoose from: {options_str}"
    return f"{temporal}\n\n{question}"


def format_cross_view(ts1, ts2, question, options_str=None):
    r1 = "Region#1:\n" + "\n".join(f"{ts[:4]}:<image>" for ts in ts1)
    r2 = "Region#2:\n" + "\n".join(f"{ts[:4]}:<image>" for ts in ts2)
    if options_str:
        return f"{r1}\n\n{r2}\n\n{question}\nChoose from: {options_str}"
    return f"{r1}\n\n{r2}\n\n{question}"


# ============================================================================
# Build ID base from filename (strip variant-specific suffixes)
# ============================================================================

def make_id_base(filename):
    base = filename
    for suffix in ["_train.json", "_Train_Text.json", "_Train_Short.json"]:
        base = base.replace(suffix, "")
    return base


# ============================================================================
# Convert a single entry
# ============================================================================

def convert_entry(entry, filename, variant_cfg, idx):
    is_cv = is_cross_view(filename)
    prompt_text = entry.get("prompts") or entry.get("prompt", "")

    # Images
    if is_cv:
        images = entry["image_list_1"] + entry["image_list_2"]
    else:
        images = entry["image_list"]

    # Build user message
    opts = entry.get("options_str") if variant_cfg["has_options"] else None
    if is_cv:
        user_msg = format_cross_view(
            entry["time_stamps_1"], entry["time_stamps_2"], prompt_text, opts
        )
    else:
        user_msg = format_single(entry["time_stamps"], prompt_text, opts)

    answer = entry[variant_cfg["answer_field"]]

    # System prompt lookup
    sys_prompt = variant_cfg["sp_dict"].get(filename)
    if sys_prompt is None:
        raise KeyError(
            f"No system prompt for '{filename}' in {variant_cfg['name']} variant. "
            f"Available: {list(variant_cfg['sp_dict'].keys())}"
        )

    id_base = make_id_base(filename)
    sample_id = f"{id_base}_{variant_cfg['id_code']}_{idx}"

    result = {
        "id": sample_id,
        "image": images,
        "system_prompt": sys_prompt,
        "conversations": [
            {"from": "human", "value": user_msg},
            {"from": "gpt", "value": answer},
        ],
    }

    # Add image_groups for cross-view samples so OTTC processes each region independently
    if is_cv:
        result["image_groups"] = [len(entry["image_list_1"]), len(entry["image_list_2"])]

    return result


# ============================================================================
# Main
# ============================================================================

def main():
    all_samples = []
    stats = {}
    cross_view_count = 0

    for variant_cfg in VARIANTS:
        vdir = variant_cfg["dir"]
        json_files = sorted(vdir.glob(variant_cfg["glob"]))
        variant_name = variant_cfg["name"]
        variant_count = 0

        for json_path in json_files:
            filename = json_path.name

            # Skip non-data files (e.g. inside subdirectories picked up by accident)
            if filename not in variant_cfg["sp_dict"]:
                continue

            with open(json_path, "r") as f:
                data = json.load(f)

            for idx, entry in enumerate(data):
                sample = convert_entry(entry, filename, variant_cfg, idx)
                all_samples.append(sample)
                variant_count += 1
                if "image_groups" in sample:
                    cross_view_count += 1

        stats[variant_name] = variant_count
        print(f"[{variant_name}] Converted {variant_count} samples from {len(json_files)} files")

    # Shuffle
    random.seed(42)
    random.shuffle(all_samples)

    # Write output
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT, "w") as f:
        json.dump(all_samples, f, ensure_ascii=False)

    print(f"\nTotal samples: {len(all_samples)}")
    for k, v in stats.items():
        print(f"  {k}: {v}")
    print(f"Cross-view samples (with image_groups): {cross_view_count}")
    print(f"Output: {OUTPUT.resolve()}")

    # Quick validation
    print("\n--- Validation ---")
    for entry in all_samples[:5]:
        n_images = entry["conversations"][0]["value"].count("<image>")
        n_image_list = len(entry["image"])
        assert n_images == n_image_list, (
            f"Image count mismatch: {n_images} tokens vs {n_image_list} files in {entry['id']}"
        )
        assert len(entry["system_prompt"]) > 50, f"System prompt too short for {entry['id']}"
    print("First 5 samples passed validation.")

    # Validate choice vs text variants
    choice_entries = [e for e in all_samples if "_C_" in e["id"]]
    text_entries = [e for e in all_samples if "_T_" in e["id"]]
    short_entries = [e for e in all_samples if "_S_" in e["id"]]

    for e in choice_entries[:10]:
        assert "Choose from:" in e["conversations"][0]["value"], (
            f"Choice entry missing 'Choose from:' in {e['id']}"
        )
    for e in text_entries[:10]:
        assert "Choose from:" not in e["conversations"][0]["value"], (
            f"Text entry has 'Choose from:' in {e['id']}"
        )
    for e in short_entries[:10]:
        assert "Choose from:" not in e["conversations"][0]["value"], (
            f"Short entry has 'Choose from:' in {e['id']}"
        )
    print(f"Choice/Text/Short format checks passed ({len(choice_entries)}/{len(text_entries)}/{len(short_entries)} samples).")

    # Validate image_groups consistency
    cv_samples = [e for e in all_samples if "image_groups" in e]
    non_cv_samples = [e for e in all_samples if "image_groups" not in e]
    for e in cv_samples[:10]:
        groups = e["image_groups"]
        assert sum(groups) == len(e["image"]), (
            f"image_groups sum {sum(groups)} != image count {len(e['image'])} in {e['id']}"
        )
    print(f"image_groups validation passed ({len(cv_samples)} cross-view, {len(non_cv_samples)} single-region).")


if __name__ == "__main__":
    main()
