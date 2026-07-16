"""
将 train_data_pipeline/intermediate/step1_*.json 中的自然语言回答
合并到原始训练数据中，输出到 train_data_text/ 目录。

原始文件不做任何修改。

文件名映射：
  Change_Speed_Substantial_train.json  -->  Change_Speed_Substantial_Train_Text.json

每条数据在原有字段基础上：
  - 新增 nl_answer：自然语言文本回答
  - 保留 ground_truth_option（字母答案）不变
"""

import json
import re
import sys
from pathlib import Path

SUMMARY_DIR = Path(__file__).parent.resolve()
INTERMEDIATE_DIR = SUMMARY_DIR / "train_data_pipeline" / "intermediate"
OUTPUT_DIR = SUMMARY_DIR / "train_data_text"


def rename_to_text(filename):
    """Change_Speed_Substantial_train.json --> Change_Speed_Substantial_Train_Text.json"""
    return filename.replace("_train.json", "_Train_Text.json")


def get_prompt(entry):
    """Handle both 'prompts' and 'prompt' field names."""
    return entry.get("prompts") or entry.get("prompt", "")


def clean_prompt(text):
    """Remove choice-instruction suffixes that don't match nl_answer format."""
    # 1) Bi_Temporal: remove "expanded or reduced" instruction suffixes
    text = re.sub(r',?\s*pick expanded or reduced only\.?\s*$', '', text)
    text = re.sub(r'\s*Choose from expanded or reduced\.?\s*$', '', text)
    text = re.sub(r'\s*Select one:\s*expanded or reduced\.?\s*$', '', text)
    text = re.sub(r',?\s*your answer must be either expanded or reduced\.?\s*$', '', text)

    # 2) Temporal: "Since X, select ALL Y." → "X."
    #    Must run BEFORE generic "Select ALL" removal to avoid leaving orphan "Since..." clause
    text = re.sub(
        r'\s*Since (this (?:area|region) may cover (?:regions|areas) with different changes),'
        r'\s*[Ss]elect ALL applicable transitions\.?\s*$',
        r' \1.', text)

    # 3) Temporal: standalone "Select ALL..." sentences — just remove
    text = re.sub(r'\s*[Ss]elect ALL that apply\.?\s*$', '', text)
    text = re.sub(r'\s*[Ss]elect ALL applicable transitions\.?\s*$', '', text)
    text = re.sub(r'\s*[Ss]elect ALL applicable changes\.?\s*$', '', text)

    # 4) Ensure trailing punctuation
    text = text.rstrip()
    if text and text[-1] not in '.?!':
        text += '.'
    return text


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Collect all original *_train.json files
    source_files = sorted(SUMMARY_DIR.glob("*_train.json"))
    if not source_files:
        print("ERROR: No *_train.json files found in", SUMMARY_DIR)
        sys.exit(1)

    print(f"Found {len(source_files)} source files")
    print(f"Output directory: {OUTPUT_DIR}")
    print()

    total_entries = 0
    total_files = 0
    total_cleaned = 0

    for src_path in source_files:
        fname = src_path.name
        step1_path = INTERMEDIATE_DIR / f"step1_{fname}"

        if not step1_path.exists():
            print(f"  SKIP {fname}: step1 file not found")
            continue

        # Load original data
        with open(src_path, "r", encoding="utf-8") as f:
            original = json.load(f)

        # Load step1 intermediate (contains nl_answer)
        with open(step1_path, "r", encoding="utf-8") as f:
            step1 = json.load(f)

        entries = step1.get("entries", [])

        # Build index -> nl_answer lookup
        nl_lookup = {}
        for e in entries:
            nl_lookup[e["index"]] = e.get("nl_answer", "")

        if len(original) != len(nl_lookup):
            print(f"  WARNING {fname}: count mismatch (original={len(original)}, step1={len(nl_lookup)})")

        # Merge: add nl_answer + clean prompt for each original entry
        merged = []
        missing = 0
        cleaned = 0
        for i, item in enumerate(original):
            new_item = dict(item)
            if i in nl_lookup:
                new_item["nl_answer"] = nl_lookup[i]
            else:
                new_item["nl_answer"] = ""
                missing += 1

            # Clean choice-instruction suffixes from prompt
            prompt_key = "prompts" if "prompts" in new_item else "prompt"
            original_prompt = new_item[prompt_key]
            new_item[prompt_key] = clean_prompt(original_prompt)
            if new_item[prompt_key] != original_prompt:
                cleaned += 1

            merged.append(new_item)

        # Write output
        out_name = rename_to_text(fname)
        out_path = OUTPUT_DIR / out_name
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(merged, f, ensure_ascii=False, indent=2)

        status = f", {missing} missing nl_answer" if missing else ""
        clean_status = f", {cleaned} prompts cleaned" if cleaned else ""
        print(f"  {fname} -> {out_name}  ({len(merged)} entries{status}{clean_status})")
        total_entries += len(merged)
        total_files += 1
        total_cleaned += cleaned

    print()
    print(f"Done: {total_files} files, {total_entries} entries total, {total_cleaned} prompts cleaned")
    print(f"Output: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
