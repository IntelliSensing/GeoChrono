"""
从原始 *_train.json 生成精简回答训练数据到 train_data_text_short/ 目录。

每条数据在原有字段基础上：
  - 新增 short_answer：从 options_list 中按 ground_truth_option 字母索引提取的选项文本
  - prompt 末尾追加随机精简回答指令后缀
  - 对非 Bi_Temporal_Single 的文件，先 clean_prompt 去除选择指令后缀再追加

文件名映射：
  Change_Speed_Substantial_train.json  -->  Change_Speed_Substantial_Train_Short.json
"""

import json
import random
import re
import sys
from pathlib import Path

SUMMARY_DIR = Path(__file__).parent.resolve()
OUTPUT_DIR = SUMMARY_DIR / "train_data_text_short"

# ── 后缀词库 ──────────────────────────────────────────────────────────────

SINGLE_CHOICE_SUFFIXES = [
    "Answer concisely.",
    "Keep your response brief.",
    "Respond with a short answer.",
    "Give a concise answer.",
    "Answer briefly.",
    "Provide a short response.",
    "Reply concisely.",
    "Be brief in your answer.",
]

MULTI_CHOICE_SUFFIXES = [
    "List all applicable answers briefly.",
    "Concisely list all that apply.",
    "Briefly list all correct answers.",
    "Give all applicable answers concisely.",
    "List all that apply in a short response.",
    "Provide all correct answers briefly.",
    "Answer concisely with all that apply.",
    "Briefly state all applicable answers.",
]


# ── 核心函数 ──────────────────────────────────────────────────────────────

def parse_ground_truth_letters(ground_truth_option):
    """'A, B, C.' -> ['A','B','C']；'F.' -> ['F']；'.' -> []"""
    return re.findall(r'[A-Z]', ground_truth_option)


def extract_short_answer(entry, rng, fname):
    """返回选项文本；若无字母返回 None 表示跳过该条。"""
    letters = parse_ground_truth_letters(entry["ground_truth_option"])
    if not letters:
        return None
    options = entry["options_list"]
    texts = [options[ord(c) - ord('A')] for c in letters]

    # Object_History_Memory: 随机用 "-->", "--" 或 "," 连接
    if "Object_History_Memory" in fname:
        sep = rng.choice([" --> ", " -- ", ", "])
        return sep.join(texts)
    return ", ".join(texts)


def clean_prompt(text):
    """Remove choice-instruction suffixes (复用 build_train_text.py 逻辑)."""
    # 1) Bi_Temporal: remove "expanded or reduced" instruction suffixes
    text = re.sub(r',?\s*pick expanded or reduced only\.?\s*$', '', text)
    text = re.sub(r'\s*Choose from expanded or reduced\.?\s*$', '', text)
    text = re.sub(r'\s*Select one:\s*expanded or reduced\.?\s*$', '', text)
    text = re.sub(r',?\s*your answer must be either expanded or reduced\.?\s*$', '', text)

    # 2) Temporal: "Since X, select ALL Y." → "X."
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


def get_suffix(task_type, rng, fname=""):
    """随机选取一条精简回答后缀。"""
    # Object_History_Memory 本质是排序题，沿用 single choice 后缀
    if "Object_History_Memory" in fname:
        pool = SINGLE_CHOICE_SUFFIXES
    elif task_type == "Multiple Choice":
        pool = MULTI_CHOICE_SUFFIXES
    else:
        pool = SINGLE_CHOICE_SUFFIXES
    return " " + rng.choice(pool)


def rename_to_short(filename):
    """Change_Speed_Substantial_train.json --> Change_Speed_Substantial_Train_Short.json"""
    return filename.replace("_train.json", "_Train_Short.json")


def is_bi_temporal_single(fname):
    """判断是否为 Bi_Temporal_Single 文件。"""
    return "Bi_Temporal_Class_Level_Change_Perception_Single" in fname


# ── 主流程 ────────────────────────────────────────────────────────────────

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    rng = random.Random(42)

    source_files = sorted(SUMMARY_DIR.glob("*_train.json"))
    if not source_files:
        print("ERROR: No *_train.json files found in", SUMMARY_DIR)
        sys.exit(1)

    print(f"Found {len(source_files)} source files")
    print(f"Output directory: {OUTPUT_DIR}")
    print()

    total_entries = 0
    total_files = 0
    total_skipped = 0
    total_cleaned = 0

    for src_path in source_files:
        fname = src_path.name
        bi_single = is_bi_temporal_single(fname)

        with open(src_path, "r", encoding="utf-8") as f:
            original = json.load(f)

        merged = []
        skipped = 0
        cleaned = 0

        for item in original:
            short_answer = extract_short_answer(item, rng, fname)
            if short_answer is None:
                skipped += 1
                continue

            new_item = dict(item)
            new_item["short_answer"] = short_answer

            prompt_key = "prompts" if "prompts" in new_item else "prompt"
            original_prompt = new_item[prompt_key]

            if bi_single:
                # 保留原 prompt，不 clean，直接追加后缀
                prompt = original_prompt
            else:
                prompt = clean_prompt(original_prompt)
                if prompt != original_prompt:
                    cleaned += 1

            new_item[prompt_key] = prompt + get_suffix(item.get("task_type", "Single Choice"), rng, fname)
            merged.append(new_item)

        # 写入输出
        out_name = rename_to_short(fname)
        out_path = OUTPUT_DIR / out_name
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(merged, f, ensure_ascii=False, indent=2)

        skip_info = f", {skipped} skipped" if skipped else ""
        clean_info = f", {cleaned} prompts cleaned" if cleaned else ""
        print(f"  {fname} -> {out_name}  ({len(merged)} entries{skip_info}{clean_info})")
        total_entries += len(merged)
        total_files += 1
        total_skipped += skipped
        total_cleaned += cleaned

    print()
    print(f"Done: {total_files} files, {total_entries} entries total, "
          f"{total_skipped} skipped, {total_cleaned} prompts cleaned")
    print(f"Output: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
