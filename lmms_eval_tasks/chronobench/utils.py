# ChronoBench task utilities for lmms-eval.
#
# ChronoBench evaluates long-term temporal understanding in remote sensing over
# sequences of 4-19 NAIP images spanning ~20 years. See the task README for the
# imagery setup, which is a prerequisite: the images are not redistributed with
# the annotations.
#
# The answer parsing and scoring below are a verbatim port of the reference
# implementation shipped with the benchmark (`test/metrics.py` of
# github.com/IntelliSensing/GeoChrono). It is deliberately kept bug-compatible
# so that numbers produced here match the published results table; a parity test
# replays recorded model outputs through both implementations and requires the
# aggregated counters to be equal. Do not "fix" the parser here.

import json
import os
import re
from functools import lru_cache
from typing import Any, Dict, List, Set, Tuple

from PIL import Image

# ============================================================================
# Imagery
# ============================================================================

# ChronoBench annotations reference DVL-Suite imagery, which belongs to
# https://github.com/weihao1115/dynamicvl and is not redistributed with this
# benchmark. Point this at the directory holding the test-split `images/` tree.
IMAGE_ROOT_ENV = "CHRONOBENCH_IMAGE_ROOT"

_IMAGE_SETUP_HELP = (
    "ChronoBench needs the DVL-Suite test-split imagery, which is not bundled with "
    "the annotations because the images belong to DVL-Suite.\n"
    "  1. Download DVL-Suite:  https://github.com/weihao1115/dynamicvl\n"
    "  2. Unpack the *test* split so that paths resolve as\n"
    "       $%s/images/<city>/<tile_id>/<name>.tif\n"
    "  3. export %s=/path/to/ChronoBench" % (IMAGE_ROOT_ENV, IMAGE_ROOT_ENV)
)

# The reference harness feeds every image at a fixed 1024x1024. Keeping this
# explicit here matters: leaving the resize to a model backend's own
# preprocessing changes the reported numbers.
IMAGE_SIZE = 1024


def _image_root() -> str:
    root = os.environ.get(IMAGE_ROOT_ENV)
    if not root:
        raise RuntimeError("%s is not set.\n\n%s" % (IMAGE_ROOT_ENV, _IMAGE_SETUP_HELP))
    if not os.path.isdir(root):
        raise RuntimeError("%s points at %r, which is not a directory.\n\n%s" % (IMAGE_ROOT_ENV, root, _IMAGE_SETUP_HELP))
    return root


def _load_image(rel_path: str) -> Image.Image:
    """Load one GeoTIFF frame the way the reference harness does."""
    path = os.path.join(_image_root(), rel_path)
    if not os.path.exists(path):
        raise FileNotFoundError("ChronoBench image not found: %s\n\n%s" % (path, _IMAGE_SETUP_HELP))
    img = Image.open(path)
    # Source frames are 4-band (RGB + near-infrared stored as alpha) GeoTIFFs.
    if img.mode != "RGB":
        img = img.convert("RGB")
    if img.size != (IMAGE_SIZE, IMAGE_SIZE):
        img = img.resize((IMAGE_SIZE, IMAGE_SIZE), Image.LANCZOS)
    return img


# ============================================================================
# Task identity
# ============================================================================

_HERE = os.path.dirname(os.path.abspath(__file__))

# Each record carries the working name of the task it came from, but only as a
# (category, description, answer format) triple. That triple is unique across
# the 19 task files -- `cls_description` alone is not, because the two
# bi-temporal class-level tasks share one description and differ only in format.
_TRIPLE_TO_TASK_FILE = {
    ("Perception", "Object-level Land Cover Classification with Geo Coordinate", "Single Choice"): "Object_Classification_Coordinate.json",
    ("Perception", "Object-level Land Cover Classification with HBB Box", "Single Choice"): "Object_Classification_HBB_Box.json",
    ("Relation_Assessment", "Bi-Temporal Class-level Change Analysis", "Multiple Choice"): "Bi_Temporal_Class_Level_Change_Perception.json",
    ("Relation_Assessment", "Bi-Temporal Class-level Change Analysis", "Single Choice"): "Bi_Temporal_Class_Level_Change_Perception_Single.json",
    ("Relation_Assessment", "Long-Temporal Class-level Change Analysis", "Multiple Choice"): "Long_Temporal_Class_Level_Change_Perception.json",
    ("Relation_Assessment", "Object-level Change Analysis with Geo Coordinate", "Multiple Choice"): "Temporal_Object_Level_Change_Perception_Geo_Coordinate.json",
    ("Relation_Assessment", "Object-level Change Analysis with HBB Box", "Multiple Choice"): "Temporal_Object_Level_Change_Perception_HBB_Box.json",
    ("Memory", "Object-level Appear Memory with Geo Coordinates", "Single Choice"): "Object_Appear_Memory_Coordinate.json",
    ("Memory", "Object-level Appear Memory with HBB Box", "Single Choice"): "Object_Appear_Memory_HBB_Box.json",
    ("Memory", "Object-level Change Memory with Coordinate", "Single Choice"): "Object_Change_Memory_Coordinate.json",
    ("Memory", "Object-level Change Memory with HBB Box", "Single Choice"): "Object_Change_Memory_HBB_Box.json",
    ("Memory", "Object-level History Memory with Coordinate", "Multiple Choice"): "Object_History_Memory_Coordinate.json",
    ("Memory", "Object-level History Memory with HBB Box", "Multiple Choice"): "Object_History_Memory_HBB_Box.json",
    ("Spatio-Temporal Reasoning", "Object-level Development Comparison with Geo-Coordinate", "Single Choice"): "Object_Development_Comparison_Coordinate.json",
    ("Spatio-Temporal Reasoning", "Object-level Development Comparison with HBB-Box", "Single Choice"): "Object_Development_Comparison_HBB_Box.json",
    ("Spatio-Temporal Reasoning", "Cross-View Object-level Development Comparison with Geo-Coordinate", "Single Choice"): "Cross_View_Object_Development_Comparison_Coordinate.json",
    ("Spatio-Temporal Reasoning", "Cross-View Object-level Development Comparison with HBB-Box", "Single Choice"): "Cross_View_Object_Development_Comparison_HBB_Box.json",
    ("Spatio-Temporal Reasoning", "Change Region Comparison", "Single Choice"): "Region_Comparison_HBB_Box.json",
    ("Spatio-Temporal Reasoning", "Change Speed Substantial Reasoning", "Single Choice"): "Change_Speed_Substantial.json",
}

# Order matters and repeats are meaningful for these two, so they are scored as
# sequences even though their records are labelled "Multiple Choice".
ORDERED_SEQUENCE_TASKS = (
    "Object_History_Memory_Coordinate.json",
    "Object_History_Memory_HBB_Box.json",
)


def task_file_of(doc: Dict[str, Any]) -> str:
    key = (doc.get("task", ""), doc.get("cls_description", ""), doc.get("task_type", ""))
    try:
        return _TRIPLE_TO_TASK_FILE[key]
    except KeyError:
        raise KeyError("Unrecognised ChronoBench record %r -- cannot select a system prompt." % (key,))


@lru_cache(maxsize=1)
def _system_prompts() -> Dict[str, str]:
    with open(os.path.join(_HERE, "chronobench_system_prompts.json"), encoding="utf-8") as f:
        return json.load(f)


def system_prompt_of(doc: Dict[str, Any]) -> str:
    return _system_prompts()[task_file_of(doc)]


# ============================================================================
# Prompt construction
# ============================================================================

# Where the task instructions go. The default keeps them at the head of the user
# turn, which every backend delivers intact. Backends that pass a task's messages
# through untouched -- qwen2_5_vl and internvl_hf among them -- can instead carry
# them in a real system turn, which reproduces the reference harness prompt
# exactly; opt in with CHRONOBENCH_SYSTEM_TURN=1.
#
# Do not make this the default. A backend that prepends its own system message
# pushes ours into second place, and chat templates that render only the first
# system message (Qwen's among them) then drop it silently, answer-format
# instruction included, with no error and a large drop in score.
SYSTEM_TURN_ENV = "CHRONOBENCH_SYSTEM_TURN"


def _use_system_turn() -> bool:
    return os.environ.get(SYSTEM_TURN_ENV, "").strip().lower() in {"1", "true", "yes", "on"}


def _question_of(doc: Dict[str, Any]) -> str:
    # Four of the task files spell this key `prompt` rather than `prompts`.
    return doc.get("prompts") or doc.get("prompt", "")


def _is_cross_region(doc: Dict[str, Any]) -> bool:
    return bool(doc.get("image_list_1")) and bool(doc.get("image_list_2"))


def _frames(doc: Dict[str, Any]) -> List[Tuple[str, str]]:
    """(relative image path, year) in presentation order."""
    if _is_cross_region(doc):
        pairs = list(zip(doc["image_list_1"], doc["time_stamps_1"]))
        pairs += list(zip(doc["image_list_2"], doc["time_stamps_2"]))
    else:
        pairs = list(zip(doc["image_list"], doc["time_stamps"]))
    return [(p, str(ts)[:4]) for p, ts in pairs]


def _trailer(doc: Dict[str, Any]) -> str:
    return "\n\n%s\nChoose from: %s" % (_question_of(doc), doc.get("options_str", ""))


def doc_to_visual(doc: Dict[str, Any]) -> List[Image.Image]:
    return [_load_image(rel) for rel, _ in _frames(doc)]


def doc_to_target(doc: Dict[str, Any]) -> str:
    return doc.get("ground_truth_option", "")


def doc_to_messages(doc: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Build the chat messages that reproduce the reference harness.

    Each frame is announced by its year and immediately followed by the image,
    so the model sees a genuinely interleaved chronology rather than a block of
    images with a caption. Cross-region tasks present two labelled sequences.

    Two details here are defensive, and both were found by comparing real runs
    against the reference harness rather than by reading code:

    - Frames are attached as decoded images, never as file paths. Handed a path,
      a backend loads the file itself, and the 4-band NAIP GeoTIFFs get their
      near-infrared band treated as an alpha channel and composited away -- the
      picture the model sees then differs from the intended one over most of its
      area, with no error anywhere.
    - The task instructions go at the head of the user turn instead of into a
      system turn. Some backends prepend a system message of their own, and a
      chat template that keeps only the first system message would silently drop
      ours, taking the answer-format instruction with it. Set
      CHRONOBENCH_SYSTEM_TURN=1 to use a real system turn instead; see
      `_use_system_turn`.
    """
    content: List[Dict[str, Any]] = []

    if _is_cross_region(doc):
        n1 = len(doc["image_list_1"])
        frames = _frames(doc)
        content.append({"type": "text", "text": "Region#1:"})
        for idx, (rel, year) in enumerate(frames):
            if idx == n1:
                content.append({"type": "text", "text": "\n\nRegion#2:"})
            content.append({"type": "text", "text": "\n%s:" % year})
            content.append({"type": "image", "url": _load_image(rel)})
    else:
        for idx, (rel, year) in enumerate(_frames(doc)):
            content.append({"type": "text", "text": ("%s:" if idx == 0 else "\n%s:") % year})
            content.append({"type": "image", "url": _load_image(rel)})

    content.append({"type": "text", "text": _trailer(doc)})

    if _use_system_turn():
        return [
            {"role": "system", "content": [{"type": "text", "text": system_prompt_of(doc)}]},
            {"role": "user", "content": content},
        ]

    preamble = [{"type": "text", "text": system_prompt_of(doc) + "\n\n"}]
    return [{"role": "user", "content": preamble + content}]


def doc_to_text(doc: Dict[str, Any]) -> str:
    """
    Flat-text fallback for backends that cannot consume interleaved messages.

    The year labels are kept inline so the chronology survives, but the system
    prompt has to be folded into the user turn and image placement is left to
    the backend. Results from this path are not guaranteed to match the paper --
    prefer `doc_to_messages`.
    """
    parts = [system_prompt_of(doc), ""]
    if _is_cross_region(doc):
        n1 = len(doc["image_list_1"])
        for idx, (_, year) in enumerate(_frames(doc)):
            if idx == 0:
                parts.append("Region#1:")
            elif idx == n1:
                parts.append("\nRegion#2:")
            parts.append("%s:<image>" % year)
    else:
        for _, year in _frames(doc):
            parts.append("%s:<image>" % year)
    parts.append(_trailer(doc).lstrip("\n"))
    return "\n".join(parts)


# ============================================================================
# Answer parsing -- verbatim port, bug-compatible on purpose
# ============================================================================

def parse_answer(answer_str: str) -> Set[str]:
    """Parse an answer string into an unordered set of option letters."""
    if not answer_str:
        return set()

    answer_upper = answer_str.upper()

    pattern_standard = r'(?:^|[\s,])([A-Z])(?:[.,]|$|\s(?=[A-Z](?:[.,\s]|$))|\s*$)'
    matches_standard = re.findall(pattern_standard, answer_upper)

    pattern_answer = r'(?:ANSWER|OPTION|CHOICE|SELECT|IS)\s*(?:IS\s*)?[:.]?\s*([A-Z])'
    matches_answer = re.findall(pattern_answer, answer_upper)

    pattern_and_or = r'\b([A-Z])\s+(?:AND|OR)\s+([A-Z])\b'
    matches_and_or = re.findall(pattern_and_or, answer_upper)
    matches_and_or = [m for tup in matches_and_or for m in tup]

    pattern_boundary = r'^([A-Z])(?:[.,\s]|$)|(?:^|[.,\s])([A-Z])$'
    matches_boundary = re.findall(pattern_boundary, answer_upper)
    matches_boundary = [m for tup in matches_boundary for m in tup if m]

    all_matches = set(matches_standard) | set(matches_answer) | set(matches_and_or) | set(matches_boundary)

    if all_matches:
        return all_matches

    stripped = answer_str.strip()
    has_words = bool(re.search(r'[A-Za-z]{3,}', stripped))

    if len(stripped) <= 10 and not has_words:
        clean = re.sub(r'[^A-Za-z]', '', stripped)
        if clean and len(clean) <= 6:
            return set(clean.upper())

    if len(stripped) <= 30 and not has_words:
        pattern_standalone = r'(?<![A-Za-z])([A-Za-z])(?![A-Za-z])'
        matches = re.findall(pattern_standalone, answer_str)
        if matches:
            return set(m.upper() for m in matches)

    return set()


def parse_answer_ordered(answer_str: str) -> List[str]:
    """Parse an answer string into an ordered list of option letters, keeping repeats."""
    if not answer_str:
        return []

    answer_upper = answer_str.upper()

    pattern_list = r'([A-Z])(?:\s*,\s*|\s*\.\s*$|\s*$)'
    matches = re.findall(pattern_list, answer_upper)
    if matches:
        return matches

    pattern_standalone = r'(?<![A-Za-z])([A-Za-z])(?![A-Za-z])'
    matches = re.findall(pattern_standalone, answer_str)
    if matches:
        return [m.upper() for m in matches]

    return []


# The gold string goes through the same parser as the prediction.
normalize_ground_truth = parse_answer
normalize_ground_truth_ordered = parse_answer_ordered


def evaluate_single_choice(prediction: str, ground_truth: str) -> bool:
    pred_set = parse_answer(prediction)
    gt_set = normalize_ground_truth(ground_truth)

    # Lenient: a single gold letter counts as correct if it appears at all.
    if len(gt_set) == 1 and len(pred_set) >= 1:
        gt_letter = list(gt_set)[0]
        return gt_letter in pred_set

    return pred_set == gt_set


def evaluate_multiple_choice(prediction: str, ground_truth: str) -> Tuple[bool, bool, float]:
    pred_set = parse_answer(prediction)
    gt_set = normalize_ground_truth(ground_truth)

    exact_match = pred_set == gt_set
    hit = len(pred_set & gt_set) > 0 if pred_set else False

    if len(pred_set) > 0:
        precision = len(pred_set & gt_set) / len(pred_set)
    else:
        precision = 0.0

    return exact_match, hit, precision


def evaluate_ordered_sequence(prediction: str, ground_truth: str) -> Tuple[bool, bool, float]:
    pred_list = parse_answer_ordered(prediction)
    gt_list = normalize_ground_truth_ordered(ground_truth)

    exact_match = pred_list == gt_list

    hit = False
    correct_positions = 0
    for p, g in zip(pred_list, gt_list):
        if p == g:
            hit = True
            correct_positions += 1

    if len(pred_list) > 0 or len(gt_list) > 0:
        precision = correct_positions / max(len(pred_list), len(gt_list))
    else:
        precision = 0.0

    return exact_match, hit, precision


# ============================================================================
# Scoring
# ============================================================================

def _prediction_of(results: List[Any]) -> str:
    """Take the model's text and drop any reasoning block, as the harness does."""
    text = results[0] if results else ""
    if not isinstance(text, str):
        text = str(text)
    if "</think>" in text:
        text = text.split("</think>")[-1].strip()
    elif "<think>" in text:
        # Reasoning that never closed: the harness scores this as no answer.
        text = ""
    return text


def process_results_single_choice(doc: Dict[str, Any], results: List[Any]) -> Dict[str, float]:
    correct = evaluate_single_choice(_prediction_of(results), doc_to_target(doc))
    return {"chronobench_acc": float(correct)}


def process_results_multiple_choice(doc: Dict[str, Any], results: List[Any]) -> Dict[str, float]:
    exact_match, hit, precision = evaluate_multiple_choice(_prediction_of(results), doc_to_target(doc))
    return {
        "chronobench_acc": float(exact_match),
        "chronobench_hit_rate": float(hit),
        "chronobench_concentration": precision,
    }


def process_results_ordered_sequence(doc: Dict[str, Any], results: List[Any]) -> Dict[str, float]:
    exact_match, hit, precision = evaluate_ordered_sequence(_prediction_of(results), doc_to_target(doc))
    return {
        "chronobench_acc": float(exact_match),
        "chronobench_hit_rate": float(hit),
        "chronobench_concentration": precision,
    }
