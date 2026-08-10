#!/usr/bin/env python3
"""
Check that the lmms-eval prompt matches the reference harness token for token.

Scoring parity is not enough: if the prompt differs, the model sees a different
question and the numbers diverge for reasons no metric test can catch. This
rebuilds every benchmark record both ways -- through `test/models/qwen3vl.py`
and through the task pack's `doc_to_messages` -- and requires the text segments
and the image order to be identical.

Image loading is stubbed out, so this needs neither a GPU nor the imagery.

Usage:
    export CHRONOBENCH_JSON_DIR=/path/to/ChronoBench   # the 19 task JSON files
    python lmms_eval_tasks/tests/test_prompt_parity.py
"""

import os
import sys
import tempfile

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_REPO, "test"))
sys.path.insert(0, os.path.join(_REPO, "lmms_eval_tasks", "chronobench"))

# Both sides must resolve image paths against the same root for the comparison
# to be meaningful; nothing is actually read from it.
os.environ.setdefault("CHRONOBENCH_DATA_ROOT", tempfile.mkdtemp(prefix="chronobench-stub-"))
os.environ["CHRONOBENCH_IMAGE_ROOT"] = os.environ["CHRONOBENCH_DATA_ROOT"]

import config  # noqa: E402  reference harness
import data_loader  # noqa: E402  reference harness
from models.qwen3vl import Qwen3VLModel  # noqa: E402  reference harness

import utils as ce  # noqa: E402  the lmms-eval port under test

# Return the path instead of a decoded image, on both sides.
Qwen3VLModel._load_and_resize_image = lambda self, path: path
ce._load_image = lambda rel: os.path.join(os.environ["CHRONOBENCH_IMAGE_ROOT"], rel)


def flatten_reference(content, system_prompt, system_turn):
    """
    Reference messages -> the stream of text and images the model ends up seeing.

    In system-turn mode the packaging matches the reference exactly. By default
    the pack moves the instructions to the head of the user turn, so the system
    text is normalised into the stream: what must match is then the content and
    its order -- same instructions, year labels, frames and trailing question.
    """
    out = [("system", system_prompt)] if system_turn else [("text", system_prompt + "\n\n")]
    for part in content:
        if part["type"] == "text":
            out.append(("text", part["text"]))
        else:
            out.append(("image", part["image"]))
    return out


def flatten_port(messages):
    out = []
    for message in messages:
        if message["role"] == "system":
            out.append(("system", message["content"][0]["text"]))
            continue
        for part in message["content"]:
            if part["type"] == "text":
                out.append(("text", part["text"]))
            else:
                out.append(("image", part["url"]))
    return out


def merge_text(stream):
    """Collapse adjacent text segments so only content and image order matter."""
    merged = []
    for kind, value in stream:
        if kind == "text" and merged and merged[-1][0] == "text":
            merged[-1] = ("text", merged[-1][1] + value)
        else:
            merged.append((kind, value))
    return merged


def check_mode(system_turn):
    """Compare every record in one of the two instruction placements."""
    os.environ[ce.SYSTEM_TURN_ENV] = "1" if system_turn else "0"
    model = Qwen3VLModel("stub", {"model_path": "stub"})
    total = 0
    mismatches = 0

    label = "system turn" if system_turn else "user turn (default)"
    print("\n=== instructions in the %s ===" % label)
    print("%-56s %7s  %s" % ("task file", "n", "prompt parity"))

    for task_file in config.BENCHMARK_FILES:
        samples = data_loader.load_task_samples(task_file)
        raw = data_loader.load_benchmark_file(task_file)
        bad = 0

        for sample, doc in zip(samples, raw):
            if sample.is_cross_region:
                content = model._build_interleaved_content_cross_region(sample)
            else:
                content = model._build_interleaved_content_single_region(sample)

            expected = merge_text(flatten_reference(content, sample.system_prompt, system_turn))
            actual = merge_text(flatten_port(ce.doc_to_messages(doc)))

            total += 1
            if expected != actual:
                bad += 1
                if bad == 1:
                    print("\n  MISMATCH in %s" % task_file)
                    for i, (e, a) in enumerate(zip(expected, actual)):
                        if e != a:
                            print("    segment %d\n      reference: %r\n      port:      %r" % (i, e, a))
                            break
                    if len(expected) != len(actual):
                        print("    length %d != %d" % (len(expected), len(actual)))

        mismatches += bad
        print("%-56s %7d  %s" % (task_file[:56], len(samples), "OK" if not bad else "FAIL (%d)" % bad))

    print("%d records compared, %d mismatching" % (total, mismatches))
    return mismatches


def main():
    failures = check_mode(False) + check_mode(True)
    print("\n%s" % ("all modes match" if not failures else "%d mismatching" % failures))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
