#!/usr/bin/env python3
"""
Check that the lmms-eval scorer reproduces the reference harness exactly.

The lmms-eval task pack carries its own copy of the answer parser so that it
stays self-contained upstream. That copy is only trustworthy if it scores real
model output identically to `test/metrics.py`, so this replays recorded
`predictions.json` files through both implementations and requires the
aggregated counters to be equal -- integer counts, not a tolerance.

Usage:
    export CHRONOBENCH_RESULTS_DIR=/path/to/eval/results   # dirs with predictions.json
    python lmms_eval_tasks/tests/test_parity.py

Result directories are not part of this repository; point the variable at your
own evaluation output.
"""

import json
import os
import sys
from collections import defaultdict

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_REPO, "test"))
sys.path.insert(0, os.path.join(_REPO, "lmms_eval_tasks", "chronobench"))

from config import ORDERED_SEQUENCE_TASKS, TASK_CATEGORIES  # noqa: E402  reference harness
from metrics import MetricsCalculator  # noqa: E402  reference harness

import utils as ce  # noqa: E402  the lmms-eval port under test


def score_with_port(records):
    """Aggregate the way lmms-eval would: per-task means of process_results output."""
    per_task = defaultdict(lambda: defaultdict(list))

    for rec in records:
        task = rec["task_name"]
        # This routing is what each task YAML encodes by naming one of the three
        # process_results functions.
        if task in ORDERED_SEQUENCE_TASKS:
            fn = ce.process_results_ordered_sequence
        elif rec["task_type"] == "Multiple Choice":
            fn = ce.process_results_multiple_choice
        else:
            fn = ce.process_results_single_choice

        doc = {"ground_truth_option": rec["ground_truth"]}
        for metric, value in fn(doc, [rec["prediction"]]).items():
            per_task[task][metric].append(value)

    return per_task


def compare_run(run_dir):
    with open(os.path.join(run_dir, "predictions.json"), encoding="utf-8") as f:
        records = json.load(f)

    reference = MetricsCalculator()
    for rec in records:
        reference.update(
            task_name=rec["task_name"],
            prediction=rec["prediction"],
            ground_truth=rec["ground_truth"],
            task_type=rec["task_type"],
            sample_id=rec.get("sample_id", 0),
        )

    port = score_with_port(records)
    failures = []

    for task, ref in reference.get_all_metrics().items():
        got = port[task]

        # Sample count
        if len(got["chronobench_acc"]) != ref.total:
            failures.append("%s: n %d != %d" % (task, len(got["chronobench_acc"]), ref.total))
            continue

        # Accuracy, compared as an integer count of correct answers
        port_correct = sum(got["chronobench_acc"])
        if port_correct != ref.correct:
            failures.append("%s: correct %g != %g" % (task, port_correct, ref.correct))

        is_multi = ref.multiple_choice.total > 0
        if is_multi != ("chronobench_hit_rate" in got):
            failures.append("%s: multi-choice metric emitted=%s expected=%s"
                            % (task, "chronobench_hit_rate" in got, is_multi))
        elif is_multi:
            if sum(got["chronobench_hit_rate"]) != ref.multiple_choice.hit:
                failures.append("%s: hit %g != %g"
                                % (task, sum(got["chronobench_hit_rate"]), ref.multiple_choice.hit))
            ref_prec = ref.multiple_choice.precision_sum
            port_prec = sum(got["chronobench_concentration"])
            if abs(port_prec - ref_prec) > 1e-9:
                failures.append("%s: precision_sum %.12f != %.12f" % (task, port_prec, ref_prec))

    # Overall, micro-averaged over every sample
    ref_overall = reference.get_overall_metrics()
    port_total = sum(len(m["chronobench_acc"]) for m in port.values())
    port_correct = sum(sum(m["chronobench_acc"]) for m in port.values())
    if port_total != ref_overall["total_samples"]:
        failures.append("overall: n %d != %d" % (port_total, ref_overall["total_samples"]))
    if port_correct != ref_overall["total_correct"]:
        failures.append("overall: correct %g != %g" % (port_correct, ref_overall["total_correct"]))

    return len(records), ref_overall["overall_accuracy"], failures


def main():
    root = os.environ.get("CHRONOBENCH_RESULTS_DIR")
    if not root:
        sys.exit("set CHRONOBENCH_RESULTS_DIR to a directory of evaluation runs")

    runs = sorted(
        d for d in (os.path.join(root, x) for x in os.listdir(root))
        if os.path.exists(os.path.join(d, "predictions.json"))
    )
    if not runs:
        sys.exit("no predictions.json found under %s" % root)

    total_samples = 0
    bad_runs = 0
    print("%-46s %8s %8s  %s" % ("run", "n", "acc", "parity"))
    for run in runs:
        n, acc, failures = compare_run(run)
        total_samples += n
        status = "OK" if not failures else "FAIL"
        if failures:
            bad_runs += 1
        print("%-46s %8d %8.4f  %s" % (os.path.basename(run)[:46], n, acc, status))
        for f in failures[:10]:
            print("      %s" % f)

    print("\n%d runs, %d samples replayed, %d mismatching" % (len(runs), total_samples, bad_runs))
    return 1 if bad_runs else 0


if __name__ == "__main__":
    sys.exit(main())
