#!/usr/bin/env python3
"""
Evaluation entry point for OTTC-augmented Qwen3VL on DynamicVL Benchmark.

Reuses the OTTC model (model_ottc.py) but switches to DynamicVL config/data_loader
for per-sample prompt selection.
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime
from typing import List, Optional, Dict
from tqdm import tqdm

# Add test/ directory to path
test_dir = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "test",
)
sys.path.insert(0, test_dir)

# Add coarse-to-fine root
ottc_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ottc_root)

from config_dynamicvl import (
    MODEL_CONFIGS,
    BENCHMARK_FILES,
    TASK_CATEGORIES,
    OUTPUT_DIR,
)
from data_loader_dynamicvl import load_task_samples, Sample
from metrics import MetricsCalculator
from test.model_ottc import OTTCQwen3VLModel


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate OTTC-augmented Qwen3VL on DynamicVL Benchmark"
    )

    parser.add_argument(
        "--model", "-m",
        type=str,
        default="qwen3vl-4b",
        help="Base model config name from MODEL_CONFIGS",
    )
    parser.add_argument(
        "--ottc_weights",
        type=str,
        required=True,
        help="Path to trained ottc_weights.pt",
    )
    parser.add_argument(
        "--ottc_config",
        type=str,
        default=None,
        help="Path to ottc_config.json (optional, inferred from model if absent)",
    )
    parser.add_argument(
        "--lora_adapter",
        type=str,
        default=None,
        help="Path to LoRA adapter directory (optional)",
    )
    parser.add_argument(
        "--c2f_weights",
        type=str,
        default=None,
        help="Path to trained c2f_weights.pt (optional, enables C2F)",
    )
    parser.add_argument(
        "--c2f_config",
        type=str,
        default=None,
        help="Path to c2f_config.json (optional, inferred from model if absent)",
    )
    parser.add_argument(
        "--tasks", "-t",
        type=str,
        nargs="+",
        default=None,
        help="Specific task files to evaluate (default: all)",
    )
    parser.add_argument(
        "--output-dir", "-o",
        type=str,
        default=OUTPUT_DIR,
        help="Output directory for results",
    )
    parser.add_argument(
        "--max-samples", "-n",
        type=int,
        default=None,
        help="Max samples per task (for quick testing)",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Resume from previous predictions JSON",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Do not save predictions",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Verbose output",
    )

    return parser.parse_args()


def create_output_dir(output_dir: str, model_name: str) -> str:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(output_dir, f"ottc-{model_name}_{timestamp}")
    os.makedirs(run_dir, exist_ok=True)
    return run_dir


def save_results(output_dir, predictions, metrics_calculator, model_name, args):
    predictions_path = os.path.join(output_dir, "predictions.json")
    with open(predictions_path, "w", encoding="utf-8") as f:
        json.dump(predictions, f, ensure_ascii=False, indent=2)
    print(f"\nPredictions saved to: {predictions_path}")

    metrics_data = {
        "model": f"ottc-{model_name}",
        "timestamp": datetime.now().isoformat(),
        "args": {k: str(v) for k, v in vars(args).items()},
        "overall": metrics_calculator.get_overall_metrics(),
        "by_category": metrics_calculator.get_category_metrics(TASK_CATEGORIES),
        "by_task": {
            task_name: {
                "total": m.total,
                "correct": m.correct,
                "accuracy": m.accuracy,
                "single_choice": {
                    "total": m.single_choice.total,
                    "correct": m.single_choice.correct,
                    "accuracy": m.single_choice.accuracy,
                },
                "multiple_choice": {
                    "total": m.multiple_choice.total,
                    "exact_match": m.multiple_choice.exact_match,
                    "accuracy": m.multiple_choice.accuracy,
                    "hit": m.multiple_choice.hit,
                    "hit_rate": m.multiple_choice.hit_rate,
                    "concentration_rate": m.multiple_choice.concentration_rate,
                },
            }
            for task_name, m in metrics_calculator.get_all_metrics().items()
        },
    }

    metrics_path = os.path.join(output_dir, "metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_data, f, ensure_ascii=False, indent=2)
    print(f"Metrics saved to: {metrics_path}")


def load_resume_data(resume_path: str) -> Dict[str, Dict[int, str]]:
    with open(resume_path, "r", encoding="utf-8") as f:
        predictions = json.load(f)

    resume_data = {}
    for pred in predictions:
        task_name = pred["task_name"]
        sample_id = pred["sample_id"]
        prediction = pred["prediction"]
        if task_name not in resume_data:
            resume_data[task_name] = {}
        resume_data[task_name][sample_id] = prediction
    return resume_data


def evaluate_task(model, task_file, metrics_calculator, max_samples=None,
                  verbose=False, resume_data=None):
    samples = load_task_samples(task_file)
    if max_samples is not None:
        samples = samples[:max_samples]

    total_samples = len(samples)
    predictions = []

    print(f"\n{'='*60}")
    print(f"Evaluating: {task_file} ({total_samples} samples)")
    print(f"{'='*60}")

    pbar = tqdm(samples, desc=task_file, unit="sample")

    for sample in pbar:
        if resume_data and sample.sample_id in resume_data:
            prediction = resume_data[sample.sample_id]
        else:
            try:
                prediction = model.generate(sample)
            except Exception as e:
                print(f"\nError for sample {sample.sample_id}: {e}")
                prediction = ""

        result = metrics_calculator.update(
            task_name=task_file,
            prediction=prediction,
            ground_truth=sample.ground_truth,
            task_type=sample.task_type,
            sample_id=sample.sample_id,
        )
        predictions.append(result)

        task_metrics = metrics_calculator.get_task_metrics(task_file)
        if task_metrics:
            pbar.set_postfix({
                "Acc": f"{task_metrics.accuracy:.4f}",
                "Correct": f"{task_metrics.correct}/{task_metrics.total}",
            })

        if verbose:
            print(f"\n  Sample {sample.sample_id}:")
            print(f"    Prediction: {prediction[:100]}...")
            print(f"    Ground Truth: {sample.ground_truth}")
            print(f"    Correct: {result['correct']}")

    task_metrics = metrics_calculator.get_task_metrics(task_file)
    if task_metrics:
        print(f"\n  Task Summary: {task_metrics.correct}/{task_metrics.total} "
              f"= {task_metrics.accuracy:.4f}")
        if task_metrics.is_multiple_choice_task():
            mc = task_metrics.multiple_choice
            print(f"  (Hit Rate: {mc.hit_rate:.4f}, "
                  f"Concentration: {mc.concentration_rate:.4f})")

    return predictions


def main():
    args = parse_args()

    print("=" * 80)
    print("OTTC DynamicVL Benchmark Evaluation")
    print("=" * 80)

    task_files = args.tasks if args.tasks else BENCHMARK_FILES
    print(f"\nTasks to evaluate: {len(task_files)}")
    for tf in task_files:
        print(f"  - {tf}")

    # Build model config by extending base config
    if args.model not in MODEL_CONFIGS:
        print(f"Warning: {args.model} not in MODEL_CONFIGS, using qwen3vl-4b defaults")
        base_config = MODEL_CONFIGS["qwen3vl-4b"].copy()
    else:
        base_config = MODEL_CONFIGS[args.model].copy()

    # Add OTTC-specific config
    base_config["ottc_weights_path"] = args.ottc_weights
    if args.ottc_config:
        base_config["ottc_config_path"] = args.ottc_config
    if args.lora_adapter:
        base_config["lora_adapter_path"] = args.lora_adapter
    # Add C2F-specific config
    if args.c2f_weights:
        base_config["c2f_weights_path"] = args.c2f_weights
    if args.c2f_config:
        base_config["c2f_config_path"] = args.c2f_config

    print(f"\nModel: ottc-{args.model}")
    print(f"Base model path: {base_config['model_path']}")
    print(f"OTTC weights: {args.ottc_weights}")

    if not args.no_save:
        output_dir = create_output_dir(args.output_dir, args.model)
        print(f"Output directory: {output_dir}")
    else:
        output_dir = None

    resume_data = {}
    if args.resume:
        print(f"\nResuming from: {args.resume}")
        resume_data = load_resume_data(args.resume)
        print(f"Loaded {sum(len(v) for v in resume_data.values())} previous predictions")

    metrics_calculator = MetricsCalculator()

    print("\nLoading OTTC model...")
    model = OTTCQwen3VLModel(f"ottc-{args.model}", base_config)
    model.load()

    all_predictions = []
    start_time = time.time()

    try:
        for task_file in task_files:
            task_resume_data = resume_data.get(task_file, None)
            task_predictions = evaluate_task(
                model=model,
                task_file=task_file,
                metrics_calculator=metrics_calculator,
                max_samples=args.max_samples,
                verbose=args.verbose,
                resume_data=task_resume_data,
            )
            all_predictions.extend(task_predictions)

            if output_dir and not args.no_save:
                save_results(output_dir, all_predictions, metrics_calculator,
                             args.model, args)

    except KeyboardInterrupt:
        print("\n\nEvaluation interrupted by user.")

    finally:
        print("\nUnloading model...")
        model.unload()

    total_time = time.time() - start_time
    print(f"\nTotal evaluation time: {total_time:.2f} seconds")

    metrics_calculator.print_summary(TASK_CATEGORIES)

    if output_dir and not args.no_save:
        save_results(output_dir, all_predictions, metrics_calculator, args.model, args)


if __name__ == "__main__":
    main()
