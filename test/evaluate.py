#!/usr/bin/env python3
# Main evaluation script for Remote Sensing Temporal Analysis Benchmark

import argparse
import json
import os
import sys
import time
from datetime import datetime
from typing import List, Optional, Dict
from tqdm import tqdm

from config import (
    MODEL_CONFIGS, DEFAULT_MODEL, BENCHMARK_FILES, TASK_CATEGORIES,
    OUTPUT_DIR, PROGRESS_UPDATE_FREQ, SAVE_PREDICTIONS,
    CATEGORY_TO_LEVEL, describe_task
)
from data_loader import load_task_samples, Sample
from metrics import MetricsCalculator, format_realtime_progress
from models import get_model


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Evaluate MLLM on Remote Sensing Temporal Analysis Benchmark"
    )

    parser.add_argument(
        "--model", "-m",
        type=str,
        default=DEFAULT_MODEL,
        choices=list(MODEL_CONFIGS.keys()),
        help=f"Model to evaluate (default: {DEFAULT_MODEL})"
    )

    parser.add_argument(
        "--tasks", "-t",
        type=str,
        nargs="+",
        default=None,
        help="Specific task files to evaluate (default: all tasks)"
    )

    parser.add_argument(
        "--output-dir", "-o",
        type=str,
        default=OUTPUT_DIR,
        help=f"Output directory for results (default: {OUTPUT_DIR})"
    )

    parser.add_argument(
        "--max-samples", "-n",
        type=int,
        default=None,
        help="Maximum samples per task (for quick testing)"
    )

    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Resume from a previous run (path to predictions JSON)"
    )

    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Do not save predictions"
    )

    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Verbose output (print each prediction)"
    )

    return parser.parse_args()


def create_output_dir(output_dir: str, model_name: str) -> str:
    """Create output directory with timestamp."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(output_dir, f"{model_name}_{timestamp}")
    os.makedirs(run_dir, exist_ok=True)
    return run_dir


def save_results(
    output_dir: str,
    predictions: List[Dict],
    metrics_calculator: MetricsCalculator,
    model_name: str,
    args: argparse.Namespace
) -> None:
    """
    Save evaluation results to files.

    Every task and category written to disk is annotated with its position in
    the four-level cognitive hierarchy of the paper, so that `by_category` reads
    directly against the LCP / TR / LTM / STR columns of the reported results
    table and `by_task` identifies each sub-task by its abbreviation.
    """
    # Save predictions, annotated with the taxonomy of each task
    annotated_predictions = []
    for pred in predictions:
        info = describe_task(pred.get("task_name", ""))
        annotated_predictions.append({
            **pred,
            "level": info.get("level"),
            "level_name": info.get("competency"),
            "task_abbr": info.get("abbr"),
            "task_full_name": info.get("name"),
        })

    predictions_path = os.path.join(output_dir, "predictions.json")
    with open(predictions_path, 'w', encoding='utf-8') as f:
        json.dump(annotated_predictions, f, ensure_ascii=False, indent=2)
    print(f"\nPredictions saved to: {predictions_path}")

    # Per-category results, prefixed with the competency level of the paper
    by_category = {
        category: {**CATEGORY_TO_LEVEL.get(category, {}), **category_metrics}
        for category, category_metrics
        in metrics_calculator.get_category_metrics(TASK_CATEGORIES).items()
    }

    # Save metrics
    metrics_data = {
        "model": model_name,
        "timestamp": datetime.now().isoformat(),
        "args": vars(args),
        "overall": metrics_calculator.get_overall_metrics(),
        "by_category": by_category,
        "by_task": {
            task_name: {
                **describe_task(task_name),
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
        }
    }

    metrics_path = os.path.join(output_dir, "metrics.json")
    with open(metrics_path, 'w', encoding='utf-8') as f:
        json.dump(metrics_data, f, ensure_ascii=False, indent=2)
    print(f"Metrics saved to: {metrics_path}")


def load_resume_data(resume_path: str) -> Dict[str, Dict[int, str]]:
    """
    Load predictions from a previous run for resuming.

    Returns:
        Dictionary mapping task_name -> {sample_id: prediction}
    """
    with open(resume_path, 'r', encoding='utf-8') as f:
        predictions = json.load(f)

    resume_data = {}
    for pred in predictions:
        task_name = pred['task_name']
        sample_id = pred['sample_id']
        prediction = pred['prediction']

        if task_name not in resume_data:
            resume_data[task_name] = {}
        resume_data[task_name][sample_id] = prediction

    return resume_data


def evaluate_task(
    model,
    task_file: str,
    metrics_calculator: MetricsCalculator,
    max_samples: Optional[int] = None,
    verbose: bool = False,
    resume_data: Optional[Dict[int, str]] = None
) -> List[Dict]:
    """
    Evaluate a single task.

    Args:
        model: The model to use for inference
        task_file: Name of the task JSON file
        metrics_calculator: Metrics calculator instance
        max_samples: Maximum number of samples to evaluate
        verbose: Whether to print each prediction
        resume_data: Previous predictions to reuse (sample_id -> prediction)

    Returns:
        List of prediction results
    """
    # Load samples
    samples = load_task_samples(task_file)

    if max_samples is not None:
        samples = samples[:max_samples]

    total_samples = len(samples)
    predictions = []

    print(f"\n{'='*60}")
    print(f"Evaluating: {task_file} ({total_samples} samples)")
    print(f"{'='*60}")

    # Progress bar
    pbar = tqdm(samples, desc=task_file, unit="sample")

    for sample in pbar:
        # Check if we can reuse previous prediction
        if resume_data and sample.sample_id in resume_data:
            prediction = resume_data[sample.sample_id]
        else:
            # Generate prediction
            try:
                prediction = model.generate(sample)
            except Exception as e:
                print(f"\nError generating prediction for sample {sample.sample_id}: {e}")
                prediction = ""

        # Evaluate
        result = metrics_calculator.update(
            task_name=task_file,
            prediction=prediction,
            ground_truth=sample.ground_truth,
            task_type=sample.task_type,
            sample_id=sample.sample_id
        )

        predictions.append(result)

        # Update progress bar
        task_metrics = metrics_calculator.get_task_metrics(task_file)
        if task_metrics:
            pbar.set_postfix({
                'Acc': f'{task_metrics.accuracy:.4f}',
                'Correct': f'{task_metrics.correct}/{task_metrics.total}'
            })

        # Verbose output
        if verbose:
            print(f"\n  Sample {sample.sample_id}:")
            print(f"    Prediction: {prediction[:100]}...")
            print(f"    Ground Truth: {sample.ground_truth}")
            print(f"    Correct: {result['correct']}")

    # Print task summary
    task_metrics = metrics_calculator.get_task_metrics(task_file)
    if task_metrics:
        print(f"\n  Task Summary: {task_metrics.correct}/{task_metrics.total} = {task_metrics.accuracy:.4f}")
        if task_metrics.is_multiple_choice_task():
            mc = task_metrics.multiple_choice
            print(f"  (Hit Rate: {mc.hit_rate:.4f}, Concentration: {mc.concentration_rate:.4f})")

    return predictions


def main():
    """Main evaluation function."""
    args = parse_args()

    print("=" * 80)
    print("Remote Sensing Temporal Analysis Benchmark Evaluation")
    print("=" * 80)

    # Determine tasks to evaluate
    task_files = args.tasks if args.tasks else BENCHMARK_FILES
    print(f"\nTasks to evaluate: {len(task_files)}")
    for tf in task_files:
        print(f"  - {tf}")

    # Load model configuration
    model_config = MODEL_CONFIGS[args.model]
    print(f"\nModel: {args.model}")
    print(f"Model path: {model_config['model_path']}")

    # Create output directory
    if not args.no_save:
        output_dir = create_output_dir(args.output_dir, args.model)
        print(f"Output directory: {output_dir}")
    else:
        output_dir = None

    # Load resume data if specified
    resume_data = {}
    if args.resume:
        print(f"\nResuming from: {args.resume}")
        resume_data = load_resume_data(args.resume)
        print(f"Loaded {sum(len(v) for v in resume_data.values())} previous predictions")

    # Initialize metrics calculator
    metrics_calculator = MetricsCalculator()

    # Load model
    print("\nLoading model...")
    model = get_model(args.model, model_config)
    model.load()

    # Evaluate each task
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
                resume_data=task_resume_data
            )

            all_predictions.extend(task_predictions)

            # Save intermediate results
            if output_dir and not args.no_save:
                save_results(
                    output_dir, all_predictions, metrics_calculator, args.model, args
                )

    except KeyboardInterrupt:
        print("\n\nEvaluation interrupted by user.")

    finally:
        # Unload model
        print("\nUnloading model...")
        model.unload()

    # Calculate total time
    total_time = time.time() - start_time
    print(f"\nTotal evaluation time: {total_time:.2f} seconds")

    # Print final summary
    metrics_calculator.print_summary(TASK_CATEGORIES)

    # Save final results
    if output_dir and not args.no_save:
        save_results(
            output_dir, all_predictions, metrics_calculator, args.model, args
        )


if __name__ == "__main__":
    main()
