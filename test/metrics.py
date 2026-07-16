# Metrics calculation module for Remote Sensing Temporal Analysis Benchmark

import re
from typing import List, Dict, Tuple, Optional, Set
from dataclasses import dataclass, field
from collections import defaultdict

from config import ORDERED_SEQUENCE_TASKS


@dataclass
class SingleChoiceMetrics:
    """Metrics for single-choice questions."""
    total: int = 0
    correct: int = 0

    @property
    def accuracy(self) -> float:
        return self.correct / self.total if self.total > 0 else 0.0


@dataclass
class MultipleChoiceMetrics:
    """Metrics for multiple-choice questions."""
    total: int = 0
    exact_match: int = 0  # All answers exactly match
    hit: int = 0  # At least one correct answer
    precision_sum: float = 0.0  # Sum of precision for concentration rate

    @property
    def accuracy(self) -> float:
        """Exact match accuracy."""
        return self.exact_match / self.total if self.total > 0 else 0.0

    @property
    def hit_rate(self) -> float:
        """Rate of at least hitting one correct answer."""
        return self.hit / self.total if self.total > 0 else 0.0

    @property
    def concentration_rate(self) -> float:
        """Average precision (predicted answers in ground truth / total predicted)."""
        return self.precision_sum / self.total if self.total > 0 else 0.0


@dataclass
class TaskMetrics:
    """Combined metrics for a task."""
    task_name: str
    single_choice: SingleChoiceMetrics = field(default_factory=SingleChoiceMetrics)
    multiple_choice: MultipleChoiceMetrics = field(default_factory=MultipleChoiceMetrics)

    @property
    def total(self) -> int:
        return self.single_choice.total + self.multiple_choice.total

    @property
    def correct(self) -> int:
        return self.single_choice.correct + self.multiple_choice.exact_match

    @property
    def accuracy(self) -> float:
        return self.correct / self.total if self.total > 0 else 0.0

    def is_multiple_choice_task(self) -> bool:
        """Check if this task contains multiple-choice questions."""
        return self.multiple_choice.total > 0


def parse_answer(answer_str: str) -> Set[str]:
    """
    Parse answer string to a set of option letters.

    Examples:
        "A." -> {"A"}
        "B, C." -> {"B", "C"}
        "A, D, B." -> {"A", "B", "D"}
        "The answer is B" -> {"B"}

    Args:
        answer_str: Raw answer string

    Returns:
        Set of option letters (uppercase)
    """
    if not answer_str:
        return set()

    # Convert to uppercase for matching
    answer_upper = answer_str.upper()

    # Strategy: Use multiple patterns from most specific to least specific

    # Pattern 1: Standard answer format "A." or "A," or "A, B, C."
    # Matches letters that are standalone (preceded by start/space/comma and followed by punctuation/comma/space/end)
    pattern_standard = r'(?:^|[\s,])([A-Z])(?:[.,]|$|\s(?=[A-Z](?:[.,\s]|$))|\s*$)'
    matches_standard = re.findall(pattern_standard, answer_upper)

    # Pattern 2: "answer is X" or "option X" or "choose X" style
    pattern_answer = r'(?:ANSWER|OPTION|CHOICE|SELECT|IS)\s*(?:IS\s*)?[:.]?\s*([A-Z])'
    matches_answer = re.findall(pattern_answer, answer_upper)

    # Pattern 2b: "X and Y" or "X or Y" style (e.g., "B and C are correct")
    pattern_and_or = r'\b([A-Z])\s+(?:AND|OR)\s+([A-Z])\b'
    matches_and_or = re.findall(pattern_and_or, answer_upper)
    # Flatten the tuples
    matches_and_or = [m for tup in matches_and_or for m in tup]

    # Pattern 3: Letters at the very beginning or end of string (common in short responses)
    pattern_boundary = r'^([A-Z])(?:[.,\s]|$)|(?:^|[.,\s])([A-Z])$'
    matches_boundary = re.findall(pattern_boundary, answer_upper)
    # Flatten tuples from boundary pattern
    matches_boundary = [m for tup in matches_boundary for m in tup if m]

    # Pattern 4: Comma-separated list pattern "A, B, C" or "A,B,C"
    pattern_list = r'([A-Z])(?:\s*,\s*([A-Z]))+|^([A-Z])(?:\s*,\s*([A-Z]))*\s*\.?$'

    # Combine matches from specific patterns
    all_matches = set(matches_standard) | set(matches_answer) | set(matches_and_or) | set(matches_boundary)

    # If we found matches with specific patterns, return them
    if all_matches:
        return all_matches

    # Fallback: For very short strings (likely just the answer), be more lenient
    stripped = answer_str.strip()

    # Check if string contains real words (not just option letters)
    # If it contains words longer than 2 chars, be more conservative
    has_words = bool(re.search(r'[A-Za-z]{3,}', stripped))

    if len(stripped) <= 10 and not has_words:
        # Very short, no real words - likely just option letters
        clean = re.sub(r'[^A-Za-z]', '', stripped)
        if clean and len(clean) <= 6:  # At most 6 options
            return set(clean.upper())

    # If string is moderate length and doesn't look like prose, try standalone letters
    if len(stripped) <= 30 and not has_words:
        # Match letters that appear to be standalone (not part of words)
        pattern_standalone = r'(?<![A-Za-z])([A-Za-z])(?![A-Za-z])'
        matches = re.findall(pattern_standalone, answer_str)
        if matches:
            return set(m.upper() for m in matches)

    # Return empty if nothing confident found
    return set()


def normalize_ground_truth(gt_str: str) -> Set[str]:
    """
    Normalize ground truth string to a set of option letters.

    Examples:
        "A." -> {"A"}
        "B, C." -> {"B", "C"}

    Args:
        gt_str: Ground truth string (e.g., "A." or "B, C.")

    Returns:
        Set of option letters
    """
    return parse_answer(gt_str)


def parse_answer_ordered(answer_str: str) -> List[str]:
    """
    Parse answer string to an ordered list of option letters.
    Preserves order and allows duplicates.

    Examples:
        "A, B, A, D." -> ["A", "B", "A", "D"]
        "A, C, A, B." -> ["A", "C", "A", "B"]
        "A." -> ["A"]

    Args:
        answer_str: Raw answer string

    Returns:
        List of option letters (uppercase) in order
    """
    if not answer_str:
        return []

    # Convert to uppercase
    answer_upper = answer_str.upper()

    # Pattern to match comma-separated letters: A, B, A, D.
    # This is the most common format for ordered sequences
    pattern_list = r'([A-Z])(?:\s*,\s*|\s*\.\s*$|\s*$)'
    matches = re.findall(pattern_list, answer_upper)

    if matches:
        return matches

    # Fallback: extract all standalone letters in order
    pattern_standalone = r'(?<![A-Za-z])([A-Za-z])(?![A-Za-z])'
    matches = re.findall(pattern_standalone, answer_str)
    if matches:
        return [m.upper() for m in matches]

    return []


def normalize_ground_truth_ordered(gt_str: str) -> List[str]:
    """
    Normalize ground truth string to an ordered list of option letters.

    Args:
        gt_str: Ground truth string (e.g., "A, B, A, D.")

    Returns:
        List of option letters in order
    """
    return parse_answer_ordered(gt_str)


def evaluate_ordered_sequence(prediction: str, ground_truth: str) -> Tuple[bool, bool, float]:
    """
    Evaluate an ordered sequence prediction.
    Order matters and duplicates are allowed.

    Args:
        prediction: Model's prediction string
        ground_truth: Ground truth answer (e.g., "A, B, A, D.")

    Returns:
        Tuple of (exact_match, hit, precision)
        - exact_match: True if order and elements match exactly
        - hit: True if at least one correct element at correct position
        - precision: Ratio of correct position matches to total predicted
    """
    pred_list = parse_answer_ordered(prediction)
    gt_list = normalize_ground_truth_ordered(ground_truth)

    # Exact match: lists must be identical (same order, same elements, same length)
    exact_match = pred_list == gt_list

    # Hit: at least one element matches at the same position
    hit = False
    correct_positions = 0
    for i, (p, g) in enumerate(zip(pred_list, gt_list)):
        if p == g:
            hit = True
            correct_positions += 1

    # Precision: correct position matches / max(len(pred), len(gt))
    # This penalizes both missing elements and extra elements
    if len(pred_list) > 0 or len(gt_list) > 0:
        precision = correct_positions / max(len(pred_list), len(gt_list))
    else:
        precision = 0.0

    return exact_match, hit, precision


def evaluate_single_choice(prediction: str, ground_truth: str) -> bool:
    """
    Evaluate a single-choice prediction.

    Args:
        prediction: Model's prediction string
        ground_truth: Ground truth answer (e.g., "A.")

    Returns:
        True if correct, False otherwise
    """
    pred_set = parse_answer(prediction)
    gt_set = normalize_ground_truth(ground_truth)

    # For single choice, we check if the prediction contains the correct answer
    # If multiple options are predicted, we take the first one
    if len(gt_set) == 1 and len(pred_set) >= 1:
        gt_letter = list(gt_set)[0]
        # Check if ground truth is in predictions (lenient) or exact match
        return gt_letter in pred_set

    return pred_set == gt_set


def evaluate_multiple_choice(prediction: str, ground_truth: str) -> Tuple[bool, bool, float]:
    """
    Evaluate a multiple-choice prediction.

    Args:
        prediction: Model's prediction string
        ground_truth: Ground truth answer (e.g., "B, C.")

    Returns:
        Tuple of (exact_match, hit, precision)
        - exact_match: True if all answers exactly match
        - hit: True if at least one correct answer
        - precision: Ratio of correct predictions to total predictions (concentration rate)
    """
    pred_set = parse_answer(prediction)
    gt_set = normalize_ground_truth(ground_truth)

    # Exact match
    exact_match = pred_set == gt_set

    # Hit (at least one correct)
    hit = len(pred_set & gt_set) > 0 if pred_set else False

    # Precision (concentration rate): correct predictions / total predictions
    if len(pred_set) > 0:
        precision = len(pred_set & gt_set) / len(pred_set)
    else:
        precision = 0.0

    return exact_match, hit, precision


class MetricsCalculator:
    """Calculator for tracking and computing metrics across tasks."""

    def __init__(self):
        self.task_metrics: Dict[str, TaskMetrics] = defaultdict(
            lambda: TaskMetrics(task_name="")
        )
        self.predictions: List[Dict] = []

    def update(
        self,
        task_name: str,
        prediction: str,
        ground_truth: str,
        task_type: str,
        sample_id: int = 0
    ) -> Dict:
        """
        Update metrics with a new prediction.

        Args:
            task_name: Name of the task (JSON file name)
            prediction: Model's prediction string
            ground_truth: Ground truth answer
            task_type: "Single Choice" or "Multiple Choice"
            sample_id: Sample identifier

        Returns:
            Dictionary with evaluation result for this sample
        """
        # Initialize task metrics if needed
        if task_name not in self.task_metrics:
            self.task_metrics[task_name] = TaskMetrics(task_name=task_name)

        metrics = self.task_metrics[task_name]

        # Evaluate based on task type
        result = {
            "task_name": task_name,
            "sample_id": sample_id,
            "prediction": prediction,
            "ground_truth": ground_truth,
            "task_type": task_type,
        }

        # Check if this is an ordered sequence task (order matters, duplicates allowed)
        if task_name in ORDERED_SEQUENCE_TASKS:
            exact_match, hit, precision = evaluate_ordered_sequence(prediction, ground_truth)

            metrics.multiple_choice.total += 1
            if exact_match:
                metrics.multiple_choice.exact_match += 1
            if hit:
                metrics.multiple_choice.hit += 1
            metrics.multiple_choice.precision_sum += precision

            result.update({
                "correct": exact_match,
                "hit": hit,
                "precision": precision,
                "pred_options": parse_answer_ordered(prediction),
                "gt_options": normalize_ground_truth_ordered(ground_truth),
                "is_ordered": True,
            })
        elif task_type == "Multiple Choice":
            exact_match, hit, precision = evaluate_multiple_choice(prediction, ground_truth)

            metrics.multiple_choice.total += 1
            if exact_match:
                metrics.multiple_choice.exact_match += 1
            if hit:
                metrics.multiple_choice.hit += 1
            metrics.multiple_choice.precision_sum += precision

            result.update({
                "correct": exact_match,
                "hit": hit,
                "precision": precision,
                "pred_options": list(parse_answer(prediction)),
                "gt_options": list(normalize_ground_truth(ground_truth)),
            })
        else:
            correct = evaluate_single_choice(prediction, ground_truth)

            metrics.single_choice.total += 1
            if correct:
                metrics.single_choice.correct += 1

            result.update({
                "correct": correct,
                "pred_options": list(parse_answer(prediction)),
                "gt_options": list(normalize_ground_truth(ground_truth)),
            })

        self.predictions.append(result)
        return result

    def get_task_metrics(self, task_name: str) -> Optional[TaskMetrics]:
        """Get metrics for a specific task."""
        return self.task_metrics.get(task_name)

    def get_all_metrics(self) -> Dict[str, TaskMetrics]:
        """Get metrics for all tasks."""
        return dict(self.task_metrics)

    def get_overall_metrics(self) -> Dict:
        """
        Calculate overall metrics across all tasks.

        Returns:
            Dictionary with overall statistics
        """
        total_samples = 0
        total_correct = 0
        total_single = 0
        correct_single = 0
        total_multi = 0
        correct_multi = 0
        hit_multi = 0
        precision_sum_multi = 0.0

        for metrics in self.task_metrics.values():
            # Single choice
            total_single += metrics.single_choice.total
            correct_single += metrics.single_choice.correct

            # Multiple choice
            total_multi += metrics.multiple_choice.total
            correct_multi += metrics.multiple_choice.exact_match
            hit_multi += metrics.multiple_choice.hit
            precision_sum_multi += metrics.multiple_choice.precision_sum

        total_samples = total_single + total_multi
        total_correct = correct_single + correct_multi

        return {
            "total_samples": total_samples,
            "total_correct": total_correct,
            "overall_accuracy": total_correct / total_samples if total_samples > 0 else 0.0,
            "single_choice": {
                "total": total_single,
                "correct": correct_single,
                "accuracy": correct_single / total_single if total_single > 0 else 0.0,
            },
            "multiple_choice": {
                "total": total_multi,
                "exact_match": correct_multi,
                "accuracy": correct_multi / total_multi if total_multi > 0 else 0.0,
                "hit": hit_multi,
                "hit_rate": hit_multi / total_multi if total_multi > 0 else 0.0,
                "concentration_rate": precision_sum_multi / total_multi if total_multi > 0 else 0.0,
            },
        }

    def get_category_metrics(self, task_categories: Dict[str, List[str]]) -> Dict[str, Dict]:
        """
        Calculate metrics grouped by task categories.

        Args:
            task_categories: Dictionary mapping category names to task file lists

        Returns:
            Dictionary with metrics for each category
        """
        category_metrics = {}

        for category, task_files in task_categories.items():
            cat_total = 0
            cat_correct = 0
            cat_single_total = 0
            cat_single_correct = 0
            cat_multi_total = 0
            cat_multi_correct = 0
            cat_multi_hit = 0
            cat_multi_precision_sum = 0.0

            for task_file in task_files:
                if task_file in self.task_metrics:
                    metrics = self.task_metrics[task_file]

                    cat_single_total += metrics.single_choice.total
                    cat_single_correct += metrics.single_choice.correct

                    cat_multi_total += metrics.multiple_choice.total
                    cat_multi_correct += metrics.multiple_choice.exact_match
                    cat_multi_hit += metrics.multiple_choice.hit
                    cat_multi_precision_sum += metrics.multiple_choice.precision_sum

            cat_total = cat_single_total + cat_multi_total
            cat_correct = cat_single_correct + cat_multi_correct

            category_metrics[category] = {
                "total": cat_total,
                "correct": cat_correct,
                "accuracy": cat_correct / cat_total if cat_total > 0 else 0.0,
                "single_choice": {
                    "total": cat_single_total,
                    "correct": cat_single_correct,
                    "accuracy": cat_single_correct / cat_single_total if cat_single_total > 0 else 0.0,
                },
                "multiple_choice": {
                    "total": cat_multi_total,
                    "exact_match": cat_multi_correct,
                    "accuracy": cat_multi_correct / cat_multi_total if cat_multi_total > 0 else 0.0,
                    "hit": cat_multi_hit,
                    "hit_rate": cat_multi_hit / cat_multi_total if cat_multi_total > 0 else 0.0,
                    "concentration_rate": cat_multi_precision_sum / cat_multi_total if cat_multi_total > 0 else 0.0,
                },
            }

        return category_metrics

    def print_summary(self, task_categories: Optional[Dict[str, List[str]]] = None) -> None:
        """Print a summary of all metrics."""
        print("\n" + "=" * 80)
        print("EVALUATION SUMMARY")
        print("=" * 80)

        # Overall metrics
        overall = self.get_overall_metrics()
        print(f"\n{'Overall Results':=^60}")
        print(f"Total Samples: {overall['total_samples']}")
        print(f"Total Correct: {overall['total_correct']}")
        print(f"Overall Accuracy: {overall['overall_accuracy']:.4f} ({overall['overall_accuracy']*100:.2f}%)")

        # Single choice summary
        sc = overall['single_choice']
        print(f"\n  Single Choice: {sc['correct']}/{sc['total']} = {sc['accuracy']:.4f} ({sc['accuracy']*100:.2f}%)")

        # Multiple choice summary
        mc = overall['multiple_choice']
        print(f"  Multiple Choice:")
        print(f"    Exact Match: {mc['exact_match']}/{mc['total']} = {mc['accuracy']:.4f} ({mc['accuracy']*100:.2f}%)")
        print(f"    Hit Rate: {mc['hit']}/{mc['total']} = {mc['hit_rate']:.4f} ({mc['hit_rate']*100:.2f}%)")
        print(f"    Concentration Rate: {mc['concentration_rate']:.4f} ({mc['concentration_rate']*100:.2f}%)")

        # Category metrics
        if task_categories:
            print(f"\n{'Results by Category':=^60}")
            cat_metrics = self.get_category_metrics(task_categories)

            for category, metrics in cat_metrics.items():
                print(f"\n  [{category}]")
                print(f"    Total: {metrics['correct']}/{metrics['total']} = {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)")

                if metrics['multiple_choice']['total'] > 0:
                    mc = metrics['multiple_choice']
                    print(f"    (Multiple Choice - Hit Rate: {mc['hit_rate']:.4f}, Concentration: {mc['concentration_rate']:.4f})")

        # Per-task metrics
        print(f"\n{'Results by Task':=^60}")
        for task_name, metrics in sorted(self.task_metrics.items()):
            print(f"\n  {task_name}:")
            print(f"    Accuracy: {metrics.correct}/{metrics.total} = {metrics.accuracy:.4f} ({metrics.accuracy*100:.2f}%)")

            if metrics.is_multiple_choice_task():
                mc = metrics.multiple_choice
                print(f"    (Hit Rate: {mc.hit_rate:.4f}, Concentration: {mc.concentration_rate:.4f})")


def format_realtime_progress(
    task_name: str,
    current: int,
    total: int,
    task_metrics: TaskMetrics
) -> str:
    """
    Format a real-time progress string.

    Args:
        task_name: Name of current task
        current: Current sample number
        total: Total samples in task
        task_metrics: Current metrics for the task

    Returns:
        Formatted progress string
    """
    acc = task_metrics.accuracy

    progress = f"[{current}/{total}] {task_name}: Acc={acc:.4f}"

    if task_metrics.is_multiple_choice_task():
        mc = task_metrics.multiple_choice
        progress += f" | Hit={mc.hit_rate:.4f} | Conc={mc.concentration_rate:.4f}"

    return progress


if __name__ == "__main__":
    # Test the metrics module
    calculator = MetricsCalculator()

    # Test single choice
    print("Testing single choice evaluation:")
    test_cases_sc = [
        ("A", "A.", True),
        ("B.", "A.", False),
        ("The answer is A", "A.", True),
        ("I think the answer is B because...", "B.", True),
        ("C", "C.", True),
    ]

    for pred, gt, expected in test_cases_sc:
        result = calculator.update("test_single", pred, gt, "Single Choice")
        print(f"  Pred: '{pred}' | GT: '{gt}' | Correct: {result['correct']} (expected: {expected})")

    # Test multiple choice
    print("\nTesting multiple choice evaluation:")
    test_cases_mc = [
        ("A, B", "A, B.", True, True, 1.0),
        ("A, B, C", "A, B.", False, True, 2/3),
        ("A", "A, B.", False, True, 1.0),
        ("C, D", "A, B.", False, False, 0.0),
        ("B, A", "A, B.", True, True, 1.0),
    ]

    for pred, gt, exp_exact, exp_hit, exp_prec in test_cases_mc:
        result = calculator.update("test_multi", pred, gt, "Multiple Choice")
        print(f"  Pred: '{pred}' | GT: '{gt}'")
        print(f"    Exact: {result['correct']} (exp: {exp_exact}) | Hit: {result['hit']} (exp: {exp_hit}) | Prec: {result['precision']:.2f} (exp: {exp_prec:.2f})")

    # Print summary
    calculator.print_summary()
