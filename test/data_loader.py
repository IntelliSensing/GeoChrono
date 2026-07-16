# Data loading and preprocessing module for Remote Sensing Temporal Analysis Benchmark

import json
import os
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, field

from config import (
    DATA_ROOT, BENCHMARK_DIR, CROSS_REGION_TASKS, MULTIPLE_CHOICE_TASKS
)
from system_prompt import get_system_prompt


@dataclass
class Sample:
    """A single evaluation sample."""
    sample_id: int
    task_file: str
    image_paths: List[str]
    time_stamps: List[str]
    system_prompt: str
    question: str  # The question text
    options_str: str  # The options string (e.g., "A. xxx, B. yyy")
    ground_truth: str  # ground_truth_option (e.g., "A." or "B, C.")
    task_type: str  # "Single Choice" or "Multiple Choice"
    is_cross_region: bool = False  # Whether this is a cross-region task
    raw_data: Dict = field(default_factory=dict)  # Original JSON data


@dataclass
class CrossRegionSample(Sample):
    """A cross-region evaluation sample with two image sequences."""
    image_paths_1: List[str] = field(default_factory=list)
    time_stamps_1: List[str] = field(default_factory=list)
    image_paths_2: List[str] = field(default_factory=list)
    time_stamps_2: List[str] = field(default_factory=list)


def extract_year(timestamp: str) -> str:
    """Extract year from timestamp string (first 4 characters)."""
    return timestamp[:4]


def load_benchmark_file(json_file: str) -> List[Dict]:
    """Load a benchmark JSON file."""
    json_path = os.path.join(BENCHMARK_DIR, json_file)
    with open(json_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def is_cross_region_task(json_file: str) -> bool:
    """Check if the task is a cross-region task."""
    return json_file in CROSS_REGION_TASKS


def is_multiple_choice_task(json_file: str) -> bool:
    """Check if the task is a multiple-choice task."""
    return json_file in MULTIPLE_CHOICE_TASKS


def get_task_type(json_file: str, sample_data: Dict) -> str:
    """Determine the task type from the JSON file name or sample data."""
    # First check if task_type is in the sample data
    if "task_type" in sample_data:
        return sample_data["task_type"]

    # Otherwise infer from the file name
    if is_multiple_choice_task(json_file):
        return "Multiple Choice"
    return "Single Choice"


def process_single_region_sample(
    sample_idx: int,
    sample_data: Dict,
    json_file: str,
    system_prompt: str
) -> Sample:
    """Process a single-region sample."""
    # Extract data
    image_list = sample_data.get("image_list", [])
    time_stamps = sample_data.get("time_stamps", [])

    # Handle different prompt field names
    question = sample_data.get("prompts") or sample_data.get("prompt", "")
    options_str = sample_data.get("options_str", "")
    ground_truth = sample_data.get("ground_truth_option", "")

    # Build full image paths
    full_image_paths = [os.path.join(DATA_ROOT, p) for p in image_list]

    # Get task type
    task_type = get_task_type(json_file, sample_data)

    return Sample(
        sample_id=sample_idx,
        task_file=json_file,
        image_paths=full_image_paths,
        time_stamps=time_stamps,
        system_prompt=system_prompt,
        question=question,
        options_str=options_str,
        ground_truth=ground_truth,
        task_type=task_type,
        is_cross_region=False,
        raw_data=sample_data
    )


def process_cross_region_sample(
    sample_idx: int,
    sample_data: Dict,
    json_file: str,
    system_prompt: str
) -> CrossRegionSample:
    """Process a cross-region sample."""
    # Extract data for both regions
    image_list_1 = sample_data.get("image_list_1", [])
    time_stamps_1 = sample_data.get("time_stamps_1", [])
    image_list_2 = sample_data.get("image_list_2", [])
    time_stamps_2 = sample_data.get("time_stamps_2", [])

    # Handle different prompt field names
    question = sample_data.get("prompts") or sample_data.get("prompt", "")
    options_str = sample_data.get("options_str", "")
    ground_truth = sample_data.get("ground_truth_option", "")

    # Build full image paths
    full_image_paths_1 = [os.path.join(DATA_ROOT, p) for p in image_list_1]
    full_image_paths_2 = [os.path.join(DATA_ROOT, p) for p in image_list_2]
    full_image_paths = full_image_paths_1 + full_image_paths_2

    # Get task type
    task_type = get_task_type(json_file, sample_data)

    return CrossRegionSample(
        sample_id=sample_idx,
        task_file=json_file,
        image_paths=full_image_paths,
        time_stamps=time_stamps_1 + time_stamps_2,
        system_prompt=system_prompt,
        question=question,
        options_str=options_str,
        ground_truth=ground_truth,
        task_type=task_type,
        is_cross_region=True,
        raw_data=sample_data,
        image_paths_1=full_image_paths_1,
        time_stamps_1=time_stamps_1,
        image_paths_2=full_image_paths_2,
        time_stamps_2=time_stamps_2
    )


def load_task_samples(json_file: str) -> List[Sample]:
    """
    Load all samples from a benchmark task file.

    Args:
        json_file: Name of the JSON file (e.g., "Object_Appear_Memory_HBB_Box.json")

    Returns:
        List of Sample objects
    """
    # Load raw data
    raw_samples = load_benchmark_file(json_file)

    # Get system prompt
    system_prompt = get_system_prompt(json_file)

    # Check if cross-region task
    is_cross_region = is_cross_region_task(json_file)

    # Process samples
    samples = []
    for idx, sample_data in enumerate(raw_samples):
        if is_cross_region:
            sample = process_cross_region_sample(idx, sample_data, json_file, system_prompt)
        else:
            sample = process_single_region_sample(idx, sample_data, json_file, system_prompt)
        samples.append(sample)

    return samples


def load_all_samples(task_files: Optional[List[str]] = None) -> Dict[str, List[Sample]]:
    """
    Load samples from multiple task files.

    Args:
        task_files: List of JSON file names. If None, loads all benchmark files.

    Returns:
        Dictionary mapping task file names to lists of samples
    """
    from config import BENCHMARK_FILES

    if task_files is None:
        task_files = BENCHMARK_FILES

    all_samples = {}
    for json_file in task_files:
        print(f"Loading {json_file}...")
        samples = load_task_samples(json_file)
        all_samples[json_file] = samples
        print(f"  Loaded {len(samples)} samples")

    return all_samples


def validate_image_paths(samples: List[Sample]) -> Tuple[int, List[str]]:
    """
    Validate that all image paths exist.

    Returns:
        Tuple of (valid_count, list_of_missing_paths)
    """
    missing_paths = []
    valid_count = 0

    for sample in samples:
        all_exist = True
        for path in sample.image_paths:
            if not os.path.exists(path):
                missing_paths.append(path)
                all_exist = False
        if all_exist:
            valid_count += 1

    return valid_count, missing_paths


def get_user_prompt_display(sample: Sample) -> str:
    """
    Generate a display-friendly user prompt string (for logging purposes).
    This shows what the prompt would look like in text form.
    """
    if sample.is_cross_region and isinstance(sample, CrossRegionSample):
        # Cross-region format
        lines = ["Region#1:"]
        for ts in sample.time_stamps_1:
            year = extract_year(ts)
            lines.append(f"{year}:[IMAGE]")
        lines.append("")
        lines.append("Region#2:")
        for ts in sample.time_stamps_2:
            year = extract_year(ts)
            lines.append(f"{year}:[IMAGE]")
    else:
        # Single-region format
        lines = []
        for ts in sample.time_stamps:
            year = extract_year(ts)
            lines.append(f"{year}:[IMAGE]")

    lines.append("")
    lines.append(sample.question)
    lines.append(f"Choose from: {sample.options_str}")

    return "\n".join(lines)


def visualize_interleaved_structure(sample: Sample) -> str:
    """
    Helper function to visualize the interleaved image-text structure for debugging.
    This does not require torch and can be used for testing.

    Args:
        sample: The evaluation sample

    Returns:
        A string representation of the message structure
    """
    lines = []
    lines.append("=" * 60)
    lines.append("MESSAGE STRUCTURE VISUALIZATION")
    lines.append("=" * 60)

    lines.append("\n[SYSTEM MESSAGE]")
    lines.append(f"{sample.system_prompt[:200]}...")

    lines.append("\n[USER MESSAGE - Interleaved Content]")

    if sample.is_cross_region and isinstance(sample, CrossRegionSample):
        lines.append("Region#1:")
        for path, ts in zip(sample.image_paths_1, sample.time_stamps_1):
            year = ts[:4]
            lines.append(f"  {year}: [IMAGE: {os.path.basename(path)}]")

        lines.append("\nRegion#2:")
        for path, ts in zip(sample.image_paths_2, sample.time_stamps_2):
            year = ts[:4]
            lines.append(f"  {year}: [IMAGE: {os.path.basename(path)}]")
    else:
        for path, ts in zip(sample.image_paths, sample.time_stamps):
            year = ts[:4]
            lines.append(f"  {year}: [IMAGE: {os.path.basename(path)}]")

    lines.append(f"\n  [QUESTION]: {sample.question[:100]}...")
    lines.append(f"  [OPTIONS]: {sample.options_str}")

    lines.append("\n" + "=" * 60)

    return "\n".join(lines)


if __name__ == "__main__":
    # Test the data loader
    print("Testing data loader...")

    # Test single task
    test_file = "Object_Classification_HBB_Box.json"
    samples = load_task_samples(test_file)

    print(f"\nLoaded {len(samples)} samples from {test_file}")

    if samples:
        sample = samples[0]
        print(f"\nSample 0:")
        print(f"  Task type: {sample.task_type}")
        print(f"  Number of images: {len(sample.image_paths)}")
        print(f"  Number of timestamps: {len(sample.time_stamps)}")
        print(f"  Ground truth: {sample.ground_truth}")
        print(f"  Is cross-region: {sample.is_cross_region}")
        print(f"\n  System prompt preview:")
        print(f"  {sample.system_prompt[:200]}...")
        print(f"\n  Question: {sample.question[:200]}...")
        print(f"\n  Options: {sample.options_str}")
        print(f"\n  Display prompt:")
        print(get_user_prompt_display(sample))

    # Test cross-region task
    cross_file = "Cross_View_Object_Development_Comparison_HBB_Box.json"
    cross_samples = load_task_samples(cross_file)

    print(f"\n\nLoaded {len(cross_samples)} samples from {cross_file}")

    if cross_samples:
        sample = cross_samples[0]
        print(f"\nCross-region Sample 0:")
        print(f"  Task type: {sample.task_type}")
        print(f"  Total images: {len(sample.image_paths)}")
        print(f"  Is cross-region: {sample.is_cross_region}")
        if isinstance(sample, CrossRegionSample):
            print(f"  Region 1 images: {len(sample.image_paths_1)}")
            print(f"  Region 1 timestamps: {sample.time_stamps_1}")
            print(f"  Region 2 images: {len(sample.image_paths_2)}")
            print(f"  Region 2 timestamps: {sample.time_stamps_2}")
        print(f"  Ground truth: {sample.ground_truth}")
        print(f"\n  Display prompt:")
        print(get_user_prompt_display(sample))
