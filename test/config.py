# Configuration for Remote Sensing Temporal Analysis Benchmark Evaluation

import os

# ============================================================================
# Paths Configuration
# ============================================================================

# Data root directory (where images are stored)
DATA_ROOT = os.environ.get("CHRONOBENCH_DATA_ROOT", "/path/to/ChronoBench")

# Benchmark JSON files directory
BENCHMARK_DIR = os.environ.get("CHRONOBENCH_JSON_DIR", "/path/to/ChronoBench/benchmark")

# Results output directory
OUTPUT_DIR = os.environ.get("EVAL_OUTPUT_DIR",
                            os.path.join(os.path.dirname(os.path.abspath(__file__)), "results"))

# ============================================================================
# Model Configurations
# ============================================================================

MODEL_CONFIGS = {
    "qwen3vl-32b": {
        "model_path": "/path/to/Qwen3VL/32B",
        "model_class": "Qwen3VL",
        "dtype": "bfloat16",
        "attn_implementation": "flash_attention_2",
        "device_map": "auto",
        "max_new_tokens": 128,
        "is_moe": False,  # Standard model (not MoE)
    },
    "qwen3vl-30b-a3b": {
        "model_path": "/path/to/Qwen3VL/30B-A3B",
        "model_class": "Qwen3VL",
        "dtype": "bfloat16",
        "attn_implementation": "flash_attention_2",
        "device_map": "auto",
        "max_new_tokens": 128,
        "is_moe": True,  # MoE model
    },
    "qwen3vl-8b": {
        "model_path": "/path/to/Qwen3VL/8B",
        "model_class": "Qwen3VL",
        "dtype": "bfloat16",
        "attn_implementation": "flash_attention_2",
        "device_map": "auto",
        "max_new_tokens": 128,
        "is_moe": False,  # Standard model (not MoE)
    },
    "qwen3vl-8b-thinking": {
        "model_path": "/path/to/Qwen3VL/8B-Thinking",
        "model_class": "Qwen3VL",
        "dtype": "bfloat16",
        "attn_implementation": "flash_attention_2",
        "device_map": "auto",
        "max_new_tokens": 40960,
        "is_moe": False,
        "is_thinking": True,
        "generation_params": {
            "do_sample": True,
            "top_p": 0.95,
            "top_k": 20,
            "temperature": 1.0,
            "repetition_penalty": 1.0,
        },
    },
    "qwen3vl-4b": {
        "model_path": "/path/to/output/ottc",
        "model_class": "Qwen3VL",
        "dtype": "bfloat16",
        "attn_implementation": "flash_attention_2",
        "device_map": "auto",
        "max_new_tokens": 128,
        "is_moe": False,  # Standard model (not MoE)
    },
    "internvl3_5-38b": {
        "model_path": "/path/to/InternVL3_5/38B",
        "model_class": "InternVL3_5",
        "dtype": "bfloat16",
        "attn_implementation": "flash_attention_2",
        "device_map": "auto",
        "max_new_tokens": 128,
    },
    "internvl3_5-14b": {
        "model_path": "/path/to/InternVL3_5/14B",
        "model_class": "InternVL3_5",
        "dtype": "bfloat16",
        "attn_implementation": "flash_attention_2",
        "device_map": "auto",
        "max_new_tokens": 128,
    },
    "internvl3_5-8b": {
        "model_path": "/path/to/InternVL3_5/8B",
        "model_class": "InternVL3_5",
        "dtype": "bfloat16",
        "attn_implementation": "flash_attention_2",
        "device_map": "auto",
        "max_new_tokens": 128,
    },
    "internvl3_5-4b": {
        "model_path": "/path/to/InternVL3_5/4B",
        "model_class": "InternVL3_5",
        "dtype": "bfloat16",
        "attn_implementation": "flash_attention_2",
        "device_map": "auto",
        "max_new_tokens": 128,
    },
    "earthdial-4b": {
        "model_path": "/path/to/GeoModel/EarthDial",
        "model_class": "EarthDial",
        "max_new_tokens": 128,
    },
}

# Default model to use
DEFAULT_MODEL = "qwen3vl-8b"

# ============================================================================
# Task Configurations
# ============================================================================

# All benchmark JSON files
BENCHMARK_FILES = [
    # Memory Tasks
    "Object_Appear_Memory_Coordinate.json",
    "Object_Appear_Memory_HBB_Box.json",
    "Object_Change_Memory_Coordinate.json",
    "Object_Change_Memory_HBB_Box.json",
    "Object_History_Memory_Coordinate.json",
    "Object_History_Memory_HBB_Box.json",

    # Relation Assessment Tasks
    "Bi_Temporal_Class_Level_Change_Perception.json",
    "Bi_Temporal_Class_Level_Change_Perception_Single.json",
    "Long_Temporal_Class_Level_Change_Perception.json",
    "Temporal_Object_Level_Change_Perception_Geo_Coordinate.json",
    "Temporal_Object_Level_Change_Perception_HBB_Box.json",

    # Spatio-temporal Reasoning Tasks
    "Change_Speed_Substantial.json",
    "Region_Comparison_HBB_Box.json",
    "Object_Development_Comparison_Coordinate.json",
    "Object_Development_Comparison_HBB_Box.json",
    "Cross_View_Object_Development_Comparison_Coordinate.json",
    "Cross_View_Object_Development_Comparison_HBB_Box.json",

    # Perception Tasks
    "Object_Classification_Coordinate.json",
    "Object_Classification_HBB_Box.json",
]

# Task categories for grouped reporting
TASK_CATEGORIES = {
    "Memory": [
        "Object_Appear_Memory_Coordinate.json",
        "Object_Appear_Memory_HBB_Box.json",
        "Object_Change_Memory_Coordinate.json",
        "Object_Change_Memory_HBB_Box.json",
        "Object_History_Memory_Coordinate.json",
        "Object_History_Memory_HBB_Box.json",
    ],
    "Relation_Assessment": [
        "Bi_Temporal_Class_Level_Change_Perception.json",
        "Bi_Temporal_Class_Level_Change_Perception_Single.json",
        "Long_Temporal_Class_Level_Change_Perception.json",
        "Temporal_Object_Level_Change_Perception_Geo_Coordinate.json",
        "Temporal_Object_Level_Change_Perception_HBB_Box.json",
    ],
    "Spatio_Temporal_Reasoning": [
        "Change_Speed_Substantial.json",
        "Region_Comparison_HBB_Box.json",
        "Object_Development_Comparison_Coordinate.json",
        "Object_Development_Comparison_HBB_Box.json",
        "Cross_View_Object_Development_Comparison_Coordinate.json",
        "Cross_View_Object_Development_Comparison_HBB_Box.json",
    ],
    "Perception": [
        "Object_Classification_Coordinate.json",
        "Object_Classification_HBB_Box.json",
    ],
}

# Files that are cross-region tasks (special input format)
CROSS_REGION_TASKS = [
    "Cross_View_Object_Development_Comparison_Coordinate.json",
    "Cross_View_Object_Development_Comparison_HBB_Box.json",
]

# Files that are multiple-choice tasks
MULTIPLE_CHOICE_TASKS = [
    "Bi_Temporal_Class_Level_Change_Perception.json",
    "Long_Temporal_Class_Level_Change_Perception.json",
    "Temporal_Object_Level_Change_Perception_Geo_Coordinate.json",
    "Temporal_Object_Level_Change_Perception_HBB_Box.json",
    "Object_History_Memory_Coordinate.json",
    "Object_History_Memory_HBB_Box.json",
]

# Files that require ordered sequence matching (order matters, duplicates allowed)
ORDERED_SEQUENCE_TASKS = [
    "Object_History_Memory_Coordinate.json",
    "Object_History_Memory_HBB_Box.json",
]

# ============================================================================
# Paper Taxonomy
# ============================================================================
#
# The task category and file names above are the working names used while the
# benchmark was built, and are kept as-is so that released downloads and
# existing scripts keep working. The mapping below relates them to the
# four-level cognitive hierarchy of the paper, so that evaluation outputs can be
# read against the reported results table without consulting the paper.

# Task category -> competency level of the paper
CATEGORY_TO_LEVEL = {
    "Perception":                {"level": "L0", "competency": "Land Cover Perception",     "abbr": "LCP"},
    "Relation_Assessment":       {"level": "L1", "competency": "Temporal Recognition",      "abbr": "TR"},
    "Memory":                    {"level": "L2", "competency": "Long-Term Memory",          "abbr": "LTM"},
    "Spatio_Temporal_Reasoning": {"level": "L3", "competency": "Spatio-Temporal Reasoning", "abbr": "STR"},
}

# Benchmark file -> sub-task of the paper (Sec. 3.1)
TASK_TAXONOMY = {
    # L0 - Land Cover Perception
    "Object_Classification_Coordinate.json":
        {"level": "L0", "abbr": "OP", "name": "Object Perception", "modality": "Geo Coordinate"},
    "Object_Classification_HBB_Box.json":
        {"level": "L0", "abbr": "OP", "name": "Object Perception", "modality": "HBB Box"},

    # L1 - Temporal Recognition
    "Bi_Temporal_Class_Level_Change_Perception.json":
        {"level": "L1", "abbr": "BCC", "name": "Bi-Temporal Class-Level Change Recognition", "modality": "Image"},
    "Bi_Temporal_Class_Level_Change_Perception_Single.json":
        {"level": "L1", "abbr": "BCAC", "name": "Bi-Temporal Class-Level Area Change Recognition", "modality": "Image"},
    "Long_Temporal_Class_Level_Change_Perception.json":
        {"level": "L1", "abbr": "LCC", "name": "Long-Temporal Class-Level Change Recognition", "modality": "Image"},
    "Temporal_Object_Level_Change_Perception_Geo_Coordinate.json":
        {"level": "L1", "abbr": "BOC", "name": "Bi-Temporal Object-Level Change Recognition", "modality": "Geo Coordinate"},
    "Temporal_Object_Level_Change_Perception_HBB_Box.json":
        {"level": "L1", "abbr": "BOC", "name": "Bi-Temporal Object-Level Change Recognition", "modality": "HBB Box"},

    # L2 - Long-Term Memory
    "Object_Appear_Memory_Coordinate.json":
        {"level": "L2", "abbr": "OAM", "name": "Object Appear Memory", "modality": "Geo Coordinate"},
    "Object_Appear_Memory_HBB_Box.json":
        {"level": "L2", "abbr": "OAM", "name": "Object Appear Memory", "modality": "HBB Box"},
    "Object_Change_Memory_Coordinate.json":
        {"level": "L2", "abbr": "OCM", "name": "Object Change Memory", "modality": "Geo Coordinate"},
    "Object_Change_Memory_HBB_Box.json":
        {"level": "L2", "abbr": "OCM", "name": "Object Change Memory", "modality": "HBB Box"},
    "Object_History_Memory_Coordinate.json":
        {"level": "L2", "abbr": "OHM", "name": "Object History Memory", "modality": "Geo Coordinate"},
    "Object_History_Memory_HBB_Box.json":
        {"level": "L2", "abbr": "OHM", "name": "Object History Memory", "modality": "HBB Box"},

    # L3 - Spatio-Temporal Reasoning
    "Object_Development_Comparison_Coordinate.json":
        {"level": "L3", "abbr": "OCO", "name": "Object Construction Ordering", "modality": "Geo Coordinate"},
    "Object_Development_Comparison_HBB_Box.json":
        {"level": "L3", "abbr": "OCO", "name": "Object Construction Ordering", "modality": "HBB Box"},
    "Cross_View_Object_Development_Comparison_Coordinate.json":
        {"level": "L3", "abbr": "CSOCO", "name": "Cross-Sequence Object Construction Ordering", "modality": "Geo Coordinate"},
    "Cross_View_Object_Development_Comparison_HBB_Box.json":
        {"level": "L3", "abbr": "CSOCO", "name": "Cross-Sequence Object Construction Ordering", "modality": "HBB Box"},
    "Region_Comparison_HBB_Box.json":
        {"level": "L3", "abbr": "RDC", "name": "Region Development Comparison", "modality": "HBB Box"},
    "Change_Speed_Substantial.json":
        {"level": "L3", "abbr": "CCME", "name": "Class-Level Change Magnitude Estimation", "modality": "Image"},
}


# Level code -> competency, for lookups by "L0".."L3"
LEVEL_BY_CODE = {v["level"]: v for v in CATEGORY_TO_LEVEL.values()}


def describe_task(task_file: str) -> dict:
    """
    Return the paper taxonomy of a benchmark file.

    Adds the answer format derived from the task lists above, so that a single
    call yields everything needed to identify a task in the paper:
    level, abbreviation, full sub-task name, localization modality, and format.
    """
    info = dict(TASK_TAXONOMY.get(task_file, {}))
    if not info:
        return info

    if task_file in ORDERED_SEQUENCE_TASKS:
        info["format"] = "Ordered Sequence"
    elif task_file in MULTIPLE_CHOICE_TASKS:
        info["format"] = "Multiple Choice"
    else:
        info["format"] = "Single Choice"

    info["competency"] = LEVEL_BY_CODE[info["level"]]["competency"]
    return info

# ============================================================================
# Evaluation Settings
# ============================================================================

# Batch size for inference (set to 1 for safety with large models)
BATCH_SIZE = 1

# Whether to save detailed predictions
SAVE_PREDICTIONS = True

# Progress update frequency (print every N samples)
PROGRESS_UPDATE_FREQ = 10

# Random seed for reproducibility
RANDOM_SEED = 42
