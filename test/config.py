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
