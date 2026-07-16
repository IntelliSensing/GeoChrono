# Models package for Remote Sensing Temporal Analysis Benchmark

from .base_model import BaseModel
from .qwen3vl import Qwen3VLModel
from .internvl3_5 import InternVL3_5Model
from .earthdial import EarthDialModel

__all__ = ["BaseModel", "Qwen3VLModel", "InternVL3_5Model", "EarthDialModel"]


def get_model(model_name: str, model_config: dict) -> BaseModel:
    """
    Factory function to get a model instance.

    Args:
        model_name: Name of the model
        model_config: Configuration dictionary for the model

    Returns:
        Model instance
    """
    model_class = model_config.get("model_class", "")

    if model_class == "Qwen3VL":
        return Qwen3VLModel(model_name, model_config)
    elif model_class == "InternVL3_5":
        return InternVL3_5Model(model_name, model_config)
    elif model_class == "EarthDial":
        return EarthDialModel(model_name, model_config)
    else:
        raise ValueError(f"Unknown model class: {model_class}")
