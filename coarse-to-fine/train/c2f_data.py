"""
Dual-resolution data pipeline for Coarse-to-Fine training.

Extends the base data pipeline to produce both fine (standard) and coarse
(low-resolution) pixel_values for each image. The coarse version is processed
by a deep-copied processor with reduced max_pixels.

Classes:
  - C2FLazySupervisedDataset: Adds pixel_values_coarse + image_grid_thw_coarse.
  - C2FFlattenedDataCollator: Extends collator to handle coarse data fields.

Functions:
  - make_c2f_data_module: Factory for C2F dataset + collator.
"""

import copy
import sys
from pathlib import Path
from typing import Dict, Sequence

import torch
import transformers

# Add project root for imports
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from qwenvl.data.data_processor import (
    LazySupervisedDataset,
    FlattenedDataCollatorForSupervisedDataset,
    DataCollatorForSupervisedDataset,
    preprocess_qwen_visual,
)


class C2FLazySupervisedDataset(LazySupervisedDataset):
    """
    Dataset that produces both fine and coarse pixel_values per image.

    Strategy:
      - Base class _get_item processes with fine (standard) resolution.
      - Additionally processes the same images with a coarse processor
        (lower max_pixels) to get coarse pixel_values and grid_thw.

    Args:
        processor: Fine-resolution processor (standard).
        data_args: Data arguments.
        coarse_max_pixels: Maximum pixels for coarse processing (default 50176 = 8*28*28).
        coarse_min_pixels: Minimum pixels for coarse processing (default 784 = 1*28*28).
    """

    def __init__(
        self,
        processor,
        data_args,
        coarse_max_pixels: int = 50176,
        coarse_min_pixels: int = 784,
    ):
        super().__init__(processor, data_args)

        # Create a coarse processor with reduced resolution
        self.coarse_processor = copy.deepcopy(processor)
        ip = self.coarse_processor.image_processor
        if hasattr(ip, "max_pixels"):
            ip.max_pixels = coarse_max_pixels
        if hasattr(ip, "min_pixels"):
            ip.min_pixels = coarse_min_pixels
        if hasattr(ip, "size") and isinstance(ip.size, dict):
            ip.size["shortest_edge"] = coarse_min_pixels
            ip.size["longest_edge"] = coarse_max_pixels

    def _get_item(self, sources) -> Dict[str, torch.Tensor]:
        """
        Process item at both fine and coarse resolutions.

        Returns the standard data_dict from the base class, augmented with:
          - pixel_values_coarse: Coarse pixel patches.
          - image_grid_thw_coarse: Coarse grid_thw.
        """
        # Fine resolution (standard processing)
        data_dict = super()._get_item(sources)

        # Only process coarse if there are images
        if "pixel_values" not in data_dict or data_dict["pixel_values"] is None:
            return data_dict

        # Coarse resolution processing of the same images
        try:
            coarse_result = preprocess_qwen_visual(
                sources,
                self.coarse_processor,
                model_type=self.model_type_str,
            )

            if "pixel_values" in coarse_result and coarse_result["pixel_values"] is not None:
                data_dict["pixel_values_coarse"] = coarse_result["pixel_values"]
                if "image_grid_thw" in coarse_result:
                    data_dict["image_grid_thw_coarse"] = coarse_result["image_grid_thw"]
        except Exception:
            # If coarse processing fails (e.g., image too small), skip C2F for this sample
            pass

        return data_dict


class C2FFlattenedDataCollator(FlattenedDataCollatorForSupervisedDataset):
    """
    Extends the flattened data collator to additionally concatenate
    pixel_values_coarse and image_grid_thw_coarse across instances.
    """

    def __call__(self, instances: Sequence[Dict]) -> Dict[str, torch.Tensor]:
        # Get base collated batch
        batch = super().__call__(instances)

        # Concatenate coarse pixel_values
        coarse_images = [
            instance["pixel_values_coarse"]
            for instance in instances
            if "pixel_values_coarse" in instance
        ]
        if len(coarse_images) > 0:
            batch["pixel_values_coarse"] = torch.cat(coarse_images, dim=0)
            coarse_thw = [
                instance["image_grid_thw_coarse"]
                for instance in instances
                if "image_grid_thw_coarse" in instance
            ]
            if coarse_thw:
                batch["image_grid_thw_coarse"] = torch.cat(coarse_thw, dim=0)
            else:
                batch["pixel_values_coarse"] = None
                batch["image_grid_thw_coarse"] = None
        else:
            batch["pixel_values_coarse"] = None
            batch["image_grid_thw_coarse"] = None

        return batch


class C2FDataCollator(DataCollatorForSupervisedDataset):
    """
    Non-flattened data collator extended with coarse data support.
    Used when data_flatten=False and data_packing=False.
    """

    def __call__(self, instances: Sequence[Dict]) -> Dict[str, torch.Tensor]:
        batch = super().__call__(instances)

        coarse_images = [
            instance["pixel_values_coarse"]
            for instance in instances
            if "pixel_values_coarse" in instance
        ]
        if len(coarse_images) > 0:
            batch["pixel_values_coarse"] = torch.cat(coarse_images, dim=0)
            coarse_thw = [
                instance["image_grid_thw_coarse"]
                for instance in instances
                if "image_grid_thw_coarse" in instance
            ]
            if coarse_thw:
                batch["image_grid_thw_coarse"] = torch.cat(coarse_thw, dim=0)
            else:
                batch["pixel_values_coarse"] = None
                batch["image_grid_thw_coarse"] = None
        else:
            batch["pixel_values_coarse"] = None
            batch["image_grid_thw_coarse"] = None

        return batch


def make_c2f_data_module(
    processor,
    data_args,
    training_args=None,
    coarse_max_pixels: int = 50176,
    coarse_min_pixels: int = 784,
) -> Dict:
    """
    Create C2F dataset and collator for supervised fine-tuning.

    Args:
        processor: Fine-resolution processor.
        data_args: Data arguments.
        training_args: Training arguments.
        coarse_max_pixels: Max pixels for coarse processing.
        coarse_min_pixels: Min pixels for coarse processing.

    Returns:
        Dict with train_dataset, eval_dataset, and data_collator.
    """
    train_dataset = C2FLazySupervisedDataset(
        processor,
        data_args=data_args,
        coarse_max_pixels=coarse_max_pixels,
        coarse_min_pixels=coarse_min_pixels,
    )

    if data_args.data_flatten or data_args.data_packing:
        data_collator = C2FFlattenedDataCollator(processor.tokenizer)
    else:
        data_collator = C2FDataCollator(processor.tokenizer)

    return dict(
        train_dataset=train_dataset,
        eval_dataset=None,
        data_collator=data_collator,
    )
