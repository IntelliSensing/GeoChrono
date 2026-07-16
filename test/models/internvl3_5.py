# InternVL3.5 model implementation for Remote Sensing Temporal Analysis Benchmark

import torch
from typing import List, Dict, Any, Optional
import os
import sys

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from .base_model import BaseModel
from data_loader import Sample, CrossRegionSample


class InternVL3_5Model(BaseModel):
    """InternVL3.5 model implementation."""

    def __init__(self, model_name: str, config: Dict[str, Any]):
        super().__init__(model_name, config)
        self.dtype = self._get_dtype(config.get("dtype", "bfloat16"))
        self.attn_implementation = config.get("attn_implementation", "flash_attention_2")
        self.device_map = config.get("device_map", "auto")
        self.max_new_tokens = config.get("max_new_tokens", 128)
        self.model_path = config.get("model_path")

    def _get_dtype(self, dtype_str: str) -> torch.dtype:
        """Convert dtype string to torch dtype."""
        dtype_map = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }
        return dtype_map.get(dtype_str, torch.bfloat16)

    def load(self) -> None:
        """Load the InternVL3.5 model and processor."""
        from transformers import AutoProcessor, AutoModelForImageTextToText

        print(f"Loading model from {self.model_path}...")

        self.model = AutoModelForImageTextToText.from_pretrained(
            self.model_path,
            device_map=self.device_map,
            torch_dtype=self.dtype,
            attn_implementation=self.attn_implementation,
        )
        self.model.eval()

        self.processor = AutoProcessor.from_pretrained(self.model_path)

        print(f"Model loaded successfully!")

    def _build_interleaved_content_single_region(self, sample: Sample) -> List[Dict]:
        """
        Build interleaved image-text content for single-region samples.

        Format:
            2005: [IMAGE]
            2012: [IMAGE]
            ...
            [Question]
            Choose from: [Options]
        """
        content = []

        # Interleave year labels and images
        for i, (img_path, ts) in enumerate(zip(sample.image_paths, sample.time_stamps)):
            year = ts[:4]  # Extract year from timestamp

            # Add year label (with newline prefix except for the first one)
            if i == 0:
                content.append({"type": "text", "text": f"{year}:"})
            else:
                content.append({"type": "text", "text": f"\n{year}:"})

            # Add image
            content.append({"type": "image", "url": img_path})

        # Add question and options at the end
        content.append({
            "type": "text",
            "text": f"\n\n{sample.question}\nChoose from: {sample.options_str}"
        })

        return content

    def _build_interleaved_content_cross_region(self, sample: CrossRegionSample) -> List[Dict]:
        """
        Build interleaved image-text content for cross-region samples.

        Format:
            Region#1:
            2006: [IMAGE]
            2010: [IMAGE]
            ...

            Region#2:
            2008: [IMAGE]
            2009: [IMAGE]
            ...

            [Question]
            Choose from: [Options]
        """
        content = []

        # Region#1 header and images
        content.append({"type": "text", "text": "Region#1:"})

        for img_path, ts in zip(sample.image_paths_1, sample.time_stamps_1):
            year = ts[:4]
            content.append({"type": "text", "text": f"\n{year}:"})
            content.append({"type": "image", "url": img_path})

        # Region#2 header and images
        content.append({"type": "text", "text": "\n\nRegion#2:"})

        for img_path, ts in zip(sample.image_paths_2, sample.time_stamps_2):
            year = ts[:4]
            content.append({"type": "text", "text": f"\n{year}:"})
            content.append({"type": "image", "url": img_path})

        # Add question and options at the end
        content.append({
            "type": "text",
            "text": f"\n\n{sample.question}\nChoose from: {sample.options_str}"
        })

        return content

    def _build_messages(self, sample: Sample) -> List[Dict]:
        """
        Build messages for the model with interleaved image-text content.

        Args:
            sample: The evaluation sample

        Returns:
            List of message dictionaries
        """
        # Build interleaved content based on sample type
        if sample.is_cross_region and isinstance(sample, CrossRegionSample):
            content = self._build_interleaved_content_cross_region(sample)
        else:
            content = self._build_interleaved_content_single_region(sample)

        messages = [
            {
                "role": "system",
                "content": [{"type": "text", "text": sample.system_prompt}],
            },
            {
                "role": "user",
                "content": content,
            }
        ]

        return messages

    def generate(
        self,
        sample: Sample,
        max_new_tokens: Optional[int] = None
    ) -> str:
        """
        Generate a response for a single sample.

        Args:
            sample: The evaluation sample
            max_new_tokens: Maximum number of new tokens to generate

        Returns:
            Generated text response
        """
        if self.model is None or self.processor is None:
            raise RuntimeError("Model not loaded. Call load() first.")

        if max_new_tokens is None:
            max_new_tokens = self.max_new_tokens

        # Build messages
        messages = self._build_messages(sample)

        # InternVL processor.apply_chat_template accepts batch format (list of conversations)
        inputs = self.processor.apply_chat_template(
            [messages],  # batch of 1
            padding=True,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self.model.device, dtype=self.dtype)

        # Generate
        with torch.no_grad():
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,  # Greedy decoding for reproducibility
            )

        # Trim input tokens, keep only generated part
        generated_ids_trimmed = [
            out_ids[len(in_ids):]
            for in_ids, out_ids in zip(inputs["input_ids"], generated_ids)
        ]

        output_text = self.processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )

        return output_text[0] if output_text else ""
