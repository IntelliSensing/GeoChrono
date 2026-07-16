# Qwen3-VL model implementation for Remote Sensing Temporal Analysis Benchmark

import torch
from typing import List, Dict, Any, Optional
import os
import sys

from PIL import Image

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from .base_model import BaseModel
from data_loader import Sample, CrossRegionSample


class Qwen3VLModel(BaseModel):
    """Qwen3-VL model implementation (supports both standard and MoE variants)."""

    def __init__(self, model_name: str, config: Dict[str, Any]):
        super().__init__(model_name, config)
        self.dtype = self._get_dtype(config.get("dtype", "bfloat16"))
        self.attn_implementation = config.get("attn_implementation", "flash_attention_2")
        self.device_map = config.get("device_map", "auto")
        self.max_new_tokens = config.get("max_new_tokens", 128)
        self.model_path = config.get("model_path")
        # All benchmark images are fed at a fixed 1024x1024 resolution
        self.image_size = config.get("image_size", 1024)
        # For MoE models like 30B-A3B, use Qwen3VLMoeForConditionalGeneration
        self.is_moe = config.get("is_moe", "A3B" in str(self.model_path) or "moe" in str(self.model_path).lower())
        # For Thinking models, use sampling decoding and post-process to extract final answer
        self.is_thinking = config.get("is_thinking", False)
        self.generation_params = config.get("generation_params", {})

    def _get_dtype(self, dtype_str: str) -> torch.dtype:
        """Convert dtype string to torch dtype."""
        dtype_map = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }
        return dtype_map.get(dtype_str, torch.bfloat16)

    def load(self) -> None:
        """Load the Qwen3-VL model and processor."""
        from transformers import AutoProcessor

        print(f"Loading model from {self.model_path}...")
        print(f"Model type: {'MoE' if self.is_moe else 'Standard'}")

        # Import appropriate model class based on model type
        if self.is_moe:
            from transformers import Qwen3VLMoeForConditionalGeneration as ModelClass
        else:
            from transformers import Qwen3VLForConditionalGeneration as ModelClass

        # Load model
        self.model = ModelClass.from_pretrained(
            self.model_path,
            torch_dtype=self.dtype,
            attn_implementation=self.attn_implementation,
            device_map=self.device_map,
        )
        self.model.eval()

        # Load processor
        self.processor = AutoProcessor.from_pretrained(self.model_path)

        print(f"Model loaded successfully!")

    def _load_and_resize_image(self, img_path: str) -> Image.Image:
        """Load an image, convert to RGB, and resize to the target input size."""
        img = Image.open(img_path)
        if img.mode != "RGB":
            img = img.convert("RGB")
        if img.size != (self.image_size, self.image_size):
            img = img.resize((self.image_size, self.image_size), Image.LANCZOS)
        return img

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
            content.append({"type": "image", "image": self._load_and_resize_image(img_path)})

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
            content.append({"type": "image", "image": self._load_and_resize_image(img_path)})

        # Region#2 header and images
        content.append({"type": "text", "text": "\n\nRegion#2:"})

        for img_path, ts in zip(sample.image_paths_2, sample.time_stamps_2):
            year = ts[:4]
            content.append({"type": "text", "text": f"\n{year}:"})
            content.append({"type": "image", "image": self._load_and_resize_image(img_path)})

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

        # Build messages
        # Note: For Qwen3VL, system message content should also be in list format
        # to be compatible with apply_chat_template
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

        # Process with the processor
        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt"
        )

        # Move inputs to model device
        inputs = {k: v.to(self.model.device) if hasattr(v, 'to') else v for k, v in inputs.items()}

        # Build generation kwargs
        gen_kwargs = {"max_new_tokens": max_new_tokens}
        if self.is_thinking and self.generation_params:
            gen_kwargs.update(self.generation_params)
        else:
            gen_kwargs["do_sample"] = False  # Greedy decoding for reproducibility

        # Generate
        with torch.no_grad():
            generated_ids = self.model.generate(**inputs, **gen_kwargs)

        # Decode output (trim the input tokens)
        generated_ids_trimmed = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs["input_ids"], generated_ids)
        ]

        output_text = self.processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False
        )

        text = output_text[0] if output_text else ""

        # For Thinking models, extract final answer after </think> tag
        if self.is_thinking:
            if "</think>" in text:
                text = text.split("</think>")[-1].strip()
            elif "<think>" in text:
                # Thinking was truncated before </think>, discard partial thinking
                text = ""

        return text

    def batch_generate(
        self,
        samples: List[Sample],
        max_new_tokens: Optional[int] = None
    ) -> List[str]:
        """
        Generate responses for a batch of samples.

        Note: Due to variable image counts, we process one by one.
        Override if batch processing is supported.

        Args:
            samples: List of evaluation samples
            max_new_tokens: Maximum number of new tokens to generate

        Returns:
            List of generated text responses
        """
        results = []
        for sample in samples:
            result = self.generate(sample, max_new_tokens)
            results.append(result)
        return results


def visualize_message_structure(sample: Sample) -> str:
    """
    Helper function to visualize the message structure for debugging.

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
