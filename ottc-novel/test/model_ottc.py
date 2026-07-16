"""
OTTC-augmented Qwen3VL model for inference.

Inherits Qwen3VLModel from test/models/qwen3vl.py and overrides load() to:
  1. Load base Qwen3VL
  2. Merge LoRA adapter (if present) — MUST happen before OTTC injection
  3. Inject OTTC via monkey-patch
  4. Load trained OTTC weights
  5. Set eval mode
"""

import json
import os
import sys
import torch
from typing import Dict, Any

# Add test/ directory to path for imports (data_loader, config, etc.)
test_dir = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "test",
)
sys.path.insert(0, test_dir)

# Add project root for ottc imports
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, project_root)

# Add ottc-novel root
ottc_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ottc_root)

from models.qwen3vl import Qwen3VLModel
from ottc_wrapper import inject_ottc


class OTTCQwen3VLModel(Qwen3VLModel):
    """
    Qwen3VL with OTTC injection for inference.

    Config keys (in addition to Qwen3VLModel config):
        - lora_adapter_path (str, optional): Path to LoRA adapter directory.
        - ottc_weights_path (str, required): Path to trained ottc_weights.pt.
        - ottc_config_path (str, optional): Path to ottc_config.json.
          If not provided, uses default OTTC config derived from model dimensions.
        - ottc_num_heads (int, default 8): OTTC attention heads (used if no config file).
        - ottc_num_layers (int, default 1): OTTC layers (used if no config file).
    """

    def __init__(self, model_name: str, config: Dict[str, Any]):
        super().__init__(model_name, config)

    def load(self) -> None:
        """
        Load model with LoRA merge + OTTC injection.

        Order: Load base → Merge LoRA → Inject OTTC → Load OTTC weights → eval
        """
        from transformers import AutoProcessor

        print(f"Loading OTTC model from {self.model_path}...")
        print(f"Model type: {'MoE' if self.is_moe else 'Standard'}")

        # --- Stage 1: Load base model ---
        if self.is_moe:
            from transformers import Qwen3VLMoeForConditionalGeneration as ModelClass
        else:
            from transformers import Qwen3VLForConditionalGeneration as ModelClass

        base_model = ModelClass.from_pretrained(
            self.model_path,
            torch_dtype=self.dtype,
            attn_implementation=self.attn_implementation,
            device_map=self.device_map,
        )

        # --- Stage 2: Merge LoRA adapter (if present) ---
        lora_path = self.config.get("lora_adapter_path", None)
        if lora_path:
            print(f"Merging LoRA adapter from {lora_path}...")
            from peft import PeftModel

            base_model = PeftModel.from_pretrained(base_model, lora_path)
            base_model = base_model.merge_and_unload()
            print("LoRA merged and unloaded.")

        self.model = base_model

        # --- Stage 3: Inject OTTC ---
        ottc_config = self._load_ottc_config()
        inject_ottc(self.model, ottc_config)
        print(f"OTTC injected: {ottc_config}")

        # --- Stage 4: Load OTTC weights ---
        ottc_weights_path = self.config.get("ottc_weights_path", None)
        if ottc_weights_path:
            print(f"Loading OTTC weights from {ottc_weights_path}...")
            ottc_state = torch.load(ottc_weights_path, map_location="cpu")
            self.model.ottc.load_state_dict(ottc_state)
            # Move OTTC to model device
            device = next(self.model.parameters()).device
            self.model.ottc.to(device=device, dtype=self.dtype)
            print("OTTC weights loaded.")
        else:
            print("WARNING: No ottc_weights_path provided. OTTC uses random init.")

        # --- Stage 5: Eval mode ---
        self.model.eval()

        # Load processor
        self.processor = AutoProcessor.from_pretrained(self.model_path)
        print("OTTC model loaded successfully!")

    def _load_ottc_config(self) -> dict:
        """Load OTTC config from file or construct from model config + arguments."""
        config_path = self.config.get("ottc_config_path", None)
        if config_path and os.path.exists(config_path):
            with open(config_path, "r") as f:
                return json.load(f)

        # Construct from model dimensions and config overrides
        d_model = self.model.config.text_config.hidden_size
        return {
            "d_model": d_model,
            "num_heads": self.config.get("ottc_num_heads", 8),
            "num_layers": self.config.get("ottc_num_layers", 1),
            "dropout": 0.0,
            "use_gate": self.config.get("ottc_use_gate", True),
        }
