"""
OTTC + C2F augmented Qwen3VL model for inference.

Inherits Qwen3VLModel from test/models/qwen3vl.py and overrides load() to:
  1. Load base Qwen3VL
  2. Merge LoRA adapter lineage (if present) before OTTC injection
  3. Inject OTTC + optional C2F via monkey-patch
  4. Load trained OTTC and C2F weights
  5. Set eval mode

C2F does not require a separate coarse processor or dual-resolution pipeline.
The ViT runs once on full fine images; C2F compresses tokens post-ViT.
For C2F inference, generate() uses manual prefill + autoregressive decode to
maintain consistency with the trimmed sequence.
"""

import json
import os
import sys
import torch
from typing import Dict, Any, Optional, List

# Add test/ directory to path for imports (data_loader, config, etc.)
test_dir = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "test",
)
sys.path.insert(0, test_dir)

# Add project root for ottc imports
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, project_root)

# Add coarse-to-fine root
ottc_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ottc_root)

from models.qwen3vl import Qwen3VLModel
from ottc_wrapper import inject_ottc
from c2f_module import C2FModule
from warmstart_utils import merge_lora_adapters, resolve_lora_adapter_chain


class OTTCQwen3VLModel(Qwen3VLModel):
    """
    Qwen3VL with OTTC + optional C2F injection for inference.

    Config keys (in addition to Qwen3VLModel config):
        - lora_adapter_path (str, optional): Path to the current LoRA adapter directory.
          If warmstart_lineage.json is present, parent LoRA adapters are merged first.
        - ottc_weights_path (str, optional): Path to trained ottc_weights.pt.
          If omitted, the loader will try to find it beside lora_adapter_path.
        - ottc_config_path (str, optional): Path to ottc_config.json.
        - ottc_num_heads (int, default 8): OTTC attention heads.
        - ottc_num_layers (int, default 1): OTTC layers.
        - c2f_weights_path (str, optional): Path to c2f_weights.pt.
        - c2f_config_path (str, optional): Path to c2f_config.json.
    """

    def load(self) -> None:
        """
        Load model with LoRA lineage merge + OTTC + C2F injection.

        Order: Load base -> Merge LoRA chain -> Inject OTTC+C2F -> Load weights -> eval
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

        # --- Stage 2: Merge LoRA adapter lineage (if present) ---
        lora_path = self.config.get("lora_adapter_path", None)
        if lora_path:
            lora_chain = resolve_lora_adapter_chain(lora_path)
            if not lora_chain:
                raise FileNotFoundError(
                    f"No LoRA adapters found in lineage rooted at {lora_path}"
                )
            print(f"Merging LoRA lineage from {lora_path}...")
            for idx, path in enumerate(lora_chain, start=1):
                print(f"  [{idx}] {path}")
            base_model = merge_lora_adapters(base_model, lora_chain)
            print("LoRA lineage merged and unloaded.")

        self.model = base_model

        # --- Stage 3: Build C2F module (if config provided) ---
        c2f_module = None
        c2f_config = self._load_c2f_config()
        if c2f_config is not None:
            c2f_module = C2FModule(
                d_model=c2f_config["d_model"],
                num_heads=c2f_config.get("num_heads", 8),
                topk=c2f_config.get("topk", 16),
                block_size=c2f_config.get("block_size", 2),
                temperature_init=c2f_config.get("temperature_init", 5.0),
                temperature_min=c2f_config.get("temperature_min", 0.5),
                dropout=c2f_config.get("dropout", 0.0),
                use_temporal_fusion=c2f_config.get("use_temporal_fusion", False),
                temporal_fusion_hidden=c2f_config.get("temporal_fusion_hidden", 16),
                use_variance_only=c2f_config.get("use_variance_only", False),
                use_coarse_proj=c2f_config.get("use_coarse_proj", True),
                use_spatial_conv=c2f_config.get("use_spatial_conv", False),
                spatial_conv_kernel=c2f_config.get("spatial_conv_kernel", 3),
            )
            print(f"C2F module created: {c2f_config}")

        # --- Stage 4: Inject OTTC + C2F ---
        ottc_config = self._load_ottc_config()
        inject_ottc(self.model, ottc_config, c2f_module=c2f_module)
        print(f"OTTC injected: {ottc_config}")

        # --- Stage 5: Load OTTC weights ---
        ottc_weights_path = self.config.get("ottc_weights_path", None)
        if ottc_weights_path is None:
            ottc_weights_path = self._artifact_path("ottc_weights.pt")
        if ottc_weights_path:
            print(f"Loading OTTC weights from {ottc_weights_path}...")
            ottc_state = torch.load(ottc_weights_path, map_location="cpu")
            self.model.ottc.load_state_dict(ottc_state)
            device = next(self.model.parameters()).device
            self.model.ottc.to(device=device, dtype=self.dtype)
            print("OTTC weights loaded.")
        else:
            print("WARNING: No ottc_weights_path provided. OTTC uses random init.")

        # --- Stage 6: Load C2F weights ---
        c2f_weights_path = self.config.get("c2f_weights_path", None)
        if c2f_weights_path is None:
            c2f_weights_path = self._artifact_path("c2f_weights.pt")
        if c2f_weights_path and hasattr(self.model, 'c2f'):
            print(f"Loading C2F weights from {c2f_weights_path}...")
            c2f_state = torch.load(c2f_weights_path, map_location="cpu")
            self.model.c2f.load_state_dict(c2f_state, strict=True)
            device = next(self.model.parameters()).device
            self.model.c2f.to(device=device, dtype=self.dtype)
            print("C2F weights loaded.")

        # --- Stage 7: Eval mode ---
        self.model.eval()

        # Load processor
        self.processor = AutoProcessor.from_pretrained(self.model_path)

        print("OTTC model loaded successfully!")

    def generate(
        self,
        sample,
        max_new_tokens: Optional[int] = None,
    ) -> str:
        """
        Generate with optional C2F post-ViT compression.

        For C2F: uses manual prefill + autoregressive decode loop so that
        the C2F-trimmed sequence is fully consistent with training (same
        token layout, same mRoPE positions, same compute savings).

        For non-C2F: falls back to standard model.generate().
        """
        from data_loader import Sample, CrossRegionSample

        if self.model is None or self.processor is None:
            raise RuntimeError("Model not loaded. Call load() first.")

        if max_new_tokens is None:
            max_new_tokens = self.max_new_tokens

        # Build messages
        messages = self._build_messages(sample)

        # Process with fine processor
        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt"
        )

        # Move inputs to model device
        inputs = {
            k: v.to(self.model.device) if hasattr(v, 'to') else v
            for k, v in inputs.items()
        }

        # Inject image_groups for OTTC cross-region handling
        if hasattr(self.model, 'ottc') and sample.is_cross_region and isinstance(sample, CrossRegionSample):
            self.model._pending_image_groups = [
                len(sample.image_paths_1), len(sample.image_paths_2)
            ]
        elif hasattr(self.model, 'ottc'):
            self.model._pending_image_groups = None

        # Build generation kwargs
        gen_kwargs = {"max_new_tokens": max_new_tokens}
        if self.is_thinking and self.generation_params:
            gen_kwargs.update(self.generation_params)
        else:
            gen_kwargs["do_sample"] = False

        # Determine if C2F is active
        has_c2f = (
            hasattr(self.model, 'c2f')
            and self.model.c2f is not None
            and "pixel_values" in inputs
            and inputs["pixel_values"] is not None
        )

        if has_c2f:
            text = self._generate_c2f(inputs, gen_kwargs)
        else:
            text = self._generate_standard(inputs, gen_kwargs)

        # For Thinking models, extract final answer
        if self.is_thinking:
            if "</think>" in text:
                text = text.split("</think>")[-1].strip()
            elif "<think>" in text:
                text = ""

        return text

    def _generate_standard(self, inputs: dict, gen_kwargs: dict) -> str:
        """Standard generation using model.generate() (non-C2F path)."""
        with torch.no_grad():
            generated_ids = self.model.generate(**inputs, **gen_kwargs)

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

    def _generate_c2f(self, inputs: dict, gen_kwargs: dict) -> str:
        """
        C2F generation: manual prefill + autoregressive decode.

        No coarse processor needed -- ViT runs on full fine images inside
        _patched_forward, and C2F compresses tokens post-ViT. The manual
        prefill ensures the trimmed KV cache is fully consistent with training.
        """
        device = self.model.device

        max_new_tokens = gen_kwargs.get("max_new_tokens", self.max_new_tokens)
        do_sample = gen_kwargs.get("do_sample", False)
        temperature = gen_kwargs.get("temperature", 1.0)
        top_p = gen_kwargs.get("top_p", 1.0)
        top_k_val = gen_kwargs.get("top_k", 0)

        # Collect EOS token IDs for stopping
        eos_ids = set()
        eos_token_id = self.processor.tokenizer.eos_token_id
        if isinstance(eos_token_id, list):
            eos_ids.update(eos_token_id)
        elif eos_token_id is not None:
            eos_ids.add(eos_token_id)
        # Also stop on <|im_end|> (Qwen chat format)
        im_end_id = self.processor.tokenizer.convert_tokens_to_ids('<|im_end|>')
        if isinstance(im_end_id, int) and im_end_id != self.processor.tokenizer.unk_token_id:
            eos_ids.add(im_end_id)

        with torch.no_grad():
            # --- Prefill: ViT + C2F compression + OTTC + trim happens inside _patched_forward ---
            prefill_out = self.model(
                **inputs,
                use_cache=True,
                return_dict=True,
            )

            past_kv = prefill_out.past_key_values
            next_logits = prefill_out.logits[:, -1, :]  # [1, V]

            # --- Autoregressive decode loop ---
            generated_tokens = []

            for _ in range(max_new_tokens):
                next_token = self._sample_token(
                    next_logits, do_sample, temperature, top_p, top_k_val
                )
                generated_tokens.append(next_token)

                if next_token.item() in eos_ids:
                    break

                # Decode step: 1 token input + KV cache
                kv_len = past_kv.get_seq_length()
                cache_position = torch.arange(
                    kv_len, kv_len + 1, device=device
                )

                decode_out = self.model(
                    input_ids=next_token,
                    past_key_values=past_kv,
                    cache_position=cache_position,
                    use_cache=True,
                    return_dict=True,
                )

                past_kv = decode_out.past_key_values
                next_logits = decode_out.logits[:, -1, :]

        # Decode generated tokens to text
        if generated_tokens:
            generated_ids = torch.cat(generated_tokens, dim=-1)  # [1, num_tokens]
            text = self.processor.batch_decode(
                generated_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )[0]
        else:
            text = ""

        return text

    @staticmethod
    def _sample_token(
        logits: torch.Tensor,
        do_sample: bool,
        temperature: float,
        top_p: float,
        top_k: int,
    ) -> torch.Tensor:
        """
        Sample a single token from logits.

        Args:
            logits: [1, V] unnormalized logits.
            do_sample: Whether to use sampling (True) or greedy (False).
            temperature: Sampling temperature.
            top_p: Nucleus sampling threshold.
            top_k: Top-K sampling (0 = disabled).

        Returns:
            [1, 1] token ID tensor.
        """
        if not do_sample:
            return logits.argmax(dim=-1, keepdim=True)

        # Temperature scaling
        logits = logits / max(temperature, 1e-7)

        # Top-K filtering
        if top_k > 0:
            topk_vals = torch.topk(logits, min(top_k, logits.size(-1)))[0]
            logits[logits < topk_vals[..., -1:]] = float('-inf')

        # Top-P (nucleus) filtering
        if top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(logits, descending=True)
            cumulative_probs = torch.cumsum(
                torch.softmax(sorted_logits, dim=-1), dim=-1
            )
            sorted_mask = cumulative_probs > top_p
            sorted_mask[..., 1:] = sorted_mask[..., :-1].clone()
            sorted_mask[..., 0] = False
            indices_to_remove = sorted_mask.scatter(
                1, sorted_indices, sorted_mask
            )
            logits[indices_to_remove] = float('-inf')

        probs = torch.softmax(logits, dim=-1)
        return torch.multinomial(probs, num_samples=1)

    def _resolve_artifact_dir(self) -> Optional[str]:
        """Infer the artifact directory from config paths."""
        for key in (
            "lora_adapter_path",
            "ottc_weights_path",
            "c2f_weights_path",
            "ottc_config_path",
            "c2f_config_path",
        ):
            value = self.config.get(key, None)
            if not value:
                continue
            candidate = value if os.path.isdir(value) else os.path.dirname(value)
            if candidate and os.path.isdir(candidate):
                return candidate
        return None

    def _artifact_path(self, filename: str) -> Optional[str]:
        artifact_dir = self._resolve_artifact_dir()
        if artifact_dir is None:
            return None
        path = os.path.join(artifact_dir, filename)
        return path if os.path.exists(path) else None

    def _load_ottc_config(self) -> dict:
        """Load OTTC config from file or construct from model config + arguments."""
        config_path = self.config.get("ottc_config_path", None)
        if config_path is None:
            config_path = self._artifact_path("ottc_config.json")
        if config_path and os.path.exists(config_path):
            with open(config_path, "r") as f:
                return json.load(f)

        d_model = self.model.config.text_config.hidden_size
        return {
            "d_model": d_model,
            "num_heads": self.config.get("ottc_num_heads", 8),
            "num_layers": self.config.get("ottc_num_layers", 1),
            "dropout": 0.0,
            "use_gate": self.config.get("ottc_use_gate", True),
            "spatial_kernel_size": self.config.get("ottc_spatial_kernel_size", 3),
        }

    def _load_c2f_config(self) -> Optional[dict]:
        """Load C2F config from file. Returns None if no C2F config."""
        config_path = self.config.get("c2f_config_path", None)
        if config_path is None:
            config_path = self._artifact_path("c2f_config.json")
        if config_path and os.path.exists(config_path):
            with open(config_path, "r") as f:
                cfg = json.load(f)
            # Ensure new keys have defaults for old checkpoints
            cfg.setdefault("block_size", 2)
            cfg.setdefault("use_temporal_fusion", False)
            cfg.setdefault("temporal_fusion_hidden", 16)
            cfg.setdefault("use_variance_only", False)
            cfg.setdefault("use_coarse_proj", True)
            cfg.setdefault("use_spatial_conv", False)
            cfg.setdefault("spatial_conv_kernel", 3)
            return cfg

        # Also check if c2f_weights_path is provided (implies C2F was used)
        c2f_weights_path = self.config.get("c2f_weights_path", None)
        if c2f_weights_path is None:
            c2f_weights_path = self._artifact_path("c2f_weights.pt")
        if c2f_weights_path:
            # Construct default C2F config from model dimensions
            d_model = self.model.config.text_config.hidden_size
            return {
                "d_model": d_model,
                "num_heads": self.config.get("c2f_num_heads", 8),
                "topk": self.config.get("c2f_topk", 16),
                "block_size": self.config.get("c2f_block_size", 2),
                "temperature_init": 5.0,
                "temperature_min": 0.5,
                "dropout": 0.0,
                "use_temporal_fusion": False,
                "temporal_fusion_hidden": 16,
                "use_variance_only": False,
                "use_coarse_proj": True,
                "use_spatial_conv": False,
                "spatial_conv_kernel": 3,
            }

        return None
