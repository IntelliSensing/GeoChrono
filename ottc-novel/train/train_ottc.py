"""
Training entry point for OTTC-augmented Qwen3VL.

Single-stage training: LoRA + OTTC from step 0.
Zero-initialized gates ensure OTTC starts as identity, so LoRA can boot normally.

Save strategy:
  LoRA adapter + ottc_weights.pt + ottc_config.json

Inference load order:
  Load base → Merge LoRA → inject_ottc → load ottc_weights.pt → eval
"""

import json
import os
import logging
import pathlib
import sys
from pathlib import Path

import torch
import transformers
from transformers import AutoProcessor, Trainer, TrainerCallback

# Project root for imports (repository root)
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

# OTTC root for imports (ottc-novel/) — must be added before OTTC imports
ottc_root = Path(__file__).parent.parent
sys.path.insert(0, str(ottc_root))

# Import OTTC wrapper (from ottc-novel/)
from ottc_wrapper import inject_ottc

# Base trainer patches (flash attention, etc.)
# Use qualified import to avoid shadowing by ottc-novel/train/trainer.py
# (torchrun adds the script's directory to sys.path[0])
from qwenvl.train.trainer import replace_qwen2_vl_attention_class

from transformers import (
    Qwen3VLForConditionalGeneration,
    Qwen3VLMoeForConditionalGeneration,
)
from qwenvl.data.data_processor import make_supervised_data_module

# OTTC-specific argument classes (from ottc-novel/train/)
from train.argument import OTTCModelArguments, DataArguments, OTTCTrainingArguments

# Import OTTC trainer monkey-patch (must come after base trainer import)
import train.trainer  # noqa: F401 — triggers OTTC optimizer patch

local_rank = None


def rank0_print(*args):
    if local_rank == 0:
        print(*args)


def safe_save_model_for_hf_trainer(trainer: transformers.Trainer, output_dir: str):
    """Collects the state dict and dump to disk."""
    if trainer.deepspeed:
        torch.cuda.synchronize()
        trainer.save_model(output_dir)
        return

    state_dict = trainer.model.state_dict()
    if trainer.args.should_save:
        cpu_state_dict = {key: value.cpu() for key, value in state_dict.items()}
        del state_dict
        trainer._save(output_dir, state_dict=cpu_state_dict)


def set_model(model_args, model):
    """Freeze / unfreeze components based on model_args."""
    if model_args.tune_mm_vision:
        for p in model.visual.parameters():
            p.requires_grad = True
    else:
        for p in model.visual.parameters():
            p.requires_grad = False

    if model_args.tune_mm_mlp:
        for p in model.visual.merger.parameters():
            p.requires_grad = True
    else:
        for p in model.visual.merger.parameters():
            p.requires_grad = False

    if model_args.tune_mm_llm:
        for p in model.language_model.parameters():
            p.requires_grad = True
        model.lm_head.requires_grad = True
    else:
        for p in model.language_model.parameters():
            p.requires_grad = False
        model.lm_head.requires_grad = False

    if hasattr(model, "ottc"):
        if model_args.tune_ottc:
            for p in model.ottc.parameters():
                p.requires_grad = True
        else:
            for p in model.ottc.parameters():
                p.requires_grad = False


def _extract_ottc_state_dict(trainer_model):
    """
    Extract OTTCModule state dict from the trainer model,
    correctly handling DeepSpeed and PEFT wrappers.

    Unwrapping chain:
      DeepSpeedEngine.module → PeftModel.base_model.model → Qwen3VLForConditionalGeneration.ottc
    """
    model_ref = trainer_model

    # Unwrap DeepSpeed
    if hasattr(model_ref, "module"):
        model_ref = model_ref.module

    # Unwrap PEFT (PeftModel → base_model (LoraModel) → model)
    if hasattr(model_ref, "base_model") and hasattr(model_ref.base_model, "model"):
        model_ref = model_ref.base_model.model

    if not hasattr(model_ref, "ottc"):
        return None

    return {k: v.cpu() for k, v in model_ref.ottc.state_dict().items()}


class OTTCSaveCallback(TrainerCallback):
    """
    Saves ottc_weights.pt and ottc_config.json into each checkpoint directory.

    This is critical for both training stages:
    - Stage 1: save_model() saves the full 4B base model, but OTTC weights
      need to be easily extractable without parsing the huge safetensors file.
    - Stage 2: PeftModel.save_pretrained() only saves LoRA adapter weights
      (keys matching "lora_*"). OTTC parameters are non-LoRA and get silently
      filtered out. Without this callback, OTTC weights would be lost in
      intermediate checkpoints.

    The callback fires after _save_checkpoint completes, so the checkpoint
    directory already exists.
    """

    def __init__(self, ottc_config):
        self.ottc_config = ottc_config

    def on_save(self, args, state, control, model=None, **kwargs):
        if not args.should_save:
            return

        checkpoint_dir = os.path.join(
            args.output_dir, f"checkpoint-{state.global_step}"
        )
        if not os.path.isdir(checkpoint_dir):
            return

        # Save OTTC weights
        if model is not None:
            ottc_state = _extract_ottc_state_dict(model)
            if ottc_state is not None:
                torch.save(
                    ottc_state,
                    os.path.join(checkpoint_dir, "ottc_weights.pt"),
                )

        # Save OTTC config
        with open(os.path.join(checkpoint_dir, "ottc_config.json"), "w") as f:
            json.dump(self.ottc_config, f, indent=2)


class OTTCTrainer(Trainer):
    """
    Trainer with OTTC-aware checkpoint saving.

    When save_full_model=False (Stage 1), overrides save_model() to skip the
    redundant full 4B model save. The DeepSpeed native checkpoint — saved
    separately by _save_optimizer_and_scheduler() via
    model_wrapped.save_checkpoint() — still handles training resume.

    Checkpoint size comparison for Stage 1:
      Before: ~8GB safetensors (save_model) + DeepSpeed native (resume)
      After:  DeepSpeed native (resume) only

    Stage 2 (save_full_model=True) uses the default save_model() which saves
    the LoRA adapter via PeftModel.save_pretrained().
    """

    def __init__(self, *args, save_full_model=True, **kwargs):
        super().__init__(*args, **kwargs)
        self._save_full_model = save_full_model

    def save_model(self, output_dir=None, _internal_call=False):
        if self._save_full_model or not self.is_deepspeed_enabled:
            # Stage 2 or non-DeepSpeed: normal save
            super().save_model(output_dir, _internal_call)
        else:
            # Stage 1 with DeepSpeed: skip saving the full 4B model.
            # The DeepSpeed native checkpoint (saved in _save_optimizer_and_scheduler)
            # handles training resume. OTTC weights are saved independently by
            # OTTCSaveCallback.
            if output_dir is not None:
                os.makedirs(output_dir, exist_ok=True)


def train(attn_implementation="flash_attention_2"):
    global local_rank

    parser = transformers.HfArgumentParser(
        (OTTCModelArguments, DataArguments, OTTCTrainingArguments)
    )
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    local_rank = training_args.local_rank
    os.makedirs(training_args.output_dir, exist_ok=True)

    # --- Load base model ---
    is_moe = (
        "qwen3" in model_args.model_name_or_path.lower()
        and "a" in Path(model_args.model_name_or_path.rstrip("/")).name.lower()
    )
    if is_moe:
        model = Qwen3VLMoeForConditionalGeneration.from_pretrained(
            model_args.model_name_or_path,
            cache_dir=training_args.cache_dir,
            attn_implementation=attn_implementation,
            dtype=(torch.bfloat16 if training_args.bf16 else None),
        )
    else:
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_args.model_name_or_path,
            cache_dir=training_args.cache_dir,
            attn_implementation=attn_implementation,
            dtype=(torch.bfloat16 if training_args.bf16 else None),
        )
    data_args.model_type = "qwen3vl"

    rank0_print(
        f"Loaded model: {model_args.model_name_or_path} "
        f"({model.__class__.__name__})"
    )

    processor = AutoProcessor.from_pretrained(model_args.model_name_or_path)

    if data_args.data_flatten or data_args.data_packing:
        replace_qwen2_vl_attention_class()
    model.config.use_cache = False

    if training_args.gradient_checkpointing:
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        else:
            def make_inputs_require_grad(module, input, output):
                output.requires_grad_(True)
            model.get_input_embeddings().register_forward_hook(
                make_inputs_require_grad
            )

    tokenizer = transformers.AutoTokenizer.from_pretrained(
        model_args.model_name_or_path,
        cache_dir=training_args.cache_dir,
        model_max_length=training_args.model_max_length,
        padding_side="right",
        use_fast=False,
    )

    # --- Inject OTTC ---
    d_model = model.config.text_config.hidden_size
    ottc_config = {
        "d_model": d_model,
        "num_heads": model_args.ottc_num_heads,
        "num_layers": model_args.ottc_num_layers,
        "dropout": model_args.ottc_dropout,
        "spatial_kernel_size": model_args.ottc_spatial_kernel_size,
        "use_gate": model_args.ottc_use_gate,
    }
    inject_ottc(model, ottc_config)
    rank0_print(f"OTTC injected: d_model={d_model}, heads={model_args.ottc_num_heads}, "
                f"layers={model_args.ottc_num_layers}")

    # Load pre-trained OTTC weights if provided (Stage 2 loads Stage 1 output)
    if model_args.ottc_weights_path:
        ottc_state = torch.load(model_args.ottc_weights_path, map_location="cpu")
        model.ottc.load_state_dict(ottc_state)
        rank0_print(f"Loaded OTTC weights from {model_args.ottc_weights_path}")

    # --- LoRA or full fine-tuning ---
    if training_args.lora_enable:
        from peft import LoraConfig, get_peft_model, TaskType

        rank0_print("LoRA enabled (Stage 2)")

        # Freeze all parameters first
        for p in model.parameters():
            p.requires_grad = False

        lora_config = LoraConfig(
            r=training_args.lora_r if training_args.lora_r is not None else 64,
            lora_alpha=training_args.lora_alpha if training_args.lora_alpha is not None else 128,
            lora_dropout=training_args.lora_dropout if training_args.lora_dropout is not None else 0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            bias="none",
            task_type=TaskType.CAUSAL_LM,
            # NOTE: No modules_to_save — OTTC is saved/loaded independently
            # via ottc_weights.pt to avoid ModulesToSaveWrapper state_dict
            # key mismatch at inference time.
        )
        model = get_peft_model(model, lora_config)

        # Manually unfreeze OTTC after PEFT wrapping.
        # PEFT's get_peft_model froze everything; OTTC projections (traj_*/cross_*)
        # are not LoRA targets, so they stay as plain nn.Linear — we just flip
        # requires_grad back on.
        if model_args.tune_ottc:
            for name, param in model.named_parameters():
                if "ottc" in name:
                    param.requires_grad = True

        # Print trainable summary
        lora_params = sum(
            p.numel() for n, p in model.named_parameters()
            if p.requires_grad and "ottc" not in n
        )
        ottc_params = sum(
            p.numel() for n, p in model.named_parameters()
            if p.requires_grad and "ottc" in n
        )
        rank0_print(f"LoRA trainable parameters: {lora_params:,}")
        rank0_print(f"OTTC trainable parameters: {ottc_params:,}")

    else:
        rank0_print("Full fine-tuning mode (Stage 1 if only OTTC is tuned)")
        set_model(model_args, model)

        if torch.distributed.is_initialized() and torch.distributed.get_rank() == 0:
            ottc_params = sum(
                p.numel() for n, p in model.named_parameters()
                if "ottc" in n and p.requires_grad
            )
            total_trainable = sum(
                p.numel() for p in model.parameters() if p.requires_grad
            )
            print(f"OTTC trainable parameters: {ottc_params:,}")
            print(f"Total trainable parameters: {total_trainable:,}")

    # --- Data module ---
    data_module = make_supervised_data_module(
        processor, data_args=data_args, training_args=training_args
    )

    # --- Trainer ---
    # OTTCSaveCallback: saves ottc_weights.pt + ottc_config.json into each checkpoint.
    # OTTCTrainer: in Stage 1, skips the redundant full model save_model() call;
    #   DeepSpeed native checkpoint handles resume.
    ottc_save_callback = OTTCSaveCallback(ottc_config)
    trainer = OTTCTrainer(
        model=model,
        processing_class=tokenizer,
        args=training_args,
        callbacks=[ottc_save_callback],
        save_full_model=training_args.lora_enable,  # Stage 1: False, Stage 2: True
        **data_module,
    )

    # --- Train ---
    if list(pathlib.Path(training_args.output_dir).glob("checkpoint-*")):
        logging.info("Checkpoint found, resuming training")
        trainer.train(resume_from_checkpoint=True)
    else:
        trainer.train()

    trainer.save_state()
    model.config.use_cache = True

    # --- Save ---
    if training_args.lora_enable:
        # Stage 2: save LoRA adapter + processor
        safe_save_model_for_hf_trainer(trainer=trainer, output_dir=training_args.output_dir)
        processor.save_pretrained(training_args.output_dir)
    else:
        # Stage 1 (OTTC-only): no need to re-save the entire base model,
        # which is unchanged. Only OTTC weights are new.
        rank0_print("Stage 1: skipping full model save (base model unchanged)")

    # Always save OTTC weights separately.
    # This is the canonical OTTC checkpoint used at inference.
    # Uses trainer.model (not the local `model` variable) to correctly
    # traverse DeepSpeed / PEFT wrappers after training.
    if training_args.should_save:
        ottc_state = _extract_ottc_state_dict(trainer.model)
        if ottc_state is not None:
            ottc_path = os.path.join(training_args.output_dir, "ottc_weights.pt")
            torch.save(ottc_state, ottc_path)
            rank0_print(f"OTTC weights saved to {ottc_path}")
        else:
            rank0_print("WARNING: could not extract OTTC state dict")

        config_path = os.path.join(training_args.output_dir, "ottc_config.json")
        with open(config_path, "w") as f:
            json.dump(ottc_config, f, indent=2)
        rank0_print(f"OTTC config saved to {config_path}")


if __name__ == "__main__":
    train(attn_implementation="flash_attention_2")
