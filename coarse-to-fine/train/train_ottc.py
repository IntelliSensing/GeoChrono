"""
Warm-start capable training entry point for OTTC + C2F augmented Qwen3VL.

Supported continued-training order:
  base model -> merge warm-start LoRA chain -> inject OTTC/C2F -> load module weights
  -> attach fresh LoRA -> continue training

Save strategy:
  LoRA adapter + ottc_weights.pt + ottc_config.json + warmstart_lineage.json
  (+ c2f_weights.pt + c2f_config.json when C2F enabled)

Inference load order:
  Load base -> Merge LoRA lineage -> inject_ottc(c2f_module)
  -> load ottc/c2f weights -> eval
"""

import json
import os
import logging
import pathlib
import sys
from pathlib import Path
from typing import Dict, Optional

import torch
import transformers
from transformers import AutoProcessor, Trainer, TrainerCallback

# Project root for imports (repository root)
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

# OTTC root for imports (coarse-to-fine/) — must be added before local imports
ottc_root = Path(__file__).parent.parent
sys.path.insert(0, str(ottc_root))

# Import OTTC wrapper (from coarse-to-fine/)
from ottc_wrapper import inject_ottc

# Import C2F module
from c2f_module import C2FModule
from warmstart_utils import (
    build_lineage_metadata,
    merge_lora_adapters,
    resolve_artifact_paths,
    resolve_lora_adapter_chain,
    save_lineage_metadata,
)

# Base trainer patches (flash attention, etc.)
# Use qualified import to avoid shadowing by coarse-to-fine/train/trainer.py
from qwenvl.train.trainer import replace_qwen2_vl_attention_class

from transformers import (
    Qwen3VLForConditionalGeneration,
    Qwen3VLMoeForConditionalGeneration,
)
from qwenvl.data.data_processor import make_supervised_data_module

# OTTC-specific argument classes and trainer patch must come from this
# local train/ directory. Avoid `train.*` package imports because neighboring
# experiment folders also define a `train` package and can be picked up when the
# launch path is wrong.
from argument import OTTCModelArguments, DataArguments, OTTCTrainingArguments

# Import OTTC trainer monkey-patch (must come after base trainer import)
import trainer  # noqa: F401 — triggers OTTC+C2F optimizer patch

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

    if hasattr(model, "c2f"):
        if model_args.tune_c2f:
            for p in model.c2f.parameters():
                p.requires_grad = True
        else:
            for p in model.c2f.parameters():
                p.requires_grad = False



def _extract_ottc_state_dict(trainer_model):
    """
    Extract OTTCModule state dict from the trainer model,
    correctly handling DeepSpeed and PEFT wrappers.
    """
    model_ref = trainer_model
    if hasattr(model_ref, "module"):
        model_ref = model_ref.module
    if hasattr(model_ref, "base_model") and hasattr(model_ref.base_model, "model"):
        model_ref = model_ref.base_model.model

    if not hasattr(model_ref, "ottc"):
        return None
    return {k: v.cpu() for k, v in model_ref.ottc.state_dict().items()}



def _extract_c2f_state_dict(trainer_model):
    """
    Extract C2FModule state dict from the trainer model,
    correctly handling DeepSpeed and PEFT wrappers.
    """
    model_ref = trainer_model
    if hasattr(model_ref, "module"):
        model_ref = model_ref.module
    if hasattr(model_ref, "base_model") and hasattr(model_ref.base_model, "model"):
        model_ref = model_ref.base_model.model

    if not hasattr(model_ref, "c2f"):
        return None
    return {k: v.cpu() for k, v in model_ref.c2f.state_dict().items()}



def _load_json(path: str) -> Dict:
    with open(path, "r") as f:
        return json.load(f)



def _normalize_ottc_config(config: Dict, d_model: int) -> Dict:
    cfg = dict(config)
    cfg["d_model"] = cfg.get("d_model", d_model)
    cfg.setdefault("num_heads", 8)
    cfg.setdefault("num_layers", 1)
    cfg.setdefault("dropout", 0.0)
    cfg.setdefault("spatial_kernel_size", 3)
    cfg.setdefault("use_gate", True)
    return cfg



def _normalize_c2f_config(config: Dict, d_model: int) -> Dict:
    cfg = dict(config)
    cfg["d_model"] = cfg.get("d_model", d_model)
    cfg.setdefault("num_heads", 8)
    cfg.setdefault("topk", 16)
    cfg.setdefault("block_size", 2)
    cfg.setdefault("temperature_init", 5.0)
    cfg.setdefault("temperature_min", 0.5)
    cfg.setdefault("dropout", 0.0)
    cfg.setdefault("use_temporal_fusion", False)
    cfg.setdefault("temporal_fusion_hidden", 16)
    cfg.setdefault("use_variance_only", False)
    cfg.setdefault("use_coarse_proj", True)
    cfg.setdefault("use_spatial_conv", False)
    cfg.setdefault("spatial_conv_kernel", 3)
    return cfg



def _build_ottc_config_from_args(d_model: int, model_args) -> Dict:
    return _normalize_ottc_config(
        {
            "d_model": d_model,
            "num_heads": model_args.ottc_num_heads,
            "num_layers": model_args.ottc_num_layers,
            "dropout": model_args.ottc_dropout,
            "spatial_kernel_size": model_args.ottc_spatial_kernel_size,
            "use_gate": model_args.ottc_use_gate,
        },
        d_model,
    )



def _build_c2f_config_from_args(d_model: int, model_args) -> Dict:
    return _normalize_c2f_config(
        {
            "d_model": d_model,
            "num_heads": model_args.c2f_num_heads,
            "topk": model_args.c2f_topk,
            "block_size": model_args.c2f_block_size,
            "temperature_init": model_args.c2f_temperature_init,
            "temperature_min": model_args.c2f_temperature_min,
            "dropout": model_args.ottc_dropout,
            "use_temporal_fusion": model_args.c2f_temporal_fusion,
            "temporal_fusion_hidden": model_args.c2f_temporal_fusion_hidden,
            "use_variance_only": model_args.c2f_variance_only,
            "use_coarse_proj": model_args.c2f_use_coarse_proj,
            "use_spatial_conv": model_args.c2f_spatial_conv,
            "spatial_conv_kernel": model_args.c2f_spatial_conv_kernel,
        },
        d_model,
    )



def _create_c2f_module(c2f_config: Dict) -> C2FModule:
    return C2FModule(
        d_model=c2f_config["d_model"],
        num_heads=c2f_config["num_heads"],
        topk=c2f_config["topk"],
        block_size=c2f_config["block_size"],
        temperature_init=c2f_config["temperature_init"],
        temperature_min=c2f_config["temperature_min"],
        dropout=c2f_config["dropout"],
        use_temporal_fusion=c2f_config["use_temporal_fusion"],
        temporal_fusion_hidden=c2f_config["temporal_fusion_hidden"],
        use_variance_only=c2f_config["use_variance_only"],
        use_coarse_proj=c2f_config["use_coarse_proj"],
        use_spatial_conv=c2f_config["use_spatial_conv"],
        spatial_conv_kernel=c2f_config["spatial_conv_kernel"],
    )



def _resolve_warmstart_bundle(model_args, d_model: int) -> Optional[Dict]:
    if not model_args.warmstart_dir:
        return None

    artifacts = resolve_artifact_paths(model_args.warmstart_dir)
    if artifacts["ottc_config"] is None:
        raise FileNotFoundError(
            f"Warm-start dir is missing ottc_config.json: {artifacts['artifact_dir']}"
        )
    if artifacts["ottc_weights"] is None:
        raise FileNotFoundError(
            f"Warm-start dir is missing ottc_weights.pt: {artifacts['artifact_dir']}"
        )

    lora_chain = resolve_lora_adapter_chain(artifacts["artifact_dir"])
    if not lora_chain:
        raise FileNotFoundError(
            "Warm-start dir must contain a LoRA adapter or lineage to one: "
            f"{artifacts['artifact_dir']}"
        )

    bundle = {
        "artifact_dir": artifacts["artifact_dir"],
        "lora_chain": lora_chain,
        "ottc_config": _normalize_ottc_config(
            _load_json(artifacts["ottc_config"]),
            d_model,
        ),
        "ottc_weights_path": artifacts["ottc_weights"],
        "c2f_config": None,
        "c2f_weights_path": None,
    }

    if artifacts["c2f_weights"] is not None:
        if artifacts["c2f_config"] is None:
            raise FileNotFoundError(
                f"Warm-start dir has c2f_weights.pt but no c2f_config.json: {artifacts['artifact_dir']}"
            )
        bundle["c2f_config"] = _normalize_c2f_config(
            _load_json(artifacts["c2f_config"]),
            d_model,
        )
        bundle["c2f_weights_path"] = artifacts["c2f_weights"]

    return bundle


class OTTCSaveCallback(TrainerCallback):
    """
    Saves ottc_weights.pt, ottc_config.json, warmstart_lineage.json,
    and optionally c2f_weights.pt / c2f_config.json into each checkpoint.
    """

    def __init__(self, ottc_config, c2f_config=None, lineage_metadata=None):
        self.ottc_config = ottc_config
        self.c2f_config = c2f_config
        self.lineage_metadata = lineage_metadata or {}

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

        # Save C2F weights and config (if enabled)
        if self.c2f_config is not None and model is not None:
            c2f_state = _extract_c2f_state_dict(model)
            if c2f_state is not None:
                torch.save(
                    c2f_state,
                    os.path.join(checkpoint_dir, "c2f_weights.pt"),
                )
            with open(os.path.join(checkpoint_dir, "c2f_config.json"), "w") as f:
                json.dump(self.c2f_config, f, indent=2)

        save_lineage_metadata(checkpoint_dir, self.lineage_metadata)


class C2FTemperatureAnnealCallback(TrainerCallback):
    """
    Linearly anneals the Gumbel temperature in C2FModule.saliency from
    temperature_init to temperature_min over anneal_steps training steps.
    """

    def __init__(self, model, temperature_init, temperature_min, anneal_steps):
        self.model = model
        self.temperature_init = temperature_init
        self.temperature_min = temperature_min
        self.anneal_steps = anneal_steps

    def _get_c2f_module(self):
        """Unwrap to find the C2F module."""
        model_ref = self.model
        if hasattr(model_ref, "module"):
            model_ref = model_ref.module
        if hasattr(model_ref, "base_model") and hasattr(model_ref.base_model, "model"):
            model_ref = model_ref.base_model.model
        return getattr(model_ref, "c2f", None)

    def on_step_end(self, args, state, control, **kwargs):
        c2f = self._get_c2f_module()
        if c2f is None:
            return

        step = state.global_step
        if step >= self.anneal_steps:
            new_temp = self.temperature_min
        else:
            progress = step / self.anneal_steps
            new_temp = self.temperature_init + (
                self.temperature_min - self.temperature_init
            ) * progress

        c2f.saliency.set_temperature(new_temp)


class OTTCTrainer(Trainer):
    """
    Trainer with OTTC-aware checkpoint saving.
    """

    def __init__(self, *args, save_full_model=True, **kwargs):
        super().__init__(*args, **kwargs)
        self._save_full_model = save_full_model

    def save_model(self, output_dir=None, _internal_call=False):
        if self._save_full_model or not self.is_deepspeed_enabled:
            super().save_model(output_dir, _internal_call)
        else:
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

    d_model = model.config.text_config.hidden_size
    warmstart_bundle = _resolve_warmstart_bundle(model_args, d_model)
    if warmstart_bundle is not None:
        rank0_print(f"Warm-start dir: {warmstart_bundle['artifact_dir']}")
        for idx, lora_path in enumerate(warmstart_bundle["lora_chain"], start=1):
            rank0_print(f"  LoRA[{idx}]: {lora_path}")
        model = merge_lora_adapters(model, warmstart_bundle["lora_chain"])
        rank0_print(
            f"Merged {len(warmstart_bundle['lora_chain'])} warm-start LoRA adapter(s)"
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

    ottc_config = _build_ottc_config_from_args(d_model, model_args)
    if warmstart_bundle is not None:
        ottc_config = warmstart_bundle["ottc_config"]
        rank0_print("Using OTTC config from warm-start artifacts")

    warmstart_has_c2f = (
        warmstart_bundle is not None
        and warmstart_bundle["c2f_weights_path"] is not None
    )
    c2f_config = None
    if warmstart_has_c2f:
        c2f_config = warmstart_bundle["c2f_config"]
        rank0_print("Using C2F config from warm-start artifacts")
    elif model_args.c2f_enable:
        c2f_config = _build_c2f_config_from_args(d_model, model_args)

    if warmstart_bundle is not None and training_args.ottc_lr is None:
        training_args.ottc_lr = 5e-5
        rank0_print("Warm-start detected: defaulting ottc_lr to 5e-5")

    if (
        warmstart_bundle is not None
        and c2f_config is not None
        and not warmstart_has_c2f
        and training_args.c2f_lr is None
    ):
        training_args.c2f_lr = training_args.learning_rate
        rank0_print(
            "Warm-start detected with fresh C2F: defaulting c2f_lr to "
            f"learning_rate={training_args.learning_rate}"
        )

    if warmstart_has_c2f and not model_args.c2f_enable:
        rank0_print("Warm-start artifacts include C2F; enabling C2F for this run")
    model_args.c2f_enable = c2f_config is not None

    c2f_module = None
    if c2f_config is not None:
        c2f_module = _create_c2f_module(c2f_config)
        rank0_print(
            f"C2F module created: topk={c2f_config['topk']}, "
            f"block_size={c2f_config['block_size']}, "
            f"heads={c2f_config['num_heads']}, "
            f"variance_only={c2f_config['use_variance_only']}, "
            f"use_coarse_proj={c2f_config['use_coarse_proj']}"
        )

    inject_ottc(model, ottc_config, c2f_module=c2f_module)
    rank0_print(
        f"OTTC injected: d_model={ottc_config['d_model']}, "
        f"heads={ottc_config['num_heads']}, layers={ottc_config['num_layers']}"
    )

    ottc_weights_path = (
        warmstart_bundle["ottc_weights_path"]
        if warmstart_bundle is not None
        else model_args.ottc_weights_path
    )
    if ottc_weights_path:
        ottc_state = torch.load(ottc_weights_path, map_location="cpu")
        model.ottc.load_state_dict(ottc_state)
        rank0_print(f"Loaded OTTC weights from {ottc_weights_path}")

    c2f_weights_path = (
        warmstart_bundle["c2f_weights_path"]
        if warmstart_bundle is not None
        else model_args.c2f_weights_path
    )
    if c2f_weights_path and hasattr(model, "c2f"):
        c2f_state = torch.load(c2f_weights_path, map_location="cpu")
        model.c2f.load_state_dict(c2f_state, strict=False)
        rank0_print(f"Loaded C2F weights from {c2f_weights_path}")

    lineage_metadata = build_lineage_metadata(
        base_model_name_or_path=model_args.model_name_or_path,
        source_warmstart_dir=(
            warmstart_bundle["artifact_dir"] if warmstart_bundle is not None else None
        ),
        parent_lora_paths=(
            warmstart_bundle["lora_chain"] if warmstart_bundle is not None else []
        ),
    )

    # --- LoRA or full fine-tuning ---
    if training_args.lora_enable:
        from peft import LoraConfig, get_peft_model, TaskType

        rank0_print("LoRA enabled with a fresh adapter on top of the warm-started backbone")

        # Freeze all parameters first
        for p in model.parameters():
            p.requires_grad = False

        lora_config = LoraConfig(
            r=training_args.lora_r if training_args.lora_r is not None else 64,
            lora_alpha=(
                training_args.lora_alpha if training_args.lora_alpha is not None else 128
            ),
            lora_dropout=(
                training_args.lora_dropout if training_args.lora_dropout is not None else 0.05
            ),
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            bias="none",
            task_type=TaskType.CAUSAL_LM,
        )
        model = get_peft_model(model, lora_config)

        # Manually unfreeze OTTC after PEFT wrapping
        if model_args.tune_ottc:
            for name, param in model.named_parameters():
                if "ottc" in name:
                    param.requires_grad = True

        # Manually unfreeze C2F after PEFT wrapping
        if model_args.c2f_enable and model_args.tune_c2f:
            for name, param in model.named_parameters():
                if "c2f" in name:
                    param.requires_grad = True

        # Print trainable summary
        lora_params = sum(
            p.numel() for n, p in model.named_parameters()
            if p.requires_grad and "ottc" not in n and "c2f" not in n
        )
        ottc_params = sum(
            p.numel() for n, p in model.named_parameters()
            if p.requires_grad and "ottc" in n
        )
        c2f_params = sum(
            p.numel() for n, p in model.named_parameters()
            if p.requires_grad and "c2f" in n
        )
        rank0_print(f"LoRA trainable parameters: {lora_params:,}")
        rank0_print(f"OTTC trainable parameters: {ottc_params:,}")
        if model_args.c2f_enable:
            rank0_print(f"C2F trainable parameters: {c2f_params:,}")

    else:
        rank0_print("Full fine-tuning mode (Stage 1 if only OTTC is tuned)")
        set_model(model_args, model)

        if torch.distributed.is_initialized() and torch.distributed.get_rank() == 0:
            ottc_params = sum(
                p.numel() for n, p in model.named_parameters()
                if "ottc" in n and p.requires_grad
            )
            c2f_params = sum(
                p.numel() for n, p in model.named_parameters()
                if "c2f" in n and p.requires_grad
            )
            total_trainable = sum(
                p.numel() for p in model.parameters() if p.requires_grad
            )
            print(f"OTTC trainable parameters: {ottc_params:,}")
            if model_args.c2f_enable:
                print(f"C2F trainable parameters: {c2f_params:,}")
            print(f"Total trainable parameters: {total_trainable:,}")

    # --- Data module ---
    # C2F uses standard data module (no dual-resolution pipeline needed)
    data_module = make_supervised_data_module(
        processor, data_args=data_args, training_args=training_args
    )

    # --- Callbacks ---
    callbacks = [
        OTTCSaveCallback(
            ottc_config,
            c2f_config=c2f_config,
            lineage_metadata=lineage_metadata,
        )
    ]

    if c2f_config is not None and not c2f_config.get("use_variance_only", False):
        # Temperature annealing is only needed for the differentiable
        # Gumbel-Softmax selector. Variance-only mode uses hard Top-K.
        temp_anneal_callback = C2FTemperatureAnnealCallback(
            model=model,
            temperature_init=c2f_config["temperature_init"],
            temperature_min=c2f_config["temperature_min"],
            anneal_steps=model_args.c2f_temperature_anneal_steps,
        )
        callbacks.append(temp_anneal_callback)

    # --- Trainer ---
    trainer = OTTCTrainer(
        model=model,
        processing_class=tokenizer,
        args=training_args,
        callbacks=callbacks,
        save_full_model=training_args.lora_enable,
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
        safe_save_model_for_hf_trainer(
            trainer=trainer,
            output_dir=training_args.output_dir,
        )
        processor.save_pretrained(training_args.output_dir)
    else:
        rank0_print("Stage 1: skipping full model save (base model unchanged)")

    # Always save OTTC weights separately.
    if training_args.should_save:
        lineage_path = save_lineage_metadata(training_args.output_dir, lineage_metadata)
        rank0_print(f"Warm-start lineage saved to {lineage_path}")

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

        # Save C2F weights and config (if enabled)
        if model_args.c2f_enable:
            c2f_state = _extract_c2f_state_dict(trainer.model)
            if c2f_state is not None:
                c2f_path = os.path.join(training_args.output_dir, "c2f_weights.pt")
                torch.save(c2f_state, c2f_path)
                rank0_print(f"C2F weights saved to {c2f_path}")
            else:
                rank0_print("WARNING: could not extract C2F state dict")

            if c2f_config is not None:
                c2f_config_path = os.path.join(training_args.output_dir, "c2f_config.json")
                with open(c2f_config_path, "w") as f:
                    json.dump(c2f_config, f, indent=2)
                rank0_print(f"C2F config saved to {c2f_config_path}")


if __name__ == "__main__":
    train(attn_implementation="flash_attention_2")
