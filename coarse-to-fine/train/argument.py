"""
Extended argument definitions for OTTC + C2F training.

Inherits from the base ModelArguments / TrainingArguments and adds
OTTC-specific and C2F-specific hyperparameters.
"""

from dataclasses import dataclass, field
from typing import Optional

import sys
from pathlib import Path

# Add project root to path for importing base arguments
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from qwenvl.train.argument import (
    ModelArguments,
    DataArguments,
    TrainingArguments,
)


@dataclass
class OTTCModelArguments(ModelArguments):
    """Model arguments extended with OTTC and C2F configuration."""

    warmstart_dir: Optional[str] = field(
        default=None,
        metadata={
            "help": "Path to a previous OTTC/C2F output or checkpoint directory whose LoRA lineage and module weights should be loaded before training"
        },
    )

    # --- OTTC parameters ---
    ottc_num_heads: int = field(
        default=8,
        metadata={"help": "Number of attention heads in OTTC module"},
    )
    ottc_num_layers: int = field(
        default=1,
        metadata={"help": "Number of OTTC layers (self-attn + cross-attn pairs)"},
    )
    ottc_dropout: float = field(
        default=0.0,
        metadata={"help": "Dropout rate in OTTC attention layers"},
    )
    ottc_spatial_kernel_size: int = field(
        default=3,
        metadata={"help": "Spatial depthwise conv kernel size (3 or 5)"},
    )
    ottc_use_gate: bool = field(
        default=True,
        metadata={"help": "Use zero-initialized gating (True) or direct addition (False)"},
    )
    ottc_weights_path: Optional[str] = field(
        default=None,
        metadata={"help": "Path to pre-trained OTTC weights for warm-starting"},
    )
    tune_ottc: bool = field(
        default=True,
        metadata={"help": "Whether to train the OTTC module"},
    )

    # --- C2F parameters ---
    c2f_enable: bool = field(
        default=False,
        metadata={"help": "Enable Coarse-to-Fine dynamic resolution mechanism"},
    )
    c2f_topk: int = field(
        default=16,
        metadata={"help": "Number of coarse patches to refine with fine-grained tokens"},
    )
    c2f_block_size: int = field(
        default=2,
        metadata={"help": "Block size for post-ViT token compression (block_size x block_size fine tokens pooled per coarse block)"},
    )
    c2f_temperature_init: float = field(
        default=5.0,
        metadata={"help": "Initial Gumbel temperature for differentiable Top-K"},
    )
    c2f_temperature_min: float = field(
        default=0.5,
        metadata={"help": "Minimum Gumbel temperature after annealing"},
    )
    c2f_temperature_anneal_steps: int = field(
        default=1000,
        metadata={"help": "Number of steps to linearly anneal Gumbel temperature"},
    )
    c2f_num_heads: int = field(
        default=8,
        metadata={"help": "Number of attention heads in C2F saliency module"},
    )
    c2f_temporal_fusion: bool = field(
        default=False,
        metadata={"help": "Enable temporal change-aware saliency fusion in C2F"},
    )
    c2f_temporal_fusion_hidden: int = field(
        default=16,
        metadata={"help": "Hidden dim of the temporal fusion MLP in C2F saliency"},
    )
    c2f_variance_only: bool = field(
        default=False,
        metadata={"help": "Use only temporal variance for C2F block scoring, bypassing question-guided saliency"},
    )
    c2f_use_coarse_proj: bool = field(
        default=True,
        metadata={"help": "Apply coarse_proj to retained coarse tokens; if False, keep pooled coarse tokens directly"},
    )
    c2f_spatial_conv: bool = field(
        default=False,
        metadata={"help": "Enable spatial depthwise conv on coarse grid before saliency scoring"},
    )
    c2f_spatial_conv_kernel: int = field(
        default=3,
        metadata={"help": "Kernel size for C2F coarse-grid spatial depthwise conv"},
    )
    c2f_weights_path: Optional[str] = field(
        default=None,
        metadata={"help": "Path to pre-trained C2F weights for warm-starting"},
    )
    tune_c2f: bool = field(
        default=True,
        metadata={"help": "Whether to train the C2F module"},
    )


@dataclass
class OTTCTrainingArguments(TrainingArguments):
    """Training arguments extended with OTTC and C2F learning rates."""

    ottc_lr: Optional[float] = field(
        default=None,
        metadata={"help": "Separate learning rate for OTTC parameters (default: use base lr)"},
    )
    c2f_lr: Optional[float] = field(
        default=None,
        metadata={"help": "Separate learning rate for C2F parameters (default: use ottc_lr)"},
    )


# Re-export DataArguments for convenience
__all__ = ["OTTCModelArguments", "DataArguments", "OTTCTrainingArguments"]
