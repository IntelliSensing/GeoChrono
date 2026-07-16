"""
Extended argument definitions for OTTC training.

Inherits from the base ModelArguments / TrainingArguments and adds
OTTC-specific hyperparameters.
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
    """Model arguments extended with OTTC configuration."""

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


@dataclass
class OTTCTrainingArguments(TrainingArguments):
    """Training arguments extended with OTTC-specific learning rate."""

    ottc_lr: Optional[float] = field(
        default=None,
        metadata={"help": "Separate learning rate for OTTC parameters (default: use base lr)"},
    )


# Re-export DataArguments for convenience
__all__ = ["OTTCModelArguments", "DataArguments", "OTTCTrainingArguments"]
