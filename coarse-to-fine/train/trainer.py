"""
Extended Trainer with OTTC + C2F parameter group support.

Adds `ottc_lr` and `c2f_lr` parameter groups alongside the existing
mm_projector_lr and vision_tower_lr groups.

This module monkey-patches Trainer.create_optimizer (like the base trainer.py).
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

# Import the base trainer module first (applies its own monkey-patches)
import qwenvl.train.trainer  # noqa: F401 — triggers base patches

from transformers import Trainer


def create_optimizer_with_ottc(self):
    """
    Create an optimizer with separate parameter groups for:
      1. C2F parameters        → c2f_lr (falls back to ottc_lr)
      2. OTTC parameters       → ottc_lr
      3. Merger/projector      → mm_projector_lr
      4. Vision tower           → vision_tower_lr
      5. Everything else (LLM)  → base learning_rate

    Each group is further split into decay / no_decay sub-groups.
    """
    opt_model = self.model

    if self.optimizer is not None:
        return self.optimizer

    decay_parameters = self.get_decay_parameter_names(opt_model)
    decay_parameters = [name for name in decay_parameters if "bias" not in name]

    # Identify parameter name sets
    c2f_parameters = [
        name for name, _ in opt_model.named_parameters() if "c2f" in name
    ]
    ottc_parameters = [
        name for name, _ in opt_model.named_parameters()
        if "ottc" in name and name not in c2f_parameters
    ]
    projector_parameters = [
        name for name, _ in opt_model.named_parameters() if "merger" in name
    ]
    vision_tower_parameters = [
        name for name, _ in opt_model.named_parameters() if "visual" in name
    ]

    # Helper to check if a name belongs to a set
    def _in(name, name_set):
        return name in name_set

    # Build parameter groups
    c2f_lr = getattr(self.args, "c2f_lr", None)
    ottc_lr = getattr(self.args, "ottc_lr", None)
    mm_projector_lr = getattr(self.args, "mm_projector_lr", None)
    vision_tower_lr = getattr(self.args, "vision_tower_lr", None)

    # c2f_lr falls back to ottc_lr if not specified
    if c2f_lr is None:
        c2f_lr = ottc_lr

    # Categorise each parameter into exactly one group
    def _categorize(name):
        """Return (group_name, lr_override_or_None)."""
        if _in(name, c2f_parameters):
            return "c2f", c2f_lr
        if _in(name, ottc_parameters):
            return "ottc", ottc_lr
        if _in(name, projector_parameters):
            return "projector", mm_projector_lr
        if _in(name, vision_tower_parameters):
            return "vision", vision_tower_lr
        return "llm", None

    # Collect parameters per (category, decay)
    groups = {}  # key: (category, is_decay) → list of params
    for name, param in opt_model.named_parameters():
        if not param.requires_grad:
            continue
        cat, lr_override = _categorize(name)
        is_decay = name in decay_parameters
        key = (cat, is_decay, lr_override)
        if key not in groups:
            groups[key] = []
        groups[key].append(param)

    # Build optimizer_grouped_parameters
    optimizer_grouped_parameters = []
    for (cat, is_decay, lr_override), params in groups.items():
        group = {
            "params": params,
            "weight_decay": self.args.weight_decay if is_decay else 0.0,
        }
        if lr_override is not None and lr_override != 0:
            group["lr"] = lr_override
        optimizer_grouped_parameters.append(group)

    optimizer_cls, optimizer_kwargs = Trainer.get_optimizer_cls_and_kwargs(self.args)
    self.optimizer = optimizer_cls(optimizer_grouped_parameters, **optimizer_kwargs)

    return self.optimizer


# Apply monkey-patch (overrides the base trainer's version)
Trainer.create_optimizer = create_optimizer_with_ottc
