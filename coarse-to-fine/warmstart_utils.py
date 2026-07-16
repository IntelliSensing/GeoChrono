"""
Helpers for continued LoRA + OTTC/C2F training and inference.

This module provides:
  - Artifact directory inspection for OTTC/C2F outputs
  - Lineage metadata loading/saving
  - Recursive LoRA adapter chain resolution
  - Sequential LoRA merge helpers
"""

from __future__ import annotations

import json
import os
from typing import Dict, List, Optional, Set


LINEAGE_FILENAME = "warmstart_lineage.json"


def _norm(path: str) -> str:
    return os.path.abspath(os.path.expanduser(path))



def _dedupe_paths(paths: List[str]) -> List[str]:
    deduped: List[str] = []
    seen: Set[str] = set()
    for path in paths:
        norm_path = _norm(path)
        if norm_path in seen:
            continue
        deduped.append(norm_path)
        seen.add(norm_path)
    return deduped



def has_lora_adapter(artifact_dir: str) -> bool:
    artifact_dir = _norm(artifact_dir)
    return os.path.isfile(os.path.join(artifact_dir, "adapter_config.json"))



def resolve_artifact_paths(artifact_dir: str) -> Dict[str, Optional[str]]:
    artifact_dir = _norm(artifact_dir)
    if not os.path.isdir(artifact_dir):
        raise FileNotFoundError(f"Artifact directory not found: {artifact_dir}")

    def _optional(name: str) -> Optional[str]:
        path = os.path.join(artifact_dir, name)
        return path if os.path.exists(path) else None

    return {
        "artifact_dir": artifact_dir,
        "adapter_dir": artifact_dir if has_lora_adapter(artifact_dir) else None,
        "ottc_weights": _optional("ottc_weights.pt"),
        "ottc_config": _optional("ottc_config.json"),
        "c2f_weights": _optional("c2f_weights.pt"),
        "c2f_config": _optional("c2f_config.json"),
        "lineage_path": _optional(LINEAGE_FILENAME),
    }



def load_lineage_metadata(artifact_dir: str) -> Dict:
    lineage_path = resolve_artifact_paths(artifact_dir)["lineage_path"]
    if lineage_path is None:
        return {}

    with open(lineage_path, "r") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Invalid lineage metadata in {lineage_path}")
    return data



def resolve_parent_lora_paths(
    artifact_dir: str,
    visited: Optional[Set[str]] = None,
) -> List[str]:
    artifact_dir = _norm(artifact_dir)
    visited = set() if visited is None else set(visited)
    if artifact_dir in visited:
        raise ValueError(f"Detected warm-start lineage cycle at {artifact_dir}")
    visited.add(artifact_dir)

    metadata = load_lineage_metadata(artifact_dir)
    parent_lora_paths = metadata.get("parent_lora_paths")
    if parent_lora_paths:
        return _dedupe_paths(parent_lora_paths)

    source_warmstart_dir = metadata.get("source_warmstart_dir")
    if source_warmstart_dir:
        return resolve_lora_adapter_chain(source_warmstart_dir, visited=visited)

    return []



def resolve_lora_adapter_chain(
    artifact_dir: str,
    visited: Optional[Set[str]] = None,
) -> List[str]:
    artifact_dir = _norm(artifact_dir)
    parent_paths = resolve_parent_lora_paths(artifact_dir, visited=visited)

    chain = list(parent_paths)
    if has_lora_adapter(artifact_dir):
        chain.append(artifact_dir)
    return _dedupe_paths(chain)



def build_lineage_metadata(
    base_model_name_or_path: str,
    source_warmstart_dir: Optional[str],
    parent_lora_paths: Optional[List[str]],
) -> Dict:
    return {
        "schema_version": 1,
        "base_model_name_or_path": base_model_name_or_path,
        "source_warmstart_dir": (
            _norm(source_warmstart_dir) if source_warmstart_dir else None
        ),
        "parent_lora_paths": _dedupe_paths(parent_lora_paths or []),
    }



def save_lineage_metadata(artifact_dir: str, metadata: Dict) -> str:
    artifact_dir = _norm(artifact_dir)
    os.makedirs(artifact_dir, exist_ok=True)
    path = os.path.join(artifact_dir, LINEAGE_FILENAME)
    with open(path, "w") as f:
        json.dump(metadata, f, indent=2)
    return path



def merge_lora_adapters(model, lora_paths: List[str]):
    if not lora_paths:
        return model

    from peft import PeftModel

    merged_model = model
    for lora_path in _dedupe_paths(lora_paths):
        if not has_lora_adapter(lora_path):
            raise FileNotFoundError(
                f"LoRA adapter metadata not found in artifact directory: {lora_path}"
            )
        merged_model = PeftModel.from_pretrained(merged_model, lora_path)
        merged_model = merged_model.merge_and_unload()
    return merged_model
