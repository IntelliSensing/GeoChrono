"""
OTTC + C2F Injection Wrapper for Qwen3VL.

Monkey-patches Qwen3VLModel.forward() to insert OTTC processing between
get_image_features() and the cat + masked_scatter step, with optional
Coarse-to-Fine (C2F) post-ViT token compression.

Injection flow (OTTC-only):
    inputs_embeds = embed(input_ids)
    image_embeds = get_image_features(...)
    text_embeds = extract_text(inputs_embeds)
    image_embeds = OTTC(image_embeds, thw, text_embeds)
    image_embeds = cat(image_embeds)
    masked_scatter ...
    position_ids, rope_deltas = ...
    outputs = language_model(...)

Injection flow (C2F + OTTC):
    inputs_embeds = embed(input_ids)
    image_embeds = get_image_features(...)    # ViT always runs first
    text_embeds = extract_text(inputs_embeds)
    mixed_embeds = C2F(image_embeds, text_embeds, h_f, w_f)  # post-ViT compression
    enhanced = OTTC(mixed_embeds, thw, text_embeds, skip_spatial_conv=True)
    trim_placeholders(inputs_embeds, input_ids, labels)
    manual masked_scatter
    position_ids = get_rope_index_c2f(...)
    outputs = language_model(...)
"""

import torch
import torch.nn as nn
from typing import Optional, Union, List

try:
    from .ottc_module import OTTCModule
    from .c2f_rope import get_rope_index_c2f
except ImportError:
    from ottc_module import OTTCModule
    from c2f_rope import get_rope_index_c2f


def inject_ottc(model, ottc_config: dict, c2f_module=None) -> None:
    """
    Inject an OTTC module into a loaded Qwen3VL model, optionally with C2F.

    1. Creates OTTCModule and registers it via add_module (DeepSpeed/PEFT compatible).
    2. Optionally registers C2FModule as model.c2f.
    3. Saves original model.model.forward reference.
    4. Replaces model.model.forward with patched version.

    Args:
        model: Qwen3VLForConditionalGeneration instance.
        ottc_config: dict with keys:
            - d_model (int): hidden dimension (must match LLM hidden size)
            - num_heads (int, default 8)
            - num_layers (int, default 1)
            - dropout (float, default 0.0)
        c2f_module: Optional C2FModule instance. If provided, registered as model.c2f.
    """
    d_model = ottc_config["d_model"]
    num_heads = ottc_config.get("num_heads", 8)
    num_layers = ottc_config.get("num_layers", 1)
    dropout = ottc_config.get("dropout", 0.0)
    spatial_kernel_size = ottc_config.get("spatial_kernel_size", 3)
    use_gate = ottc_config.get("use_gate", True)

    # Create the OTTC module
    ottc_module = OTTCModule(
        d_model=d_model,
        num_heads=num_heads,
        num_layers=num_layers,
        dropout=dropout,
        spatial_kernel_size=spatial_kernel_size,
        use_gate=use_gate,
    )

    # Register as a sub-module of the top-level model so DeepSpeed/PEFT can track it
    model.add_module("ottc", ottc_module)

    # Optionally register C2F module
    if c2f_module is not None:
        model.add_module("c2f", c2f_module)

    model._c2f_forward_labels = None
    model._disable_c2f_for_profile = False
    model._last_c2f_profile = None

    # Get the spatial merge size from the vision config
    spatial_merge_size = model.config.vision_config.spatial_merge_size

    # Token IDs for extracting text embeddings
    image_token_id = model.config.image_token_id
    video_token_id = model.config.video_token_id

    # Save original forward
    inner_model = model.model  # Qwen3VLModel
    _original_forward = inner_model.forward

    def _patched_forward(
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        pixel_values=None,
        pixel_values_videos=None,
        image_grid_thw=None,
        video_grid_thw=None,
        cache_position=None,
        **kwargs,
    ):
        """
        Patched Qwen3VLModel.forward() with OTTC + optional C2F injection.
        """
        if pixel_values is not None:
            model._last_c2f_profile = None

        # Pop image_groups before any processing
        image_groups = kwargs.pop('image_groups', None)
        if image_groups is None:
            image_groups = getattr(model, '_pending_image_groups', None)
            if image_groups is not None:
                model._pending_image_groups = None  # consume once

        from transformers.cache_utils import Cache
        from transformers.utils import is_torchdynamo_compiling

        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if inputs_embeds is None:
            inputs_embeds = inner_model.get_input_embeddings()(input_ids)

        # --- Determine if C2F path is active ---
        disable_c2f_for_profile = getattr(model, "_disable_c2f_for_profile", False)
        has_c2f = (
            not disable_c2f_for_profile
            and hasattr(model, 'c2f')
            and model.c2f is not None
            and pixel_values is not None
            and image_grid_thw is not None
        )

        # --- OTTC injection for images ---
        image_mask = None
        deepstack_image_embeds = None
        c2f_metadata_list = None
        original_labels = getattr(model, '_c2f_forward_labels', None)
        original_seq_len = None
        original_visual_counts = None
        c2f_status = "absent"

        if pixel_values is not None:
            original_seq_len = int(input_ids.shape[1]) if input_ids is not None else int(inputs_embeds.shape[1])
            # ViT pass always executes (same for both C2F and non-C2F paths)
            image_embeds, deepstack_image_embeds = inner_model.get_image_features(
                pixel_values, image_grid_thw
            )
            original_visual_counts = [int(embed.shape[0]) for embed in image_embeds]

            if has_c2f:
                # === C2F post-ViT compression path ===
                text_embeds = _extract_text_embeds(
                    input_ids, inputs_embeds, image_token_id, video_token_id,
                    labels=original_labels,
                )

                if image_groups is not None and len(image_groups) > 1:
                    # === Multi-region: independent C2F + OTTC per group ===
                    all_mixed_embeds = []
                    c2f_metadata_list = []
                    offset = 0
                    c2f_failed = False

                    for group_size in image_groups:
                        group_embeds = image_embeds[offset:offset + group_size]
                        group_thw = image_grid_thw[offset:offset + group_size]
                        h_f_g = group_thw[0, 1].item() // spatial_merge_size
                        w_f_g = group_thw[0, 2].item() // spatial_merge_size

                        c2f_result = model.c2f(group_embeds, text_embeds, h_f_g, w_f_g)
                        if c2f_result is None:
                            c2f_failed = True
                            break

                        mixed_g, sel_mask_g, h_c_g, w_c_g, bs_g, _ = c2f_result
                        mixed_g = model.ottc(
                            mixed_g, group_thw, text_embeds, spatial_merge_size,
                            skip_spatial_conv=True,
                        )

                        all_mixed_embeds.extend(mixed_g)
                        for i in range(group_size):
                            c2f_metadata_list.append({
                                'selection_mask': sel_mask_g,
                                'h_c': h_c_g, 'w_c': w_c_g,
                                'r_h': bs_g, 'r_w': bs_g,
                                'n_mixed': mixed_g[i].shape[0],
                            })
                        offset += group_size

                    if c2f_failed:
                        has_c2f = False
                        c2f_status = "fallback"
                        c2f_metadata_list = None  # discard partial metadata
                    else:
                        mixed_embeds = tuple(all_mixed_embeds)
                        c2f_status = "active"

                else:
                    # === Single-region: existing logic ===
                    h_f = image_grid_thw[0, 1].item() // spatial_merge_size
                    w_f = image_grid_thw[0, 2].item() // spatial_merge_size

                    c2f_result = model.c2f(image_embeds, text_embeds, h_f, w_f)

                    if c2f_result is None:
                        has_c2f = False
                        c2f_status = "fallback"
                    else:
                        mixed_embeds, sel_mask, h_c, w_c, block_size, scores = c2f_result
                        mixed_embeds = model.ottc(
                            mixed_embeds, image_grid_thw, text_embeds, spatial_merge_size,
                            skip_spatial_conv=True,
                        )
                        c2f_metadata_list = []
                        for img_idx in range(len(mixed_embeds)):
                            c2f_metadata_list.append({
                                'selection_mask': sel_mask,
                                'h_c': h_c, 'w_c': w_c,
                                'r_h': block_size, 'r_w': block_size,
                                'n_mixed': mixed_embeds[img_idx].shape[0],
                            })
                        c2f_status = "active"

                # Common post-processing (trim + scatter + force position recompute)
                if has_c2f:
                    deepstack_image_embeds = None
                    n_mixed_per_image = [emb.shape[0] for emb in mixed_embeds]

                    inputs_embeds, input_ids, _, attention_mask, c2f_keep_indices = \
                        _trim_image_placeholders(
                            inputs_embeds, input_ids, image_token_id,
                            image_grid_thw, n_mixed_per_image,
                            labels=None,
                            attention_mask=attention_mask,
                            spatial_merge_size=spatial_merge_size,
                        )
                    model._c2f_keep_indices = c2f_keep_indices

                    image_embeds_cat = torch.cat(list(mixed_embeds), dim=0).to(
                        inputs_embeds.device, inputs_embeds.dtype
                    )
                    image_mask = (input_ids == image_token_id).unsqueeze(-1).expand_as(inputs_embeds)
                    inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds_cat)

                    model._last_c2f_profile = _build_profile_payload(
                        has_c2f=True,
                        status=c2f_status,
                        requested_topk=getattr(model.c2f, "topk", None),
                        block_size=getattr(model.c2f, "block_size", None),
                        original_seq_len=original_seq_len,
                        trimmed_seq_len=int(input_ids.shape[1]),
                        original_visual_counts=original_visual_counts,
                        mixed_visual_counts=n_mixed_per_image,
                        c2f_metadata_list=c2f_metadata_list,
                    )

                    position_ids = None

            if not has_c2f:
                # === Original OTTC path (no C2F or C2F fallback) ===
                # image_embeds already computed above from ViT pass
                if disable_c2f_for_profile and hasattr(model, "c2f") and model.c2f is not None:
                    c2f_status = "disabled"

                # Extract text embeddings for cross-attention (detached)
                text_embeds = _extract_text_embeds(
                    input_ids, inputs_embeds, image_token_id, video_token_id,
                    labels=original_labels,
                )

                # Apply OTTC (per-group for cross-view, all-at-once for single-region)
                if image_groups is not None and len(image_groups) > 1:
                    all_embeds_out = []
                    offset = 0
                    for group_size in image_groups:
                        group_embeds = image_embeds[offset:offset + group_size]
                        group_thw = image_grid_thw[offset:offset + group_size]
                        group_out = model.ottc(
                            group_embeds, group_thw, text_embeds, spatial_merge_size
                        )
                        all_embeds_out.extend(group_out)
                        offset += group_size
                    image_embeds = tuple(all_embeds_out)
                else:
                    image_embeds = model.ottc(
                        image_embeds, image_grid_thw, text_embeds, spatial_merge_size
                    )

                # Continue original flow: cat -> masked_scatter
                image_embeds_cat = torch.cat(image_embeds, dim=0).to(
                    inputs_embeds.device, inputs_embeds.dtype
                )
                image_mask, _ = inner_model.get_placeholder_mask(
                    input_ids, inputs_embeds=inputs_embeds, image_features=image_embeds_cat
                )
                inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds_cat)

                model._last_c2f_profile = _build_profile_payload(
                    has_c2f=False,
                    status=c2f_status,
                    requested_topk=getattr(model.c2f, "topk", None)
                    if hasattr(model, "c2f") and model.c2f is not None else None,
                    block_size=getattr(model.c2f, "block_size", None)
                    if hasattr(model, "c2f") and model.c2f is not None else None,
                    original_seq_len=original_seq_len,
                    trimmed_seq_len=int(input_ids.shape[1]),
                    original_visual_counts=original_visual_counts,
                    mixed_visual_counts=[int(embed.shape[0]) for embed in image_embeds],
                    c2f_metadata_list=None,
                )

        # --- Video processing (unchanged, no OTTC) ---
        video_mask = None
        deepstack_video_embeds = None
        if pixel_values_videos is not None:
            video_embeds, deepstack_video_embeds = inner_model.get_video_features(
                pixel_values_videos, video_grid_thw
            )
            video_embeds_cat = torch.cat(video_embeds, dim=0).to(
                inputs_embeds.device, inputs_embeds.dtype
            )
            _, video_mask = inner_model.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, video_features=video_embeds_cat
            )
            inputs_embeds = inputs_embeds.masked_scatter(video_mask, video_embeds_cat)

        # --- Aggregate visual_pos_masks and deepstack_visual_embeds ---
        visual_pos_masks = None
        deepstack_visual_embeds = None
        if image_mask is not None and video_mask is not None:
            image_mask_1d = image_mask[..., 0]
            video_mask_1d = video_mask[..., 0]
            visual_pos_masks = image_mask_1d | video_mask_1d
            if deepstack_image_embeds is not None and deepstack_video_embeds is not None:
                deepstack_visual_embeds = []
                image_mask_joint = image_mask_1d[visual_pos_masks]
                video_mask_joint = video_mask_1d[visual_pos_masks]
                for img_embed, vid_embed in zip(deepstack_image_embeds, deepstack_video_embeds):
                    embed_joint = img_embed.new_zeros(
                        visual_pos_masks.sum(), img_embed.shape[-1]
                    ).to(img_embed.device)
                    embed_joint[image_mask_joint, :] = img_embed
                    embed_joint[video_mask_joint, :] = vid_embed
                    deepstack_visual_embeds.append(embed_joint)
            else:
                deepstack_visual_embeds = deepstack_video_embeds
        elif image_mask is not None:
            image_mask_1d = image_mask[..., 0]
            visual_pos_masks = image_mask_1d
            deepstack_visual_embeds = deepstack_image_embeds
        elif video_mask is not None:
            video_mask_1d = video_mask[..., 0]
            visual_pos_masks = video_mask_1d
            deepstack_visual_embeds = deepstack_video_embeds

        # --- Position IDs ---
        if position_ids is None:
            attention_mask_tensor = (
                attention_mask
                if not isinstance(attention_mask, dict)
                else attention_mask["full_attention"]
            )
            if attention_mask_tensor is not None and attention_mask_tensor.ndim == 4:
                attention_mask_tensor = torch.diagonal(
                    attention_mask_tensor[:, 0], dim1=1, dim2=2
                )
                if attention_mask_tensor.dtype.is_floating_point:
                    attention_mask_tensor = (
                        attention_mask_tensor
                        / torch.finfo(attention_mask_tensor.dtype).min
                    )
                    attention_mask_tensor = (1.0 - attention_mask_tensor).int()

            prefill_compiled_stage = is_torchdynamo_compiling() and (
                (input_ids is not None and input_ids.shape[1] != 1)
                or (inputs_embeds is not None and inputs_embeds.shape[1] != 1)
            )
            prefill_noncompiled_stage = not is_torchdynamo_compiling() and (
                (cache_position is not None and cache_position[0] == 0)
                or (past_key_values is None or past_key_values.get_seq_length() == 0)
            )
            if (
                prefill_compiled_stage or prefill_noncompiled_stage
            ) or inner_model.rope_deltas is None:
                if c2f_metadata_list is not None:
                    # C2F path: use custom mRoPE
                    position_ids, rope_deltas = get_rope_index_c2f(
                        spatial_merge_size=spatial_merge_size,
                        input_ids=input_ids,
                        image_grid_thw_fine=image_grid_thw,
                        c2f_metadata=c2f_metadata_list,
                        video_grid_thw=video_grid_thw,
                        attention_mask=None,
                    )
                else:
                    # Standard path
                    position_ids, rope_deltas = inner_model.get_rope_index(
                        input_ids,
                        image_grid_thw,
                        video_grid_thw,
                        attention_mask=attention_mask_tensor,
                    )
                inner_model.rope_deltas = rope_deltas
            else:
                batch_size, seq_length, _ = inputs_embeds.shape
                delta = (
                    (cache_position[0] + inner_model.rope_deltas).to(
                        inputs_embeds.device
                    )
                    if cache_position is not None
                    else 0
                )
                position_ids = torch.arange(seq_length, device=inputs_embeds.device)
                position_ids = position_ids.view(1, -1).expand(batch_size, -1)
                if cache_position is not None:
                    delta = delta.repeat_interleave(
                        batch_size // delta.shape[0], dim=0
                    )
                position_ids = position_ids.add(delta)
                position_ids = position_ids.unsqueeze(0).expand(3, -1, -1)

        # --- Language model (same as original) ---
        from transformers.models.qwen3_vl.modeling_qwen3_vl import (
            Qwen3VLModelOutputWithPast,
        )

        outputs = inner_model.language_model(
            input_ids=None,
            position_ids=position_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            cache_position=cache_position,
            visual_pos_masks=visual_pos_masks,
            deepstack_visual_embeds=deepstack_visual_embeds,
            **kwargs,
        )

        return Qwen3VLModelOutputWithPast(
            last_hidden_state=outputs.last_hidden_state,
            past_key_values=outputs.past_key_values,
            rope_deltas=inner_model.rope_deltas,
        )

    # Replace inner forward
    inner_model.forward = _patched_forward

    # --- Also patch outer forward (Qwen3VLForConditionalGeneration.forward) ---
    # Labels are consumed at the outer level for loss computation.
    # After C2F trims the sequence, labels must be trimmed too.
    _original_outer_forward = model.forward

    def _patched_outer_forward(**kwargs):
        # Reset side channels
        model._c2f_keep_indices = None

        labels = kwargs.pop('labels', None)
        num_items_in_batch = kwargs.pop('num_items_in_batch', None)
        model._c2f_forward_labels = labels

        try:
            # Call original forward WITHOUT labels (skip its internal loss)
            outputs = _original_outer_forward(labels=None, **kwargs)
        finally:
            model._c2f_forward_labels = None

        # Compute loss ourselves, trimming labels if C2F was active
        if labels is not None:
            original_valid_labels = labels.ne(-100).sum()
            keep_indices = getattr(model, '_c2f_keep_indices', None)
            if keep_indices is not None:
                labels = labels[:, keep_indices]

            logits = outputs.logits if hasattr(outputs, "logits") else outputs[0]
            if logits.shape[:2] != labels.shape:
                raise ValueError(
                    "Loss path shape mismatch after C2F trim: "
                    f"logits[:2]={tuple(logits.shape[:2])}, "
                    f"labels={tuple(labels.shape)}, "
                    f"keep_indices={'set' if keep_indices is not None else 'none'}"
                )

            valid_labels = labels.ne(-100).sum()
            if valid_labels.item() == 0:
                raise ValueError(
                    "C2F-trimmed batch contains no valid labels: "
                    f"original_valid_labels={int(original_valid_labels.item())}, "
                    f"trimmed_seq_len={labels.shape[1]}, "
                    f"keep_indices={'set' if keep_indices is not None else 'none'}"
                )
            if (
                keep_indices is not None
                and valid_labels.item() != original_valid_labels.item()
            ):
                raise ValueError(
                    "C2F trim changed valid label count: "
                    f"before={int(original_valid_labels.item())}, "
                    f"after={int(valid_labels.item())}, "
                    f"trimmed_seq_len={labels.shape[1]}"
                )

            vocab_size = getattr(model.config, 'vocab_size', None) or model.config.text_config.vocab_size
            effective_num_items = (
                num_items_in_batch if num_items_in_batch is not None else valid_labels
            )
            loss = model.loss_function(
                logits=logits, labels=labels,
                vocab_size=vocab_size,
                num_items_in_batch=effective_num_items,
            )
            if not torch.isfinite(loss):
                raise ValueError(
                    "Non-finite loss after C2F trim: "
                    f"loss={loss.detach().float().item()}, "
                    f"valid_labels={int(valid_labels.item())}, "
                    f"logits_shape={tuple(logits.shape)}, "
                    f"labels_shape={tuple(labels.shape)}"
                )
            # Replace the None loss in outputs
            if hasattr(outputs, "__setitem__"):
                outputs["loss"] = loss
            else:
                outputs = (loss,) + outputs

        return outputs

    model.forward = _patched_outer_forward


def _extract_text_embeds(
    input_ids: torch.Tensor,
    inputs_embeds: torch.Tensor,
    image_token_id: int,
    video_token_id: int,
    labels: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Extract text-only embeddings from the input sequence.

    During training, if labels are available, only prompt-side text tokens
    (labels == -100) are used so OTTC/C2F do not condition on ground-truth
    answer tokens. At inference labels are absent, so all text tokens are used.

    Args:
        input_ids: [B, seq_len]
        inputs_embeds: [B, seq_len, D]
        image_token_id: token ID for image placeholders
        video_token_id: token ID for video placeholders
        labels: optional [B, seq_len] labels tensor used to mask answer tokens.

    Returns:
        text_embeds: [B, L_text, D] (padded for B > 1) — detached.
    """
    text_mask = (input_ids != image_token_id) & (input_ids != video_token_id)
    prompt_mask = None
    if labels is not None and labels.shape == input_ids.shape:
        prompt_mask = text_mask & labels.eq(-100)

    if input_ids.shape[0] == 1:
        active_mask = text_mask[0]
        if prompt_mask is not None and prompt_mask[0].any():
            active_mask = prompt_mask[0]
        text_embeds = inputs_embeds[0, active_mask].unsqueeze(0).detach()
    else:
        batch_text = []
        max_len = 0
        for b in range(input_ids.shape[0]):
            active_mask = text_mask[b]
            if prompt_mask is not None and prompt_mask[b].any():
                active_mask = prompt_mask[b]
            t = inputs_embeds[b, active_mask]
            batch_text.append(t)
            max_len = max(max_len, t.shape[0])

        D = inputs_embeds.shape[-1]
        padded = inputs_embeds.new_zeros(input_ids.shape[0], max_len, D)
        for b, t in enumerate(batch_text):
            padded[b, : t.shape[0]] = t
        text_embeds = padded.detach()

    return text_embeds


def _build_profile_payload(
    has_c2f: bool,
    status: str,
    requested_topk: Optional[int],
    block_size: Optional[int],
    original_seq_len: Optional[int],
    trimmed_seq_len: Optional[int],
    original_visual_counts: Optional[List[int]],
    mixed_visual_counts: Optional[List[int]],
    c2f_metadata_list: Optional[List[dict]],
) -> dict:
    """Build a lightweight profile summary for the most recent prefill."""
    original_visual_counts = original_visual_counts or []
    mixed_visual_counts = mixed_visual_counts or []

    selected_blocks = None
    effective_topk = None
    coarse_block_count = None
    if c2f_metadata_list:
        first_meta = c2f_metadata_list[0]
        selection_mask = first_meta.get("selection_mask")
        if selection_mask is not None:
            selected_blocks = int(selection_mask.sum().item())
            effective_topk = selected_blocks
            coarse_block_count = int(selection_mask.numel())

    return {
        "has_c2f": bool(has_c2f),
        "status": status,
        "requested_topk": int(requested_topk) if requested_topk is not None else None,
        "effective_topk": effective_topk,
        "selected_blocks": selected_blocks,
        "coarse_block_count": coarse_block_count,
        "block_size": int(block_size) if block_size is not None else None,
        "num_frames": len(original_visual_counts),
        "original_visual_tokens": int(sum(original_visual_counts)),
        "mixed_visual_tokens": int(sum(mixed_visual_counts)),
        "per_image_original_tokens": [int(v) for v in original_visual_counts],
        "per_image_n_mixed": [int(v) for v in mixed_visual_counts],
        "original_seq_len": int(original_seq_len) if original_seq_len is not None else None,
        "trimmed_seq_len": int(trimmed_seq_len) if trimmed_seq_len is not None else None,
    }


def _trim_image_placeholders(
    inputs_embeds: torch.Tensor,
    input_ids: torch.Tensor,
    image_token_id: int,
    image_grid_thw: torch.Tensor,
    n_mixed_per_image: List[int],
    labels: Optional[torch.Tensor] = None,
    attention_mask=None,
    spatial_merge_size: int = 2,
) -> tuple:
    """
    Trim excess image placeholder tokens from inputs_embeds, input_ids, and labels.

    After C2F, each image has N_mixed tokens instead of the original N_fine tokens.
    N_mixed < N_fine (because unselected blocks occupy 1 token instead of block_size^2).
    The data pipeline allocated N_fine placeholders per image; we trim the excess.

    Works by finding each contiguous block of image_token_id in input_ids and
    keeping only the first n_mixed tokens of each block.

    Args:
        inputs_embeds: [B, seq_len, D]
        input_ids: [B, seq_len]
        image_token_id: Token ID for image placeholders.
        image_grid_thw: [num_images, 3] fine grid_thw.
        n_mixed_per_image: List of N_mixed per image.
        labels: [B, seq_len] or None.
        attention_mask: Attention mask (may be cumsum tensor for packed data).
        spatial_merge_size: Spatial merge factor.

    Returns:
        (trimmed_inputs_embeds, trimmed_input_ids, trimmed_labels,
         trimmed_attention_mask, keep_indices)
    """
    B = input_ids.shape[0]
    assert B == 1, "C2F trim only supports B=1 (data_flatten mode)"

    ids = input_ids[0]  # [seq_len]
    seq_len = ids.shape[0]

    # Find contiguous blocks of image tokens
    is_image = (ids == image_token_id)

    # Compute original N_fine per image from grid_thw
    n_fine_per_image = []
    for img_idx in range(image_grid_thw.shape[0]):
        t = image_grid_thw[img_idx, 0].item()
        h = image_grid_thw[img_idx, 1].item() // spatial_merge_size
        w = image_grid_thw[img_idx, 2].item() // spatial_merge_size
        n_fine_per_image.append(t * h * w)

    # Build list of indices to keep
    keep_indices = []
    img_counter = 0
    pos = 0

    while pos < seq_len:
        if is_image[pos]:
            # Found start of an image block
            block_start = pos
            while pos < seq_len and is_image[pos]:
                pos += 1
            block_end = pos  # exclusive
            block_len = block_end - block_start

            if img_counter < len(n_mixed_per_image):
                n_keep = n_mixed_per_image[img_counter]
            else:
                n_keep = block_len  # safety: keep all

            # Keep only the first n_keep tokens of this block
            for idx in range(block_start, block_start + min(n_keep, block_len)):
                keep_indices.append(idx)

            img_counter += 1
        else:
            keep_indices.append(pos)
            pos += 1

    keep_indices = torch.tensor(keep_indices, device=input_ids.device, dtype=torch.long)

    trimmed_input_ids = input_ids[:, keep_indices]  # [1, new_len]
    trimmed_inputs_embeds = inputs_embeds[:, keep_indices, :]  # [1, new_len, D]

    trimmed_labels = None
    if labels is not None:
        trimmed_labels = labels[:, keep_indices]

    # Handle attention_mask for packed data (cumsum format)
    trimmed_attention_mask = attention_mask
    if attention_mask is not None and not isinstance(attention_mask, dict):
        if attention_mask.ndim == 1:
            # Cumsum format: [0, len1, len1+len2, ...] -- need to adjust lengths
            # For B=1 single sequence: the total length changed
            total_removed = seq_len - len(keep_indices)
            if attention_mask.shape[0] == 2:
                # Simple case: [0, original_len]
                trimmed_attention_mask = torch.tensor(
                    [0, len(keep_indices)],
                    dtype=attention_mask.dtype,
                    device=attention_mask.device,
                )
            else:
                # Multi-sequence packed: distribute the trimming
                trimmed_attention_mask = torch.tensor(
                    [0, len(keep_indices)],
                    dtype=attention_mask.dtype,
                    device=attention_mask.device,
                )
        elif attention_mask.ndim == 2:
            trimmed_attention_mask = attention_mask[:, keep_indices]

    return trimmed_inputs_embeds, trimmed_input_ids, trimmed_labels, trimmed_attention_mask, keep_indices
