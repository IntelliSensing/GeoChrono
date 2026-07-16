"""
OTTC Injection Wrapper for Qwen3VL.

Monkey-patches Qwen3VLModel.forward() to insert OTTC processing between
get_image_features() and the cat + masked_scatter step.

Injection flow:
    inputs_embeds = embed(input_ids)
    image_embeds = get_image_features(...)
    text_embeds = extract_text(inputs_embeds)           ← NEW
    image_embeds = OTTC(image_embeds, thw, text_embeds) ← NEW
    image_embeds = cat(image_embeds)                    (original)
    masked_scatter ...                                  (original)
    position_ids, rope_deltas = ...                     (original)
    outputs = language_model(...)                       (original)
"""

import torch
import torch.nn as nn
from typing import Optional, Union

try:
    from .ottc_module import OTTCModule
except ImportError:
    from ottc_module import OTTCModule


def inject_ottc(model, ottc_config: dict) -> None:
    """
    Inject an OTTC module into a loaded Qwen3VL model.

    1. Creates OTTCModule and registers it via add_module (DeepSpeed/PEFT compatible).
    2. Saves original model.model.forward reference.
    3. Replaces model.model.forward with patched version.

    Args:
        model: Qwen3VLForConditionalGeneration instance.
        ottc_config: dict with keys:
            - d_model (int): hidden dimension (must match LLM hidden size)
            - num_heads (int, default 8)
            - num_layers (int, default 1)
            - dropout (float, default 0.0)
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
        Patched Qwen3VLModel.forward() with OTTC injection.

        The key change: after get_image_features returns image_embeds tuple,
        we run OTTC on it before concatenation + masked_scatter.

        The rest of the forward pass (position_ids, language_model call) is
        delegated to the original forward by passing inputs_embeds directly
        (with pixel_values=None to skip the original image processing).
        """
        # Pop image_groups before any processing — MUST happen before language_model(**kwargs)
        # Two sources: (1) kwargs from training forward, (2) model attribute from generate()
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

        # --- OTTC injection for images ---
        image_mask = None
        if pixel_values is not None:
            image_embeds, deepstack_image_embeds = inner_model.get_image_features(
                pixel_values, image_grid_thw
            )

            # Extract text embeddings for cross-attention (detached)
            text_embeds = _extract_text_embeds(
                input_ids, inputs_embeds, image_token_id, video_token_id
            )

            # Apply OTTC (per-group for cross-view, all-at-once for single-region)
            if image_groups is not None and len(image_groups) > 1:
                # Cross-view: process each region independently through OTTC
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
                # Single region (or no metadata): process all together (unchanged)
                image_embeds = model.ottc(
                    image_embeds, image_grid_thw, text_embeds, spatial_merge_size
                )

            # Continue original flow: cat → masked_scatter
            image_embeds_cat = torch.cat(image_embeds, dim=0).to(
                inputs_embeds.device, inputs_embeds.dtype
            )
            image_mask, _ = inner_model.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, image_features=image_embeds_cat
            )
            inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds_cat)

        # --- Video processing (unchanged, no OTTC) ---
        video_mask = None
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
        elif image_mask is not None:
            image_mask_1d = image_mask[..., 0]
            visual_pos_masks = image_mask_1d
            deepstack_visual_embeds = deepstack_image_embeds
        elif video_mask is not None:
            video_mask_1d = video_mask[..., 0]
            visual_pos_masks = video_mask_1d
            deepstack_visual_embeds = deepstack_video_embeds

        # --- Position IDs (same as original) ---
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

    # Replace forward
    inner_model.forward = _patched_forward


def _extract_text_embeds(
    input_ids: torch.Tensor,
    inputs_embeds: torch.Tensor,
    image_token_id: int,
    video_token_id: int,
) -> torch.Tensor:
    """
    Extract text-only embeddings from the input sequence.

    Creates a [1, L_text, D] tensor containing only non-visual token embeddings,
    detached from the computation graph (text serves as fixed semantic context).

    Args:
        input_ids: [B, seq_len]
        inputs_embeds: [B, seq_len, D]
        image_token_id: token ID for image placeholders
        video_token_id: token ID for video placeholders

    Returns:
        text_embeds: [1, L_text, D] — detached.
    """
    # Build mask for text tokens
    text_mask = (input_ids != image_token_id) & (input_ids != video_token_id)

    # For B=1 (training with data_flatten / packing uses B=1)
    if input_ids.shape[0] == 1:
        text_embeds = inputs_embeds[0, text_mask[0]].unsqueeze(0).detach()
    else:
        # For B>1: pad to max text length across the batch
        batch_text = []
        max_len = 0
        for b in range(input_ids.shape[0]):
            t = inputs_embeds[b, text_mask[b]]
            batch_text.append(t)
            max_len = max(max_len, t.shape[0])

        D = inputs_embeds.shape[-1]
        padded = inputs_embeds.new_zeros(input_ids.shape[0], max_len, D)
        for b, t in enumerate(batch_text):
            padded[b, : t.shape[0]] = t
        text_embeds = padded.detach()

    return text_embeds
