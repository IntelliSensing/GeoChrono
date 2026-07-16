"""
Mixed-granularity mRoPE position encoding for Coarse-to-Fine tokens.

Core idea:
  - Coarse tokens: position set to the geometric center of their coverage area
    in the fine grid coordinate system.
  - Fine tokens: retain original fine-grid coordinates.
  - This lets the LLM's mRoPE naturally understand the "jigsaw" spatial layout.

Functions:
  - compute_c2f_mrope_for_image: Per-image 3D position IDs for mixed tokens.
  - get_rope_index_c2f: Full sequence position ID computation (replaces get_rope_index_3).
"""

import torch
from typing import Dict, List, Optional, Tuple


def compute_c2f_mrope_for_image(
    selection_mask: torch.Tensor,
    h_c: int,
    w_c: int,
    r_h: int,
    r_w: int,
    st_idx: int,
) -> Tuple[torch.Tensor, int]:
    """
    Compute 3D mRoPE position IDs for a single C2F-processed image.

    Args:
        selection_mask: [S_c] binary mask (1 = fine-grained).
        h_c: Coarse merged grid height.
        w_c: Coarse merged grid width.
        r_h: Height refinement ratio (merged fine / merged coarse).
        r_w: Width refinement ratio (merged fine / merged coarse).
        st_idx: Starting position index (continues from preceding text).

    Returns:
        pos_ids: [3, N_mixed] position IDs for (t, h, w) dimensions.
        N_mixed: Total number of mixed tokens for this image.
    """
    t_positions = []
    h_positions = []
    w_positions = []

    for i in range(h_c):
        for j in range(w_c):
            flat_idx = i * w_c + j
            is_fine = selection_mask[flat_idx].item() > 0.5

            if is_fine:
                # Fine tokens: retain original fine-grid coordinates
                for fi in range(r_h):
                    for fj in range(r_w):
                        t_positions.append(0)  # Qwen3VL image temporal dim = 0
                        h_positions.append(i * r_h + fi)
                        w_positions.append(j * r_w + fj)
            else:
                # Coarse token: geometric center of coverage area
                t_positions.append(0)
                h_positions.append(round(i * r_h + (r_h - 1) / 2))
                w_positions.append(round(j * r_w + (r_w - 1) / 2))

    N_mixed = len(t_positions)

    # Build [3, N_mixed] tensor
    pos_ids = torch.stack([
        torch.tensor(t_positions, dtype=torch.long),
        torch.tensor(h_positions, dtype=torch.long),
        torch.tensor(w_positions, dtype=torch.long),
    ], dim=0)  # [3, N_mixed]

    # Offset: add st_idx to make positions globally unique in the sequence
    pos_ids = pos_ids + st_idx

    return pos_ids, N_mixed


def get_rope_index_c2f(
    spatial_merge_size: Optional[int] = 2,
    input_ids: Optional[torch.LongTensor] = None,
    image_grid_thw_fine: Optional[torch.LongTensor] = None,
    c2f_metadata: Optional[List[Dict]] = None,
    video_grid_thw: Optional[torch.LongTensor] = None,
    second_per_grid_ts: Optional[torch.Tensor] = None,
    attention_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute mRoPE position IDs for sequences containing C2F mixed-resolution tokens.

    This replaces get_rope_index_3 when C2F is active. The key difference is that
    image token position IDs use compute_c2f_mrope_for_image instead of the
    standard uniform grid.

    For videos and text, behavior is identical to get_rope_index_3.

    Args:
        spatial_merge_size: Spatial merge factor (typically 2).
        input_ids: [B, seq_len] input token IDs (already trimmed by C2F).
        image_grid_thw_fine: [num_images, 3] FINE grid_thw (used for videos/fallback).
        c2f_metadata: List of dicts per image, each containing:
            - selection_mask: [S_c] binary mask
            - h_c, w_c: coarse merged grid dimensions
            - r_h, r_w: refinement ratios
            - n_mixed: number of mixed tokens for this image
        video_grid_thw: [num_videos, 3] grid_thw for videos.
        second_per_grid_ts: Temporal info for videos.
        attention_mask: [B, seq_len] attention mask.

    Returns:
        position_ids: [3, B, seq_len] mRoPE position IDs.
        mrope_position_deltas: [B, 1] position delta for decode-stage offset.
    """
    # Handle video grid splitting (same as get_rope_index_3)
    if video_grid_thw is not None:
        video_grid_thw = torch.repeat_interleave(
            video_grid_thw, video_grid_thw[:, 0], dim=0
        )
        video_grid_thw[:, 0] = 1

    image_token_id = 151655
    video_token_id = 151656
    vision_start_token_id = 151652

    mrope_position_deltas = []

    if input_ids is not None and (
        image_grid_thw_fine is not None or video_grid_thw is not None
    ):
        total_input_ids = input_ids
        if attention_mask is None:
            attention_mask = torch.ones_like(total_input_ids)

        position_ids = torch.ones(
            3,
            input_ids.shape[0],
            input_ids.shape[1],
            dtype=input_ids.dtype,
            device=input_ids.device,
        )

        image_index, video_index = 0, 0
        c2f_image_index = 0
        attention_mask = attention_mask.to(total_input_ids.device)

        for i, input_ids_row in enumerate(total_input_ids):
            input_ids_masked = input_ids_row[attention_mask[i] == 1]
            vision_start_indices = torch.argwhere(
                input_ids_masked == vision_start_token_id
            ).squeeze(1)
            vision_tokens = input_ids_masked[vision_start_indices + 1]
            image_nums = (vision_tokens == image_token_id).sum()
            video_nums = (vision_tokens == video_token_id).sum()

            input_tokens = input_ids_masked.tolist()
            llm_pos_ids_list: list = []
            st = 0
            remain_images, remain_videos = image_nums, video_nums

            for _ in range(image_nums + video_nums):
                # Find next image or video token
                if image_token_id in input_tokens and remain_images > 0:
                    ed_image = input_tokens.index(image_token_id, st)
                else:
                    ed_image = len(input_tokens) + 1
                if video_token_id in input_tokens and remain_videos > 0:
                    ed_video = input_tokens.index(video_token_id, st)
                else:
                    ed_video = len(input_tokens) + 1

                if ed_image < ed_video:
                    # --- Image: use C2F position encoding ---
                    remain_images -= 1
                    ed = ed_image

                    # Text before this image
                    text_len = ed - st
                    st_idx = (
                        llm_pos_ids_list[-1].max() + 1
                        if len(llm_pos_ids_list) > 0
                        else 0
                    )
                    llm_pos_ids_list.append(
                        torch.arange(text_len).view(1, -1).expand(3, -1) + st_idx
                    )

                    # C2F image position IDs
                    if c2f_metadata is not None and c2f_image_index < len(c2f_metadata):
                        meta = c2f_metadata[c2f_image_index]
                        c2f_image_index += 1
                        img_pos_ids, n_mixed = compute_c2f_mrope_for_image(
                            selection_mask=meta["selection_mask"],
                            h_c=meta["h_c"],
                            w_c=meta["w_c"],
                            r_h=meta["r_h"],
                            r_w=meta["r_w"],
                            st_idx=text_len + st_idx,
                        )
                        llm_pos_ids_list.append(img_pos_ids)
                        st = ed + n_mixed
                    else:
                        # Fallback: standard grid (shouldn't happen with C2F)
                        t, h, w = (
                            image_grid_thw_fine[image_index][0],
                            image_grid_thw_fine[image_index][1],
                            image_grid_thw_fine[image_index][2],
                        )
                        llm_grid_t = t.item()
                        llm_grid_h = h.item() // spatial_merge_size
                        llm_grid_w = w.item() // spatial_merge_size
                        t_index = (
                            torch.arange(llm_grid_t)
                            .view(-1, 1)
                            .expand(-1, llm_grid_h * llm_grid_w)
                            .flatten()
                        )
                        h_index = (
                            torch.arange(llm_grid_h)
                            .view(1, -1, 1)
                            .expand(llm_grid_t, -1, llm_grid_w)
                            .flatten()
                        )
                        w_index = (
                            torch.arange(llm_grid_w)
                            .view(1, 1, -1)
                            .expand(llm_grid_t, llm_grid_h, -1)
                            .flatten()
                        )
                        llm_pos_ids_list.append(
                            torch.stack([t_index, h_index, w_index])
                            + text_len + st_idx
                        )
                        st = ed + llm_grid_t * llm_grid_h * llm_grid_w

                    image_index += 1

                else:
                    # --- Video: standard grid (unchanged from get_rope_index_3) ---
                    t, h, w = (
                        video_grid_thw[video_index][0],
                        video_grid_thw[video_index][1],
                        video_grid_thw[video_index][2],
                    )
                    video_index += 1
                    remain_videos -= 1
                    ed = ed_video

                    llm_grid_t = t.item()
                    llm_grid_h = h.item() // spatial_merge_size
                    llm_grid_w = w.item() // spatial_merge_size
                    text_len = ed - st

                    st_idx = (
                        llm_pos_ids_list[-1].max() + 1
                        if len(llm_pos_ids_list) > 0
                        else 0
                    )
                    llm_pos_ids_list.append(
                        torch.arange(text_len).view(1, -1).expand(3, -1) + st_idx
                    )

                    t_index = (
                        torch.arange(llm_grid_t)
                        .view(-1, 1)
                        .expand(-1, llm_grid_h * llm_grid_w)
                        .flatten()
                    )
                    h_index = (
                        torch.arange(llm_grid_h)
                        .view(1, -1, 1)
                        .expand(llm_grid_t, -1, llm_grid_w)
                        .flatten()
                    )
                    w_index = (
                        torch.arange(llm_grid_w)
                        .view(1, 1, -1)
                        .expand(llm_grid_t, llm_grid_h, -1)
                        .flatten()
                    )
                    llm_pos_ids_list.append(
                        torch.stack([t_index, h_index, w_index])
                        + text_len + st_idx
                    )
                    st = ed + llm_grid_t * llm_grid_h * llm_grid_w

            # Trailing text
            if st < len(input_tokens):
                st_idx = (
                    llm_pos_ids_list[-1].max() + 1
                    if len(llm_pos_ids_list) > 0
                    else 0
                )
                text_len = len(input_tokens) - st
                llm_pos_ids_list.append(
                    torch.arange(text_len).view(1, -1).expand(3, -1) + st_idx
                )

            llm_positions = torch.cat(llm_pos_ids_list, dim=1).reshape(3, -1)
            position_ids[..., i, attention_mask[i] == 1] = llm_positions.to(
                position_ids.device
            )
            mrope_position_deltas.append(
                llm_positions.max() + 1 - len(total_input_ids[i])
            )

        mrope_position_deltas = torch.tensor(
            mrope_position_deltas, device=input_ids.device
        ).unsqueeze(1)
        return position_ids, mrope_position_deltas

    else:
        # No visual tokens: standard text-only position IDs
        if attention_mask is not None:
            position_ids = attention_mask.long().cumsum(-1) - 1
            position_ids.masked_fill_(attention_mask == 0, 1)
            position_ids = (
                position_ids.unsqueeze(0).expand(3, -1, -1).to(attention_mask.device)
            )
            max_position_ids = (
                position_ids.max(0, keepdim=False)[0].max(-1, keepdim=True)[0]
            )
            mrope_position_deltas = max_position_ids + 1 - attention_mask.shape[-1]
        else:
            position_ids = (
                torch.arange(input_ids.shape[1], device=input_ids.device)
                .view(1, 1, -1)
                .expand(3, input_ids.shape[0], -1)
            )
            mrope_position_deltas = torch.zeros(
                [input_ids.shape[0], 1],
                device=input_ids.device,
                dtype=input_ids.dtype,
            )

        return position_ids, mrope_position_deltas
