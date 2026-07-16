"""
Coarse-to-Fine (C2F) Module — Post-ViT Token Compression.

Architecture: ViT runs first on full fine images (global context preserved),
then C2F compresses tokens by keeping fine tokens for salient blocks and
mean-pooling others.

Flow:
  Fine ViT (full image) -> [T, h_f*w_f, D] with global context
        |
  spatial_conv (on regular h_f*w_f grid)
        |
  block_pool (h_f*w_f -> h_c*w_c for saliency scoring)
        |
  saliency scoring (question-guided or variance-only)
        |
  Gumbel Top-K selection -> selection_mask [S_c]
        |
  Token mixing:
    selected block: keep block_size^2 fine tokens
    unselected block: keep 1 coarse token (optionally with projection)
        |
  OTTC (skip_spatial_conv=True, irregular layout)
        |
  LLM
"""

import torch
import torch.nn as nn
from typing import Optional, Tuple

try:
    from .saliency_module import SaliencyModule
except ImportError:
    from saliency_module import SaliencyModule


class C2FModule(nn.Module):
    """
    Post-ViT Token Compression module.

    Receives ViT output tokens (with full global context), compresses them
    by keeping fine tokens for salient blocks and mean-pooling the rest.

    Args:
        d_model: Hidden dimension (must match LLM hidden size).
        num_heads: Attention heads for saliency cross-attention.
        topk: Number of blocks to keep at fine resolution.
        block_size: Spatial downsampling factor (block_size x block_size fine
                    tokens are pooled into one coarse token for unselected blocks).
        temperature_init: Initial Gumbel temperature.
        temperature_min: Minimum Gumbel temperature after annealing.
        dropout: Dropout rate.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int = 8,
        topk: int = 16,
        block_size: int = 2,
        temperature_init: float = 5.0,
        temperature_min: float = 0.5,
        dropout: float = 0.0,
        use_temporal_fusion: bool = False,
        temporal_fusion_hidden: int = 16,
        use_spatial_conv: bool = False,
        spatial_conv_kernel: int = 3,
        use_variance_only: bool = False,
        use_coarse_proj: bool = True,
    ):
        super().__init__()
        self.d_model = d_model
        self.topk = topk
        self.block_size = block_size
        self.use_spatial_conv = use_spatial_conv
        self.use_coarse_proj = use_coarse_proj

        self.saliency = SaliencyModule(
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout,
            temperature_init=temperature_init,
            temperature_min=temperature_min,
            use_temporal_fusion=use_temporal_fusion,
            temporal_fusion_hidden=temporal_fusion_hidden,
            variance_only=use_variance_only,
        )

        # Projection for pooled tokens (unselected positions).
        # Zero-initialized for identity start: x + coarse_proj(x) = x + 0 = x
        self.coarse_proj = nn.Linear(d_model, d_model)
        nn.init.zeros_(self.coarse_proj.weight)
        nn.init.zeros_(self.coarse_proj.bias)

        # Spatial depthwise conv on fine grid (applied before block pooling)
        if self.use_spatial_conv:
            self.spatial_norm = nn.LayerNorm(d_model)
            self.spatial_conv = nn.Conv2d(
                d_model, d_model,
                kernel_size=spatial_conv_kernel,
                padding=spatial_conv_kernel // 2,
                groups=d_model,
                bias=True,
            )
            nn.init.zeros_(self.spatial_conv.weight)
            nn.init.zeros_(self.spatial_conv.bias)

    def _apply_spatial_conv(self, stacked: torch.Tensor, h: int, w: int) -> torch.Tensor:
        """Apply depthwise spatial conv on regular grid."""
        T, S, D = stacked.shape
        normed = self.spatial_norm(stacked)
        x = normed.reshape(T, h, w, D).permute(0, 3, 1, 2)  # [T, D, h, w]
        x = self.spatial_conv(x)                                # [T, D, h, w]
        x = x.permute(0, 2, 3, 1).reshape(T, S, D)
        return stacked + x  # residual; step 0: x=0 -> identity

    def _block_pool(self, stacked: torch.Tensor, h_f: int, w_f: int) -> torch.Tensor:
        """
        Pool fine tokens into block-level representations via mean pooling.

        Args:
            stacked: [T, S_f, D] fine tokens.
            h_f, w_f: Fine grid spatial dimensions.

        Returns:
            [T, S_c, D] block-pooled tokens where S_c = (h_f//b) * (w_f//b).
        """
        T, S, D = stacked.shape
        b = self.block_size
        h_c, w_c = h_f // b, w_f // b
        x = stacked.reshape(T, h_f, w_f, D)
        # reshape -> [T, h_c, b, w_c, b, D] -> mean over block dims
        x = x.reshape(T, h_c, b, w_c, b, D).mean(dim=(2, 4))  # [T, h_c, w_c, D]
        return x.reshape(T, h_c * w_c, D)

    def forward(
        self,
        fine_embeds: tuple,
        text_embeds: torch.Tensor,
        h_f: int,
        w_f: int,
    ) -> Optional[tuple]:
        """
        Post-ViT token compression pipeline.

        Args:
            fine_embeds: Tuple of T tensors [S_f, D] (ViT output with global context).
            text_embeds: [1, L, D] detached text embeddings.
            h_f: Fine grid height (after spatial merge).
            w_f: Fine grid width (after spatial merge).

        Returns:
            Tuple of:
                - mixed_embeds: tuple of T tensors, each [N_mixed, D]
                - selection_mask: [S_c] binary mask
                - h_c: coarse grid height
                - w_c: coarse grid width
                - block_size: the block size used
                - scores: [S_c] raw saliency scores
            Or None if heterogeneous frames or block_size doesn't divide evenly.
        """
        T = len(fine_embeds)
        S_f = fine_embeds[0].shape[0]
        b = self.block_size

        # Check that all frames have the same spatial size
        for i in range(1, T):
            if fine_embeds[i].shape[0] != S_f:
                return None

        # Check fine tokens match expected spatial dims
        if S_f != h_f * w_f:
            return None

        # Check block_size divides h_f and w_f evenly
        if h_f % b != 0 or w_f % b != 0:
            return None

        h_c, w_c = h_f // b, w_f // b
        S_c = h_c * w_c

        # 1. Build the fine-token stack once.
        # When variance_only is enabled, saliency should be computed from the
        # raw pooled ViT tokens so the selection path contains no learned
        # transformation. Token mixing can still use the spatially-enhanced
        # features if spatial_conv is enabled.
        stacked = torch.stack(list(fine_embeds), dim=0)  # [T, S_f, D]
        saliency_source = stacked
        if self.use_spatial_conv:
            stacked = self._apply_spatial_conv(stacked, h_f, w_f)
            fine_embeds = tuple(stacked[i] for i in range(T))

        # 2. block pool
        # `pooled_saliency` drives block selection; `pooled_embeds` are the
        # retained coarse tokens that may be sent downstream.
        pooled_saliency = self._block_pool(saliency_source, h_f, w_f)  # [T, S_c, D]
        pooled = self._block_pool(stacked, h_f, w_f)                   # [T, S_c, D]
        pooled_saliency_embeds = tuple(pooled_saliency[i] for i in range(T))
        pooled_embeds = tuple(pooled[i] for i in range(T))

        # 3. saliency scoring
        K = min(self.topk, S_c)
        selection_signal, scores = self.saliency(pooled_saliency_embeds, text_embeds)

        # Question-guided mode keeps the differentiable selector, but now works
        # directly on aggregated saliency logits instead of sigmoid-then-logit
        # round-tripping. Variance-only mode remains a hard non-learned Top-K.
        selection_training = self.training and not self.saliency.variance_only
        if not selection_training:
            selection_signal = selection_signal.detach()
        selection_mask = self.saliency.select_topk(
            selection_signal,
            K,
            training=selection_training,
            signal_is_logit=not self.saliency.variance_only,
        )

        # 4. token mixing
        mixed_embeds = self.mix_tokens(
            fine_embeds, pooled_embeds, selection_mask,
            h_f, w_f, h_c, w_c, T,
        )
        return mixed_embeds, selection_mask, h_c, w_c, b, scores

    def mix_tokens(
        self,
        fine_embeds: tuple,
        pooled_embeds: tuple,
        selection_mask: torch.Tensor,
        h_f: int,
        w_f: int,
        h_c: int,
        w_c: int,
        T: int,
    ) -> tuple:
        """
        Mix fine and pooled tokens based on selection mask.

        For each spatial block in the coarse grid:
          - Selected: keep block_size^2 fine tokens (full resolution)
          - Unselected: 1 pooled coarse token, optionally passed through
            coarse_proj first

        Gradient flow: each token is scaled by its mask value (selected) or
        (1 - mask value) (unselected). Since selection_mask uses the
        straight-through estimator (hard in forward, soft in backward), this
        preserves exact output in forward while enabling gradient flow to the
        saliency module in backward.

        Args:
            fine_embeds: Tuple of T tensors, each [S_f, D].
            pooled_embeds: Tuple of T tensors, each [S_c, D].
            selection_mask: [S_c] STE mask (1 = keep fine tokens).
            h_f, w_f: Fine grid spatial dimensions.
            h_c, w_c: Coarse grid spatial dimensions.
            T: Number of frames.

        Returns:
            Tuple of T tensors, each [N_mixed, D].
        """
        b = self.block_size
        S_c = h_c * w_c

        result = []
        for t in range(T):
            frame_tokens = []
            fine_2d = fine_embeds[t].reshape(h_f, w_f, -1)  # [h_f, w_f, D]
            for pos in range(S_c):
                row_c, col_c = pos // w_c, pos % w_c
                mask_val = selection_mask[pos]  # STE: hard (0/1) forward, soft backward
                is_selected = (mask_val > 0.5).item()

                if is_selected:
                    # Keep block_size^2 fine tokens, scaled by mask_val for gradient
                    block = fine_2d[row_c*b:(row_c+1)*b, col_c*b:(col_c+1)*b]
                    frame_tokens.append(block.reshape(-1, block.shape[-1]) * mask_val)
                else:
                    # 1 pooled coarse token, optionally projected, scaled by
                    # (1 - mask_val) for gradient.
                    tok = pooled_embeds[t][pos].unsqueeze(0)
                    if self.use_coarse_proj:
                        tok = tok + self.coarse_proj(tok)
                    frame_tokens.append(tok * (1.0 - mask_val))
            result.append(torch.cat(frame_tokens, dim=0))
        return tuple(result)
