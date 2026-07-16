"""
OTTC (Omni-Temporal Trajectory Connector) Core Module.

Key design points:
  1. Dual-Stream Attention: heads split into bidirectional (global contrast)
     and causal (temporal accumulation) streams for complementary temporal modeling
  2. Spatial-aware depthwise conv (zero-init) before trajectory attention
  3. Zero-initialized gate scalars (alpha, beta) for identity init
  4. Pre-Norm (not Post-Norm) so gate=0 => exact identity

Dual-Stream Attention design:
  - Front half of heads: Bidirectional — no mask, full global attention for
    cross-temporal contrast features (e.g., "what changed")
  - Back half of heads: Causal — lower-triangular mask, strict temporal order
    for cumulative history features (e.g., "trend and direction of change")
  - Outputs concatenated along head dimension (not time), preserving shape

Sub-modules:
  1. TrajectoryMultiHeadAttention — dual-stream trajectory self-attention with 1D RoPE
  2. TextGuidedCrossAttention     — text-guided cross-attention
  3. OTTCModule                   — composition with gated residual streams

Projection layers use traj_*/cross_* naming to avoid collision with LoRA
target_modules (q_proj, k_proj, v_proj, o_proj).
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .rope_1d import TemporalRoPE1D, apply_temporal_rotary_pos_emb
except ImportError:
    from rope_1d import TemporalRoPE1D, apply_temporal_rotary_pos_emb


class TrajectoryMultiHeadAttention(nn.Module):
    """
    Dual-stream trajectory self-attention operating along the temporal axis.

    Input shape : [B*S, T, D]   (S trajectories batched together)
    Output shape: [B*S, T, D]

    Heads are split into two streams:
      - Front half (bidirectional): full attention for global contrast features
      - Back half (causal): lower-triangular masked attention for temporal accumulation

    Applies 1D Temporal RoPE on Q and K (all heads) before attention computation.
    """

    def __init__(self, d_model: int, num_heads: int = 8, dropout: float = 0.0):
        super().__init__()
        assert d_model % num_heads == 0, f"d_model ({d_model}) must be divisible by num_heads ({num_heads})"
        assert num_heads % 2 == 0, f"num_heads ({num_heads}) must be even for dual-stream split"

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.n_bi = num_heads // 2      # bidirectional heads
        self.n_ca = num_heads - self.n_bi  # causal heads

        # Projections — prefixed with traj_ to avoid LoRA matching
        self.traj_q_proj = nn.Linear(d_model, d_model)
        self.traj_k_proj = nn.Linear(d_model, d_model)
        self.traj_v_proj = nn.Linear(d_model, d_model)
        self.traj_o_proj = nn.Linear(d_model, d_model)

        self.rope = TemporalRoPE1D(dim=self.head_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B*S, T, D]
        Returns:
            [B*S, T, D]
        """
        BS, T, D = x.shape

        # Project Q, K, V
        q = self.traj_q_proj(x)  # [BS, T, D]
        k = self.traj_k_proj(x)
        v = self.traj_v_proj(x)

        # Reshape to multi-head: [BS, num_heads, T, head_dim]
        q = q.view(BS, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(BS, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(BS, T, self.num_heads, self.head_dim).transpose(1, 2)

        # Apply 1D temporal RoPE (to ALL heads)
        cos, sin = self.rope(T)
        cos = cos.to(dtype=q.dtype, device=q.device)
        sin = sin.to(dtype=q.dtype, device=q.device)
        q, k = apply_temporal_rotary_pos_emb(q, k, cos, sin)

        # ── Split heads into bidirectional and causal streams ──
        q_bi, q_ca = q[:, :self.n_bi], q[:, self.n_bi:]
        k_bi, k_ca = k[:, :self.n_bi], k[:, self.n_bi:]
        v_bi, v_ca = v[:, :self.n_bi], v[:, self.n_bi:]

        scale = math.sqrt(self.head_dim)

        # ── Bidirectional stream (no mask) ──
        attn_bi = torch.matmul(q_bi, k_bi.transpose(-2, -1)) / scale
        attn_bi = F.softmax(attn_bi, dim=-1)
        attn_bi = self.dropout(attn_bi)
        out_bi = torch.matmul(attn_bi, v_bi)  # [BS, n_bi, T, hd]

        # ── Causal stream (lower-triangular mask) ──
        attn_ca = torch.matmul(q_ca, k_ca.transpose(-2, -1)) / scale
        causal_mask = torch.tril(torch.ones(T, T, device=q.device, dtype=torch.bool))
        attn_ca = attn_ca.masked_fill(~causal_mask, float('-inf'))
        attn_ca = F.softmax(attn_ca, dim=-1)
        attn_ca = self.dropout(attn_ca)
        out_ca = torch.matmul(attn_ca, v_ca)  # [BS, n_ca, T, hd]

        # ── Concatenate along head dimension ──
        attn_output = torch.cat([out_bi, out_ca], dim=1)  # [BS, H, T, hd]

        # Merge heads: [BS, T, D]
        attn_output = attn_output.transpose(1, 2).contiguous().view(BS, T, D)

        # Output projection
        return self.traj_o_proj(attn_output)


class TextGuidedCrossAttention(nn.Module):
    """
    Text-guided cross-attention.

    Query : visual features  [B, S*T, D]
    Key/Value : text embeddings [B, L, D]
    Output: [B, S*T, D]
    """

    def __init__(self, d_model: int, num_heads: int = 8, dropout: float = 0.0):
        super().__init__()
        assert d_model % num_heads == 0

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        # Projections — prefixed with cross_ to avoid LoRA matching
        self.cross_q_proj = nn.Linear(d_model, d_model)
        self.cross_k_proj = nn.Linear(d_model, d_model)
        self.cross_v_proj = nn.Linear(d_model, d_model)
        self.cross_o_proj = nn.Linear(d_model, d_model)

        self.dropout = nn.Dropout(dropout)

    def forward(self, visual: torch.Tensor, text: torch.Tensor) -> torch.Tensor:
        """
        Args:
            visual: [B, N, D]  where N = S*T (flattened visual tokens)
            text:   [B, L, D]  text embeddings (detached)
        Returns:
            [B, N, D]
        """
        B, N, D = visual.shape
        _, L, _ = text.shape

        q = self.cross_q_proj(visual)   # [B, N, D]
        k = self.cross_k_proj(text)     # [B, L, D]
        v = self.cross_v_proj(text)     # [B, L, D]

        # Reshape to multi-head
        q = q.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)  # [B, H, N, hd]
        k = k.view(B, L, self.num_heads, self.head_dim).transpose(1, 2)  # [B, H, L, hd]
        v = v.view(B, L, self.num_heads, self.head_dim).transpose(1, 2)  # [B, H, L, hd]

        # Scaled dot-product attention
        scale = math.sqrt(self.head_dim)
        attn_weights = torch.matmul(q, k.transpose(-2, -1)) / scale  # [B, H, N, L]
        attn_weights = F.softmax(attn_weights, dim=-1)
        attn_weights = self.dropout(attn_weights)

        attn_output = torch.matmul(attn_weights, v)  # [B, H, N, hd]

        # Merge heads
        attn_output = attn_output.transpose(1, 2).contiguous().view(B, N, D)

        return self.cross_o_proj(attn_output)


class OTTCModule(nn.Module):
    """
    Omni-Temporal Trajectory Connector.

    Design:
      - Dual-Stream Attention: bidirectional + causal heads for complementary
        global contrast and temporal accumulation features
      - Depthwise Conv2d (zero-init) restores spatial neighborhood context
      - Zero-initialized gate scalars (alpha, beta) ensure identity at step 0
      - Pre-Norm (not Post-Norm) so gate=0 => output === input

    Pipeline (T>1, homogeneous spatial resolution):
        1. Validate all images have the same spatial resolution S
        2. Stack → [T, S, D]
        3. Apply spatial depthwise conv (zero-init residual)
        4. Permute → [S, T, D]  (spatio-temporal transpose)
        5. For each layer:
           Pre-Norm → Self-Attention → gated residual (alpha)
        6. Permute → [T, S, D]
        7. Flatten → [1, T*S, D]
        8. For each layer:
           Pre-Norm → Cross-Attention(visual, text) → gated residual (beta)
        9. Reshape → [T, S, D]
       10. Split → tuple of [S, D]

    T=1 degeneration: skip trajectory self-attention + spatial conv.
    Heterogeneous spatial resolution: skip self-attention + spatial conv.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int = 8,
        num_layers: int = 1,
        dropout: float = 0.0,
        spatial_kernel_size: int = 3,
        use_gate: bool = True,
    ):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.use_gate = use_gate

        # ── Spatial-aware depthwise conv ──
        self.spatial_norm = nn.LayerNorm(d_model)
        self.spatial_conv = nn.Conv2d(
            d_model, d_model,
            kernel_size=spatial_kernel_size,
            padding=spatial_kernel_size // 2,
            groups=d_model,
            bias=True,
        )
        if use_gate:
            # Zero-init for identity at step 0
            nn.init.zeros_(self.spatial_conv.weight)
            nn.init.zeros_(self.spatial_conv.bias)
        # else: use PyTorch default (Kaiming uniform) initialization

        if use_gate:
            # ── Zero-initialized gate scalars ──
            self.self_attn_gate = nn.Parameter(torch.zeros(1))   # alpha
            self.cross_attn_gate = nn.Parameter(torch.zeros(1))  # beta

        # ── Self-attention layers + Pre-Norm ──
        self.self_attn_layers = nn.ModuleList([
            TrajectoryMultiHeadAttention(d_model, num_heads, dropout)
            for _ in range(num_layers)
        ])
        self.self_attn_norms = nn.ModuleList([
            nn.LayerNorm(d_model) for _ in range(num_layers)
        ])

        # ── Cross-attention layers + Pre-Norm ──
        self.cross_attn_layers = nn.ModuleList([
            TextGuidedCrossAttention(d_model, num_heads, dropout)
            for _ in range(num_layers)
        ])
        self.cross_attn_norms = nn.ModuleList([
            nn.LayerNorm(d_model) for _ in range(num_layers)
        ])

    def forward(
        self,
        image_embeds_tuple: tuple,
        image_grid_thw: torch.Tensor,
        text_embeds: torch.Tensor,
        spatial_merge_size: int = 2,
        skip_spatial_conv: bool = False,
    ) -> tuple:
        """
        Args:
            image_embeds_tuple: tuple of [S_i, D] per image (from get_image_features).
            image_grid_thw: [num_images, 3] — (t, h, w) per image before spatial merge.
            text_embeds: [B, L, D] — detached text embeddings.
            spatial_merge_size: spatial merge factor (default 2).
            skip_spatial_conv: if True, skip spatial conv (e.g. for C2F mixed tokens
                that are not on a regular grid).

        Returns:
            tuple of [S_i, D] — same structure, semantically enhanced.
        """
        T = len(image_embeds_tuple)
        D = self.d_model

        # --- T=1 degeneration: skip self-attention + spatial conv ---
        if T == 1:
            return self._cross_attention_only(image_embeds_tuple, text_embeds)

        # --- Check spatial resolution homogeneity ---
        sizes = [emb.shape[0] for emb in image_embeds_tuple]
        homogeneous = all(s == sizes[0] for s in sizes)

        if not homogeneous:
            # Heterogeneous spatial resolution: skip self-attention + spatial conv
            return self._cross_attention_only(image_embeds_tuple, text_embeds)

        S = sizes[0]

        # --- Step 2: Stack → [T, S, D] ---
        stacked = torch.stack(list(image_embeds_tuple), dim=0)  # [T, S, D]

        # --- Step 3: Spatial depthwise conv (zero-init residual) ---
        if not skip_spatial_conv:
            H_prime = image_grid_thw[0, 1].item() // spatial_merge_size
            W_prime = image_grid_thw[0, 2].item() // spatial_merge_size
            if H_prime * W_prime == S:
                stacked = self._apply_spatial_conv(stacked, H_prime, W_prime)
            # else: grid dims don't match token count (e.g. C2F mixed), skip conv

        # --- Step 4: Permute → [S, T, D] ---
        trajectories = stacked.permute(1, 0, 2)  # [S, T, D]

        # --- Step 5: Pre-Norm Self-Attention + gated residual ---
        for layer_idx in range(self.num_layers):
            normed = self.self_attn_norms[layer_idx](trajectories)
            attn_out = self.self_attn_layers[layer_idx](normed)  # [S, T, D]
            if self.use_gate:
                trajectories = trajectories + self.self_attn_gate * attn_out
            else:
                trajectories = trajectories + attn_out

        # --- Step 6: Permute back → [T, S, D] ---
        stacked = trajectories.permute(1, 0, 2)  # [T, S, D]

        # --- Step 7: Flatten → [1, T*S, D] ---
        visual_flat = stacked.reshape(1, T * S, D)

        # --- Step 8: Pre-Norm Cross-Attention + gated residual ---
        for layer_idx in range(self.num_layers):
            normed = self.cross_attn_norms[layer_idx](visual_flat)
            cross_out = self.cross_attn_layers[layer_idx](normed, text_embeds)
            if self.use_gate:
                visual_flat = visual_flat + self.cross_attn_gate * cross_out
            else:
                visual_flat = visual_flat + cross_out

        # --- Step 9: Reshape → [T, S, D] ---
        stacked = visual_flat.reshape(T, S, D)

        # --- Step 10: Split → tuple of [S, D] ---
        return tuple(stacked[i] for i in range(T))

    def _apply_spatial_conv(self, stacked: torch.Tensor, H: int, W: int) -> torch.Tensor:
        """
        Apply zero-init depthwise conv with residual connection.

        [T, S, D] → reshape → [T, D, H, W] → conv → [T, D, H, W] → reshape → [T, S, D]

        At step 0, conv weights are zero so output is zero, and residual
        connection preserves the original input (identity).
        """
        T, S, D = stacked.shape
        normed = self.spatial_norm(stacked)                        # Pre-Norm
        x = normed.reshape(T, H, W, D).permute(0, 3, 1, 2)       # [T, D, H, W]
        x = self.spatial_conv(x)                                    # [T, D, H, W]
        x = x.permute(0, 2, 3, 1).reshape(T, S, D)                # [T, S, D]
        return stacked + x  # residual; step 0: x=0 so identity

    def _cross_attention_only(
        self,
        image_embeds_tuple: tuple,
        text_embeds: torch.Tensor,
    ) -> tuple:
        """
        Fallback path: skip self-attention + spatial conv, apply cross-attention only.
        Handles T=1 and heterogeneous spatial resolution cases.

        Uses Pre-Norm + gated residual (beta) for consistency.
        """
        # Concatenate all image embeddings: [total_tokens, D]
        all_embeds = torch.cat(list(image_embeds_tuple), dim=0)  # [N_total, D]
        visual_flat = all_embeds.unsqueeze(0)  # [1, N_total, D]

        for layer_idx in range(self.num_layers):
            normed = self.cross_attn_norms[layer_idx](visual_flat)
            cross_out = self.cross_attn_layers[layer_idx](normed, text_embeds)
            if self.use_gate:
                visual_flat = visual_flat + self.cross_attn_gate * cross_out
            else:
                visual_flat = visual_flat + cross_out

        # Split back to original per-image sizes
        visual_flat = visual_flat.squeeze(0)  # [N_total, D]
        split_sizes = [emb.shape[0] for emb in image_embeds_tuple]
        splits = torch.split(visual_flat, split_sizes, dim=0)
        return tuple(splits)
