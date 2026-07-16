"""
Question-guided / variance-only Spatial Saliency Module with Gumbel-Softmax Top-K.

Architecture:
  1. Cross-attention: coarse_tokens (Q) attend to text (K/V)
  2. LayerNorm + MLP (D -> D//4 -> 1) -> per-frame saliency logits
  3. Temporal aggregation in logit space -> unified per-spatial-position signal
  4. Gumbel-Softmax Top-K selection (differentiable via straight-through estimator)

Projection layers use sal_* prefix to avoid LoRA matching.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SaliencyModule(nn.Module):
    """
    Question-guided or variance-only saliency scoring + Gumbel-Softmax Top-K.

    Args:
        d_model: Hidden dimension (must match LLM hidden size).
        num_heads: Number of attention heads for cross-attention.
        mlp_ratio: MLP bottleneck ratio (D -> D*mlp_ratio -> 1).
        dropout: Dropout rate.
        temperature_init: Initial Gumbel temperature (higher = softer selection).
        temperature_min: Minimum Gumbel temperature after annealing.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int = 8,
        mlp_ratio: float = 0.25,
        dropout: float = 0.0,
        temperature_init: float = 5.0,
        temperature_min: float = 0.5,
        use_temporal_fusion: bool = False,
        temporal_fusion_hidden: int = 16,
        variance_only: bool = False,
    ):
        super().__init__()
        assert d_model % num_heads == 0

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.use_temporal_fusion = use_temporal_fusion
        self.variance_only = variance_only

        # Cross-attention: visual (Q) attend to text (K/V)
        # sal_ prefix avoids LoRA matching (which targets q_proj, k_proj, etc.)
        self.sal_q_proj = nn.Linear(d_model, d_model)
        self.sal_k_proj = nn.Linear(d_model, d_model)
        self.sal_v_proj = nn.Linear(d_model, d_model)
        self.sal_o_proj = nn.Linear(d_model, d_model)

        self.attn_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

        # MLP scoring head: D -> D*mlp_ratio -> 1
        hidden_dim = max(int(d_model * mlp_ratio), 1)
        self.score_norm = nn.LayerNorm(d_model)
        self.score_mlp = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        # Zero-init final layer -> initial saliency logits ~ 0.
        nn.init.zeros_(self.score_mlp[-1].weight)
        nn.init.zeros_(self.score_mlp[-1].bias)

        # Temporal fusion MLP: fuses question-guided logit with change magnitude
        if self.use_temporal_fusion:
            self.temporal_fusion = nn.Sequential(
                nn.Linear(2, temporal_fusion_hidden),
                nn.GELU(),
                nn.Linear(temporal_fusion_hidden, 1),
            )
            # Zero-init final layer -> initial correction = 0 (identity start)
            nn.init.zeros_(self.temporal_fusion[-1].weight)
            nn.init.zeros_(self.temporal_fusion[-1].bias)

        # Gumbel temperature (mutable, annealed during training)
        self.register_buffer("temperature", torch.tensor(temperature_init))
        self.temperature_min = temperature_min

    def forward(
        self, coarse_embeds: tuple, text_embeds: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Compute per-spatial-position saliency signals.

        Args:
            coarse_embeds: Tuple of T tensors, each [S_c, D].
            text_embeds: [1, L, D] detached text embeddings.

        Returns:
            selection_signal: [S_c] signal used for Top-K selection.
                Question-guided path returns aggregated saliency logits;
                variance-only path returns normalized variance scores.
            scores: [S_c] human-readable saliency scores in (0, 1).
        """
        T = len(coarse_embeds)
        S_c = coarse_embeds[0].shape[0]
        D = self.d_model

        # Stack all frames: [T, S_c, D] -> [1, T*S_c, D]
        stacked = torch.stack(list(coarse_embeds), dim=0)  # [T, S_c, D]

        if self.variance_only:
            scores = self._compute_variance_scores(stacked)
            return scores, scores

        # Compute temporal change magnitude (before cross-attention, pure visual signal)
        if self.use_temporal_fusion:
            if T > 1:
                temporal_var = stacked.var(dim=0)                          # [S_c, D]
                change_magnitude = temporal_var.norm(dim=-1, keepdim=True) # [S_c, 1]
                # Instance-level max normalization: eliminate scale inflation from D
                cm_max = change_magnitude.max()
                if cm_max > 0:
                    change_magnitude = change_magnitude / (cm_max + 1e-8) # → [0, 1]
            else:
                change_magnitude = stacked.new_zeros(S_c, 1)              # T=1: no temporal signal

        visual = stacked.reshape(1, T * S_c, D)  # [1, T*S_c, D]

        # Cross-attention: visual (Q) attends to text (K/V)
        normed = self.attn_norm(visual)
        q = self.sal_q_proj(normed)  # [1, T*S_c, D]
        k = self.sal_k_proj(text_embeds)  # [1, L, D]
        v = self.sal_v_proj(text_embeds)  # [1, L, D]

        B, N, _ = q.shape
        _, L, _ = k.shape

        q = q.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, L, self.num_heads, self.head_dim).transpose(1, 2)

        scale = math.sqrt(self.head_dim)
        attn_weights = torch.matmul(q, k.transpose(-2, -1)) / scale
        attn_weights = F.softmax(attn_weights, dim=-1)
        attn_weights = self.dropout(attn_weights)
        attn_output = torch.matmul(attn_weights, v)

        attn_output = attn_output.transpose(1, 2).contiguous().view(B, N, D)
        attn_output = self.sal_o_proj(attn_output)

        # Residual connection
        visual = visual + attn_output  # [1, T*S_c, D]

        # MLP scoring: [1, T*S_c, D] -> [T, S_c]
        normed = self.score_norm(visual)
        logits_per_frame = self.score_mlp(normed).squeeze(0).squeeze(-1).reshape(T, S_c)
        question_logit = self._aggregate_frame_logits(logits_per_frame).unsqueeze(-1)  # [S_c, 1]

        if self.use_temporal_fusion:
            # Temporal-aware fusion in logit space
            fusion_input = torch.cat([question_logit, change_magnitude], dim=-1)  # [S_c, 2]
            correction = self.temporal_fusion(fusion_input)                        # [S_c, 1]
            selection_signal = question_logit + correction                         # additive residual
        else:
            selection_signal = question_logit

        selection_signal = selection_signal.squeeze(-1)  # [S_c]
        scores = torch.sigmoid(selection_signal)         # [S_c]
        return selection_signal, scores

    def _aggregate_frame_logits(self, logits_per_frame: torch.Tensor) -> torch.Tensor:
        """Aggregate frame-wise saliency logits without sigmoid saturation."""
        if logits_per_frame.shape[0] == 1:
            return logits_per_frame[0]

        # Log-mean-exp keeps the identity for equal logits, but is more sensitive
        # than a plain mean to sparse high-saliency frames in long sequences.
        return torch.logsumexp(logits_per_frame, dim=0) - math.log(logits_per_frame.shape[0])

    def _compute_variance_scores(self, stacked: torch.Tensor) -> torch.Tensor:
        """Compute per-block scores using only temporal variance."""
        _, s_c, _ = stacked.shape
        if stacked.shape[0] <= 1:
            return stacked.new_full((s_c,), 0.5)

        temporal_var = stacked.var(dim=0, unbiased=False)  # [S_c, D]
        scores = temporal_var.mean(dim=-1)                 # [S_c]
        max_score = scores.max()
        if max_score > 0:
            scores = scores / (max_score + 1e-8)
        else:
            scores = scores.new_full((s_c,), 0.5)
        return scores.clamp(0.0, 1.0)

    def select_topk(
        self,
        selection_signal: torch.Tensor,
        K: int,
        training: bool = True,
        signal_is_logit: bool = False,
    ) -> torch.Tensor:
        """
        Select top-K positions with differentiable Gumbel-Softmax trick.

        Training: Gumbel noise + sigmoid + hard Top-K + straight-through estimator.
        Inference: Deterministic hard Top-K.

        Args:
            selection_signal: [S_c] selection values. Question-guided mode passes
                raw logits; variance-only mode passes normalized scores.
            K: Number of positions to select.
            training: Whether in training mode.
            signal_is_logit: Whether selection_signal is already in logit space.

        Returns:
            mask: [S_c] binary mask (1 = selected for fine-grained processing).
        """
        S_c = selection_signal.shape[0]
        K = min(K, S_c)

        if K == S_c:
            return torch.ones(S_c, device=selection_signal.device, dtype=selection_signal.dtype)

        if not training:
            # Deterministic hard Top-K
            _, topk_indices = selection_signal.topk(K, dim=0)
            mask = torch.zeros(S_c, device=selection_signal.device, dtype=selection_signal.dtype)
            mask[topk_indices] = 1.0
            return mask

        # Gumbel-Softmax differentiable Top-K
        if signal_is_logit:
            logits = selection_signal
        else:
            eps = 1e-8
            scores_clamped = selection_signal.clamp(eps, 1.0 - eps)
            logits = torch.log(scores_clamped / (1.0 - scores_clamped))

        # Gumbel noise
        eps = 1e-8
        u = torch.rand_like(logits).clamp(eps, 1.0 - eps)
        gumbel_noise = -torch.log(-torch.log(u))

        # Perturbed logits
        perturbed = (logits + gumbel_noise) / self.temperature

        # Soft mask via sigmoid
        soft_mask = torch.sigmoid(perturbed)  # [S_c]

        # Hard Top-K from perturbed logits
        _, topk_indices = perturbed.topk(K, dim=0)
        hard_mask = torch.zeros(S_c, device=selection_signal.device, dtype=selection_signal.dtype)
        hard_mask[topk_indices] = 1.0

        # Straight-through estimator: use hard mask in forward, soft gradients in backward
        mask = hard_mask - soft_mask.detach() + soft_mask

        return mask

    def set_temperature(self, temperature: float) -> None:
        """Update the Gumbel temperature (called by annealing callback)."""
        self.temperature.fill_(max(temperature, self.temperature_min))
