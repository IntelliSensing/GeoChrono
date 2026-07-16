"""
1D Temporal Rotary Position Embedding for OTTC.

Independent implementation — does not depend on Qwen3VL's 3D MRoPE.
Within a single trajectory, spatial coordinates (h, w) are constant;
only the temporal dimension needs positional encoding.
"""

import torch
import torch.nn as nn


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


class TemporalRoPE1D(nn.Module):
    """
    1D Rotary Position Embedding along the temporal axis.

    Args:
        dim: Head dimension (must be even).
        max_temporal_len: Maximum number of temporal positions.
        base: Base for the inverse frequency computation.
    """

    def __init__(self, dim: int, max_temporal_len: int = 64, base: float = 10000.0):
        super().__init__()
        assert dim % 2 == 0, f"dim must be even, got {dim}"
        self.dim = dim
        self.max_temporal_len = max_temporal_len
        self.base = base

        # inv_freq: [dim // 2]
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, T: int) -> tuple:
        """
        Compute cos and sin tables for T temporal positions.

        Args:
            T: Number of temporal positions.

        Returns:
            (cos, sin) each of shape [T, dim].
        """
        # t: [T]
        t = torch.arange(T, device=self.inv_freq.device, dtype=self.inv_freq.dtype)
        # freqs: [T, dim // 2]
        freqs = torch.outer(t, self.inv_freq)
        # emb: [T, dim]  — duplicate for rotate_half convention
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos(), emb.sin()


def apply_temporal_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple:
    """
    Apply 1D temporal rotary position embeddings to query and key tensors.

    Args:
        q: Query tensor of shape [batch, num_heads, T, head_dim].
        k: Key tensor of shape [batch, num_heads, T, head_dim].
        cos: Cosine table of shape [T, head_dim].
        sin: Sine table of shape [T, head_dim].

    Returns:
        (q_embed, k_embed) with the same shapes as input.
    """
    # Expand cos/sin to [1, 1, T, head_dim] for broadcasting
    cos = cos.unsqueeze(0).unsqueeze(0)  # [1, 1, T, D]
    sin = sin.unsqueeze(0).unsqueeze(0)  # [1, 1, T, D]

    q_embed = (q * cos) + (_rotate_half(q) * sin)
    k_embed = (k * cos) + (_rotate_half(k) * sin)
    return q_embed, k_embed
