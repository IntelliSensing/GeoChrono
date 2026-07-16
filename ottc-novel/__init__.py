try:
    from .ottc_module import OTTCModule
    from .ottc_wrapper import inject_ottc
    from .rope_1d import TemporalRoPE1D, apply_temporal_rotary_pos_emb
except ImportError:
    from ottc_module import OTTCModule
    from ottc_wrapper import inject_ottc
    from rope_1d import TemporalRoPE1D, apply_temporal_rotary_pos_emb

__all__ = [
    "OTTCModule",
    "inject_ottc",
    "TemporalRoPE1D",
    "apply_temporal_rotary_pos_emb",
]
