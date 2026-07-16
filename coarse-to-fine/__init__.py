try:
    from .ottc_module import OTTCModule
    from .ottc_wrapper import inject_ottc
    from .rope_1d import TemporalRoPE1D, apply_temporal_rotary_pos_emb
    from .saliency_module import SaliencyModule
    from .c2f_module import C2FModule
    from .c2f_rope import get_rope_index_c2f
except ImportError:
    from ottc_module import OTTCModule
    from ottc_wrapper import inject_ottc
    from rope_1d import TemporalRoPE1D, apply_temporal_rotary_pos_emb
    from saliency_module import SaliencyModule
    from c2f_module import C2FModule
    from c2f_rope import get_rope_index_c2f

__all__ = [
    "OTTCModule",
    "inject_ottc",
    "TemporalRoPE1D",
    "apply_temporal_rotary_pos_emb",
    "SaliencyModule",
    "C2FModule",
    "get_rope_index_c2f",
]
