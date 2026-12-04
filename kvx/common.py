"""Shared helpers: devices, timing, model loading, KV-cache access and RoPE."""
from __future__ import annotations

import time
from dataclasses import dataclass

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache


# ----------------------------------------------------------------------------- device / timing
def pick_device(pref: str | None = None) -> torch.device:
    if pref:
        return torch.device(pref)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


class Timer:
    """Wall-clock timer that synchronizes the accelerator on enter/exit."""

    def __init__(self, device: torch.device):
        self.device = device
        self.ms = 0.0

    def __enter__(self):
        sync(self.device)
        self._t = time.perf_counter()
        return self

    def __exit__(self, *exc):
        sync(self.device)
        self.ms = (time.perf_counter() - self._t) * 1e3


def mem_mb(device: torch.device) -> float:
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated() / 2**20
    if device.type == "mps":
        return torch.mps.current_allocated_memory() / 2**20
    return float("nan")


# ----------------------------------------------------------------------------- models
DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


def load_model(name: str, device: torch.device, dtype: str = "bf16"):
    model = AutoModelForCausalLM.from_pretrained(name, dtype=DTYPES[dtype], attn_implementation="sdpa")
    return model.to(device).eval()


def load_tokenizer(name: str):
    return AutoTokenizer.from_pretrained(name)


@dataclass
class KVDims:
    n_layers: int
    n_kv: int
    head_dim: int
    rope_theta: float

    @property
    def feat(self) -> int:  # features per layer when all KV heads are flattened
        return self.n_kv * self.head_dim


def kv_dims(model_or_config) -> KVDims:
    cfg = getattr(model_or_config, "config", model_or_config)
    head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    theta = getattr(cfg, "rope_theta", None)
    if theta is None:  # transformers>=5 keeps it under rope_parameters
        theta = (getattr(cfg, "rope_parameters", None) or {}).get("rope_theta", 10000.0)
    return KVDims(cfg.num_hidden_layers, cfg.num_key_value_heads, head_dim, float(theta))


# ----------------------------------------------------------------------------- KV cache access
def cache_layers(cache) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """List of (K, V), each (B, n_kv, T, d). Keys are post-RoPE as HF stores them."""
    if hasattr(cache, "layers"):
        return [(layer.keys, layer.values) for layer in cache.layers]
    return list(zip(cache.key_cache, cache.value_cache))


def make_cache(kv: list[tuple[torch.Tensor, torch.Tensor]], batch: int | None = None) -> DynamicCache:
    """Build a fresh DynamicCache from (K, V) tensors. The tensors are not mutated by later
    decoding (updates concatenate into new tensors), so the same list can seed many caches."""
    cache = DynamicCache()
    for i, (k, v) in enumerate(kv):
        if batch is not None and k.shape[0] != batch:
            k = k.expand(batch, -1, -1, -1)
            v = v.expand(batch, -1, -1, -1)
        cache.update(k, v, i)
    return cache


def crop_to(cache, n: int) -> None:
    """Truncate a cache to n tokens. A negative crop() means 'remove' in both transformers 4.x and 5.x."""
    extra = cache.get_seq_length() - n
    if extra > 0:
        cache.crop(-extra)


@torch.no_grad()
def prefill(model, ids: torch.Tensor):
    """Run the prompt and return (cache, last-position logits)."""
    out = model(input_ids=ids, use_cache=True, logits_to_keep=1)
    return out.past_key_values, out.logits[:, -1]


# ----------------------------------------------------------------------------- RoPE
def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def rope_cos_sin(model, positions: torch.Tensor):
    """cos/sin from the model's own rotary module, shaped (B, 1, T, d) in fp32."""
    rot = model.model.rotary_emb
    dummy = torch.zeros(1, device=positions.device, dtype=torch.float32)
    cos, sin = rot(dummy, positions)
    return cos.float().unsqueeze(1), sin.float().unsqueeze(1)


def std_rope_cos_sin(positions: torch.Tensor, head_dim: int, theta: float):
    """Default (unscaled) RoPE tables, (N, d). Used offline when no model is loaded."""
    dev = positions.device  # float64 on CPU (MPS has no float64), then move
    inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float64) / head_dim))
    freqs = positions.cpu().double()[:, None] * inv[None]
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().float().to(dev), emb.sin().float().to(dev)


def apply_rope(x, cos, sin):
    return x * cos + rotate_half(x) * sin


def strip_rope(x, cos, sin):
    # Inverse rotation: R(-θ). rotate_half∘rotate_half = -I, so this is exact.
    return x * cos - rotate_half(x) * sin
