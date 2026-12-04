"""RoPE helpers built (and checked) in step 2. Shared by later steps.
Qwen3 0.6B / 1.7B both use head_dim=128 and theta=1e6."""
import torch

D, THETA = 128, 1_000_000.0


def rope_tables(positions: torch.Tensor, d: int = D, theta: float = THETA):
    """cos/sin of shape (T, d). Pair i uses frequency theta^(-2i/d): fast spin early, slow spin late."""
    inv_freq = 1.0 / theta ** (torch.arange(0, d, 2, dtype=torch.float64) / d)   # (d/2,)
    angles = positions.double()[:, None] * inv_freq[None]                       # (T, d/2)
    angles = torch.cat([angles, angles], dim=-1)                                 # (T, d) — HF layout
    return angles.cos().float(), angles.sin().float()


def rotate_half(x):
    # HF pairs dim j with dim j + d/2. Rotating a pair (a, b) by 90° gives (-b, a).
    a, b = x.chunk(2, dim=-1)
    return torch.cat([-b, a], dim=-1)


def apply_rope(x, cos, sin):   # rotate by +angle
    return x * cos + rotate_half(x) * sin


def strip_rope(x, cos, sin):   # rotate by -angle (cos is even, sin is odd) — exact inverse
    return x * cos - rotate_half(x) * sin
