"""STEP 2 — RoPE: keys have position baked in. Take it out, put it back.

Attention scores are q·k. To tell the model WHERE tokens are, Qwen3 (like most LLMs) uses RoPE:
before storing K, it rotates each pair of numbers in the 128-dim key by an angle  pos * freq_i.
So the cached K = rotate(k_content, position).

Why we care: our mapper should learn "small model content -> big model content".
If we fed it rotated keys, it would also have to learn about rotations at every position.
Instead: strip RoPE from the small model's K -> map -> re-apply RoPE for the big model.

Run:  .venv/bin/python mini/step2_rope.py
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

NAME = "Qwen/Qwen3-0.6B"
tok = AutoTokenizer.from_pretrained(NAME)
model = AutoModelForCausalLM.from_pretrained(NAME, dtype=torch.float32).eval()
cfg = model.config
D = cfg.head_dim                                   # 128
THETA = cfg.rope_theta if hasattr(cfg, "rope_theta") else cfg.rope_parameters["rope_theta"]


# RoPE from scratch: rope_tables, rotate_half, apply_rope, strip_rope live in rope.py
# (open it side by side — it's 25 lines). They're in their own file so step 3+ can import them.
from rope import rope_tables, apply_rope, strip_rope


# --------------------------------------------------------------------------- check 1: our tables = model's
T = 64
pos = torch.arange(T)
cos, sin = rope_tables(pos)
hf_cos, hf_sin = model.model.rotary_emb(torch.zeros(1), pos[None])
print("check 1  our cos/sin vs model's:", (cos - hf_cos[0]).abs().max().item(), (sin - hf_sin[0]).abs().max().item())

# --------------------------------------------------------------------------- check 2: strip∘apply = identity
x = torch.randn(8, T, D)
print("check 2  strip(apply(x)) - x   :", (strip_rope(apply_rope(x, cos, sin), cos, sin) - x).abs().max().item())

# --------------------------------------------------------------------------- check 3: rotation keeps the length
# (a rotation never changes vector norms — it only changes direction)
print("check 3  |x| vs |apply(x)|     :", (x.norm(dim=-1) - apply_rope(x, cos, sin).norm(dim=-1)).abs().max().item())

# --------------------------------------------------------------------------- check 4: the real demo
# Layer 0's K depends ONLY on the token itself (its input is the token embedding — no mixing yet).
# So the same word at different positions has the same "content" key. The cache stores
# different numbers only because of RoPE. Strip it and they should become identical.
text = " the cat and the dog and the bird"
ids = tok(text, return_tensors="pt").input_ids
toks = tok.convert_ids_to_tokens(ids[0])
with torch.no_grad():
    cache = model(input_ids=ids, use_cache=True).cache
K0 = cache.layers[0].keys[0]                       # (kv_heads, T, D), RoPE applied
c, s = rope_tables(torch.arange(ids.shape[1]))
K0_plain = strip_rope(K0, c, s)

where = [i for i, t in enumerate(toks) if t == "Ġthe"]
print(f"\ncheck 4  tokens: {toks}\n         ' the' appears at positions {where}")
a, b = where[0], where[-1]
print(f"         cached K   (with RoPE) pos {a} vs {b}: max diff = {(K0[:, a] - K0[:, b]).abs().max():.4f}")
print(f"         stripped K (no RoPE)   pos {a} vs {b}: max diff = {(K0_plain[:, a] - K0_plain[:, b]).abs().max():.6f}")

# --------------------------------------------------------------------------- check 5: why it's safe
# Attention only sees q·k. RoPE makes that depend on the *distance* between tokens, not absolute positions:
#   apply(q, m) · apply(k, n)  ==  apply(q, m+s) · apply(k, n+s)   for any shift s.
q, k = torch.randn(D), torch.randn(D)
def dot(m, n):
    cm, sm = rope_tables(torch.tensor([m])); cn, sn = rope_tables(torch.tensor([n]))
    return (apply_rope(q, cm[0], sm[0]) @ apply_rope(k, cn[0], sn[0])).item()
print(f"\ncheck 5  q·k at (10, 3) = {dot(10, 3):.4f},  at (110, 103) = {dot(110, 103):.4f}   (same distance 7)")
