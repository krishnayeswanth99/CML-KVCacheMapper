"""STEP 3 — Collect training pairs: (small model's KV, big model's KV) for the SAME tokens.

The mapper is just regression:  big_kv[layer] ≈ f(small_kv[...])  for every token.
To learn f we need examples, so we run both models over the same text and save, per layer:
    small K (RoPE stripped), small V, big K (RoPE stripped), big V
Each row is one token, each row has 8 heads * 128 = 1024 numbers.

Design choices (and why):
  * One model in memory at a time — an 8 GB laptop can't comfortably hold both.
  * Save to disk as fp16 numpy memmaps — 28 layers x 8192 tokens x 1024 x 2 bytes ≈ 470 MB
    per (model, K/V); total ≈ 1.9 GB. Step 4 reads one layer at a time from disk.
  * Keep every 4th token (stride) — neighbouring tokens are very similar, so 4x fewer rows
    lose little information but save 4x disk.

Run:  .venv/bin/python mini/step3_collect.py      (~ a few minutes)
"""
import json
import os

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from rope import rope_tables, strip_rope   # built in step 2

SMALL, BIG = "Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B"
N_SEQ, SEQ_LEN, STRIDE = 32, 1024, 4
OUT = os.path.join(os.path.dirname(__file__), "data")
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

# --------------------------------------------------------------------------- text
# Tokens of FineWeb-Edu text, cached by the main project. Same tokenizer for both models (checked).
seqs = np.load(os.path.expanduser("~/.cache/kvx/fineweb_Qwen_Qwen3-0.6B_128x1024_skip0.npy"))[:N_SEQ, :SEQ_LEN]
assert AutoTokenizer.from_pretrained(SMALL).get_vocab() == AutoTokenizer.from_pretrained(BIG).get_vocab()
print("one example:", repr(AutoTokenizer.from_pretrained(SMALL).decode(seqs[0, :40])), "...")

keep = torch.arange(0, SEQ_LEN, STRIDE)            # which positions we store
n_rows = N_SEQ * len(keep)                          # 32 * 256 = 8192 tokens
cos, sin = rope_tables(torch.arange(SEQ_LEN))
cos, sin = cos.to(DEVICE), sin.to(DEVICE)
os.makedirs(OUT, exist_ok=True)


def flat(x):  # (heads, T, 128) -> (T, heads*128): one row per token
    return x.permute(1, 0, 2).reshape(x.shape[1], -1)


@torch.no_grad()
def collect(role, name):
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).to(DEVICE).eval()
    L = model.config.num_hidden_layers
    store = {c: np.lib.format.open_memmap(f"{OUT}/{role}_{c}.npy", mode="w+", dtype=np.float16,
                                          shape=(L, n_rows, 1024)) for c in "kv"}
    for i, seq in enumerate(seqs):
        cache = model(input_ids=torch.tensor(seq[None], device=DEVICE), use_cache=True).cache
        rows = slice(i * len(keep), (i + 1) * len(keep))
        for l, layer in enumerate(cache.layers):
            k = strip_rope(layer.keys[0].float(), cos, sin)[:, keep]   # content only
            v = layer.values[0].float()[:, keep]                       # V never had RoPE
            store["k"][l, rows] = flat(k).cpu().numpy()
            store["v"][l, rows] = flat(v).cpu().numpy()
        print(f"\r{role}: {i + 1}/{N_SEQ} sequences", end="", flush=True)
    for m in store.values():
        m.flush()
    print(f"  -> saved {role}_k.npy, {role}_v.npy  shape {store['k'].shape}")
    del model
    if DEVICE == "mps":
        torch.mps.empty_cache()


collect("small", SMALL)
collect("big", BIG)
json.dump({"small": SMALL, "big": BIG, "n_seq": N_SEQ, "seq_len": SEQ_LEN, "stride": STRIDE,
           "rows_per_seq": len(keep)}, open(f"{OUT}/meta.json", "w"), indent=2)

# --------------------------------------------------------------------------- a first look at the pairs
sk, bk = np.load(f"{OUT}/small_k.npy", mmap_mode="r"), np.load(f"{OUT}/big_k.npy", mmap_mode="r")
print("\nSame token, same layer, first 6 numbers of head 0 (stripped K):")
for l in (2, 14, 25):
    print(f"  layer {l:2d}  small {np.round(sk[l, 100, :6].astype(float), 2)}\n            big   {np.round(bk[l, 100, :6].astype(float), 2)}")
print("-> clearly not equal: the two models use their 1024 dims differently. Step 4 learns the translation.")
