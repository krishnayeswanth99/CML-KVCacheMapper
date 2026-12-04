"""Apply the step-4 mapper to a real cache (built in step 5, shared with step 6)."""
import os

import torch
from transformers import DynamicCache

from rope import apply_rope, rope_tables, strip_rope

DATA = os.path.join(os.path.dirname(__file__), "data")


def load_mapper(device, path=f"{DATA}/mapper_k2.pt"):
    m = torch.load(path)
    m["W"] = {c: [w.to(device, torch.float32) for w in m["W"][c]] for c in "kv"}
    m["b"] = {c: [x.to(device, torch.float32) for x in m["b"][c]] for c in "kv"}
    return m


@torch.no_grad()
def map_cache(mapper, small_kv):
    """small cache (list of (K, V), each (1, 8, T, 128), K with RoPE) -> big cache, same format.
    strip RoPE -> concat the chosen small layers -> X @ W + b -> reshape -> re-apply RoPE."""
    T, dev = small_kv[0][0].shape[2], small_kv[0][0].device
    cos, sin = (t.to(dev) for t in rope_tables(torch.arange(T)))
    feats = {"k": [strip_rope(k[0].float(), cos, sin) for k, _ in small_kv],   # step 2: remove position
             "v": [v[0].float() for _, v in small_kv]}
    flat = {c: [x.permute(1, 0, 2).reshape(T, -1) for x in feats[c]] for c in "kv"}  # (T, 1024) rows
    out = []
    for t in range(len(mapper["W"]["k"])):
        kv = []
        for c in "kv":
            X = torch.cat([flat[c][s] for s in mapper["sel"][c][t]], 1)           # step 4: chosen layers
            Y = (X @ mapper["W"][c][t] + mapper["b"][c][t]).view(T, 8, 128).permute(1, 0, 2)
            if c == "k":
                Y = apply_rope(Y, cos, sin)                                       # step 2: add position back
            kv.append(Y[None].to(small_kv[0][0].dtype))
        out.append(tuple(kv))
    return out


@torch.no_grad()
def with_exact_prefix(big_model, ids, mapped, p=16):
    """Replace the first p mapped tokens with the big model's own exact KV (cheap: a p-token prefill)."""
    exact = big_model(input_ids=ids[:, :p], use_cache=True).cache.layers
    return [(torch.cat([e.keys, k[:, :, p:]], 2), torch.cat([e.values, v[:, :, p:]], 2))
            for e, (k, v) in zip(exact, mapped)]


def make_cache(kv):
    """list of (K, V) per layer -> a cache object the model accepts."""
    cache = DynamicCache()
    for layer, (k, v) in enumerate(kv):
        cache.update(k, v, layer)
    return cache
