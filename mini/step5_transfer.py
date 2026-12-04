"""STEP 5 — The payoff: give the big model a MAPPED cache instead of reading the prompt itself.

For each test document:  [ context: 768 tokens ][ continuation: 256 tokens ]
  1. small model prefills the context              -> small cache
  2. mapper turns it into a big-model cache        (strip RoPE -> X @ W + b -> apply RoPE)
  3. big model reads ONLY the continuation on top of that cache, predicting each next token
We measure how well it predicts the continuation, compared to:
  target    big model with its OWN prefill of the context      (best case)
  source    small model with its own prefill                   (what we'd have without the big model)
  no_ctx    big model with no context at all                   (is the mapped cache carrying info?)
  transfer  big model on the mapped cache                      (our method)
  transfer_p16  same, but the big model computes the first 16 tokens itself (cheap fix, see below)

Metrics on the continuation:
  ppl  perplexity (lower = better)
  top1 how often the argmax token equals the target's argmax
  kl   KL(target || transfer) of next-token distributions: 0 = identical behaviour

Both models never sit in memory together: phase 1 = small model + mapper, phase 2 = big model.
Run:  .venv/bin/python mini/step5_transfer.py
"""
import os
import time

import numpy as np
import torch
import torch.nn.functional as Fn
from transformers import AutoModelForCausalLM

from kvmap import load_mapper, make_cache, map_cache, with_exact_prefix  # open kvmap.py: ~40 lines

DATA = os.path.join(os.path.dirname(__file__), "data")
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
SMALL, BIG = "Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B"
CTX, CONT, P_EXACT = 768, 256, 16
# Documents 120..127 of the cached FineWeb tokens — step 3 only used 0..31, so these are unseen.
docs = np.load(os.path.expanduser("~/.cache/kvx/fineweb_Qwen_Qwen3-0.6B_128x1024_skip0.npy"))[120:128]
docs = [torch.tensor(d[None, :CTX + CONT], dtype=torch.long, device=DEVICE) for d in docs]


def sync():
    if DEVICE == "mps":
        torch.mps.synchronize()


def load(name):
    return AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).to(DEVICE).eval()


@torch.no_grad()
def continuation_logits(model, cache, ids):
    """Feed the continuation on top of a context cache. Returns logits predicting tokens CTX+1 .. end."""
    return model(input_ids=ids[:, CTX:], cache=cache).logits[0, :-1].float()


def ppl(logits, ids):
    return Fn.cross_entropy(logits, ids[0, CTX + 1:]).exp().item()


# map_cache (in kvmap.py) puts steps 2 + 4 together:
#   strip_rope(small K) -> concat chosen small layers -> X @ W + b -> (8, T, 128) -> apply_rope -> big K
mapper = load_mapper(DEVICE)


# --------------------------------------------------------------------------- phase 1: small model
model = load(SMALL)
mapped, res = [], {k: [] for k in ("source", "map_ms")}
for ids in docs:
    with torch.no_grad():
        cache = model(input_ids=ids[:, :CTX], use_cache=True).cache
    small_kv = [(l.keys, l.values) for l in cache.layers]
    sync(); t0 = time.perf_counter()
    mapped.append(map_cache(mapper, small_kv))
    sync(); res["map_ms"].append((time.perf_counter() - t0) * 1e3)
    res["source"].append(ppl(continuation_logits(model, cache, ids), ids))
del model, mapper        # mapper weights (~470 MB) aren't needed in phase 2; on 8 GB that memory matters
torch.mps.empty_cache() if DEVICE == "mps" else None
print(f"phase 1 done: small model + mapping for {len(docs)} docs")

# --------------------------------------------------------------------------- phase 2: big model
model = load(BIG)
for k in ("target", "no_ctx", "transfer", "transfer_p16", "prefill_ms", "kl", "kl_p16", "top1", "top1_p16"):
    res[k] = []
for ids, kv in zip(docs, mapped):
    with torch.no_grad():
        sync(); t0 = time.perf_counter()
        own = model(input_ids=ids[:, :CTX], use_cache=True).cache          # what we're trying to skip
        sync(); res["prefill_ms"].append((time.perf_counter() - t0) * 1e3)
        lt = continuation_logits(model, own, ids)

        lm = continuation_logits(model, make_cache(kv), ids)

        # The first few tokens (the "attention sink", huge activations) are the hardest to map linearly.
        # Under causal attention the big model's KV for tokens 0..15 depends only on those 16 tokens,
        # so it can compute them exactly for almost nothing and use the mapped KV for the rest.
        lp = continuation_logits(model, make_cache(with_exact_prefix(model, ids, kv, P_EXACT)), ids)

        # no context: just the continuation alone
        l0 = model(input_ids=ids[:, CTX:]).logits[0, :-1].float()

    res["target"].append(ppl(lt, ids)); res["transfer"].append(ppl(lm, ids))
    res["transfer_p16"].append(ppl(lp, ids)); res["no_ctx"].append(ppl(l0, ids))
    logp_t = lt.log_softmax(-1)
    for name, l in (("", lm), ("_p16", lp)):
        res["kl" + name].append(Fn.kl_div(l.log_softmax(-1), logp_t, log_target=True, reduction="batchmean").item())
        res["top1" + name].append((l.argmax(-1) == lt.argmax(-1)).float().mean().item())

# --------------------------------------------------------------------------- report
m = {k: float(np.mean(v)) for k, v in res.items()}
print(f"\nPerplexity on the 256-token continuation (mean over {len(docs)} unseen docs, lower is better):")
print(f"  target   (1.7B, own prefill)        {m['target']:7.2f}")
print(f"  transfer (1.7B, mapped cache)       {m['transfer']:7.2f}   KL {m['kl']:.3f}   top-1 agree {m['top1']:.1%}")
print(f"  transfer_p16 (+16 exact tokens)     {m['transfer_p16']:7.2f}   KL {m['kl_p16']:.3f}   top-1 agree {m['top1_p16']:.1%}")
print(f"  source   (0.6B alone)               {m['source']:7.2f}")
print(f"  no_ctx   (1.7B, no context)         {m['no_ctx']:7.2f}")
gap = (m["source"] - m["transfer_p16"]) / (m["source"] - m["target"])
print(f"\n-> transfer_p16 recovers {gap:.0%} of the gap between the small and the big model.")
print(f"Cost for {CTX} context tokens:  big-model prefill {m['prefill_ms']:.0f} ms   vs   mapping {m['map_ms']:.0f} ms")
