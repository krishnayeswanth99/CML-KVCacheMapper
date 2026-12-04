"""Greedy speculative decoding over HF DynamicCaches, plus the KV-transfer handoff strategies.

Invariant: for a committed sequence `seq`, every cache holds KV for a prefix of seq[:-1].
Each forward feeds exactly the tokens the cache is missing, so after a verification step
the draft and target caches only need cropping.

Two places where cross-model KV transfer meets speculative decoding:

S→L "cascade handoff". The small model already prefilled the prompt (it answered first). On
escalation the big model gets the mapped cache (no re-prefill), and the small model's cache is
reused as-is for drafting. Spec decoding stays lossless with respect to the target's
mapped-cache state. That state is approximate, so the output is compared with true-prefill greedy.

L→S "mapped draft". The big model holds the context, and a draft cache is synthesized from the
target's KV (L→S mapper). Mapping error can only lower acceptance. The output is exactly the
target's greedy output, so this use of an approximate mapper is lossless.
"""
from __future__ import annotations

import torch

from .common import Timer, crop_to


@torch.no_grad()
def _feed(model, cache, seq: list[int]) -> torch.Tensor:
    """Feed the tokens the cache is missing. Returns logits (n_fed, V)."""
    L = cache.get_seq_length()
    ids = torch.tensor([seq[L:]], device=model.device)
    return model(input_ids=ids, past_key_values=cache, use_cache=True).logits[0]


@torch.no_grad()
def ar_generate(model, cache, seq: list[int], max_new: int, eos: set[int], on_first=None) -> list[int]:
    seq = list(seq)
    out = []
    for _ in range(max_new):
        nxt = int(_feed(model, cache, seq)[-1].argmax())
        seq.append(nxt)
        out.append(nxt)
        if on_first and len(out) == 1:
            on_first()
        if nxt in eos:
            break
    return out


@torch.no_grad()
def spec_generate(target, draft, t_cache, d_cache, seq: list[int], max_new: int, gamma: int,
                  eos: set[int], on_first=None) -> tuple[list[int], dict]:
    seq = list(seq)
    start = len(seq)
    steps = drafted = accepted = 0
    while len(seq) - start < max_new and (len(seq) == start or seq[-1] not in eos):
        # draft γ tokens
        tmp = list(seq)
        drafts = []
        for _ in range(gamma):
            d = int(_feed(draft, d_cache, tmp)[-1].argmax())
            drafts.append(d)
            tmp.append(d)
            if d in eos:
                break
        # verify in one target forward
        L = t_cache.get_seq_length()
        pred = _feed(target, t_cache, seq + drafts).argmax(-1).tolist()
        base = len(seq) - 1 - L  # row predicting position len(seq)
        a = 0
        while a < len(drafts) and drafts[a] == pred[base + a]:
            a += 1
        new = drafts[:a] + [pred[base + a]]
        n0 = len(seq)
        seq.extend(new)
        crop_to(t_cache, n0 + a)
        crop_to(d_cache, n0 + a)
        steps += 1
        drafted += len(drafts)
        accepted += a
        if on_first and steps == 1:
            on_first()
    out = seq[start:]
    for i, t in enumerate(out):  # truncate at EOS / max_new
        if t in eos:
            out = out[:i + 1]
            break
    out = out[:max_new]
    return out, {"steps": steps, "drafted": drafted, "accepted": accepted,
                 "accept_rate": accepted / max(drafted, 1),
                 "tokens_per_step": len(out) / max(steps, 1)}


def agreement(ref: list[int], out: list[int]) -> dict:
    n = min(len(ref), len(out))
    first = next((i for i in range(n) if ref[i] != out[i]), n)
    return {"exact": ref == out, "first_divergence": first,
            "positional_match": sum(a == b for a, b in zip(ref, out)) / max(len(ref), 1)}


class TTFT:
    """Records time-to-first-token inside a running Timer."""

    def __init__(self, device):
        import time
        self._time, self.device = time, device
        self.t0 = self._time.perf_counter()
        self.ms = None

    def __call__(self):
        from .common import sync
        sync(self.device)
        self.ms = (self._time.perf_counter() - self.t0) * 1e3


def run_strategy(name, fn, device):
    """fn(ttft_cb) -> (tokens, stats). Returns a result dict with timings."""
    ttft = TTFT(device)
    with Timer(device) as t:
        ttft.t0 = __import__("time").perf_counter()
        toks, stats = fn(ttft)
    n = max(len(toks), 1)
    return {"strategy": name, "tokens": toks, "n_new": len(toks), "total_ms": t.ms, "ttft_ms": ttft.ms,
            "ms_per_token": t.ms / n, **(stats or {})}
