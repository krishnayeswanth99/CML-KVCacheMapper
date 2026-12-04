"""STEP 6 — Speculative decoding, and where the mapped cache fits in.

Generating with the big model is slow: one full forward pass per token.
Speculative decoding (greedy version):
  1. the small "draft" model guesses the next γ tokens (cheap, one at a time)
  2. the big "target" model checks ALL γ guesses in ONE forward pass
  3. keep the guesses up to the first one the big model disagrees with, plus the big model's own
     token at that point. So every big-model pass yields between 1 and γ+1 tokens.
The output is EXACTLY what the big model would have generated greedily — the draft only changes speed.
Speed-up ≈ tokens per big-model pass, which depends on how often the draft agrees (acceptance rate).

Where KV transfer helps — a "cascade": the small model already read the prompt (say it tried to answer
first) and now we escalate to the big model. Normally the big model must prefill the whole prompt.
With the mapper: map the small cache -> the big model starts with zero prefill (just 16 exact tokens),
and the small model's cache is reused as-is for drafting. Nobody re-reads the prompt.

Strategies compared per prompt:
  ar_prefill   big prefill + plain greedy, one pass per token        (reference output)
  sd_prefill   big prefill + speculative decoding                     (must equal the reference exactly)
  sd_mapped    mapped cache (+16 exact) + speculative decoding        (no prefill; output may differ a bit,
                                                                        because the big model's "memory" is approximate)
Run:  .venv/bin/python mini/step6_specdec.py
"""
import os

import numpy as np
import torch
from transformers import AutoModelForCausalLM

from kvmap import load_mapper, make_cache, map_cache, with_exact_prefix

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
SMALL, BIG = "Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B"
PROMPT, NEW, GAMMA, P_EXACT = 512, 64, 4, 16
docs = np.load(os.path.expanduser("~/.cache/kvx/fineweb_Qwen_Qwen3-0.6B_128x1024_skip0.npy"))[120:124]
prompts = [torch.tensor(d[None, :PROMPT], dtype=torch.long, device=DEVICE) for d in docs]


def load(name):
    return AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).to(DEVICE).eval()


# --------------------------------------------------------------------------- the decoding loops
# Invariant (keeps the bookkeeping simple): for the committed tokens `seq`, every cache holds
# KV for a prefix of seq[:-1]. Each forward feeds exactly the tokens a cache is still missing.
@torch.no_grad()
def feed(model, cache, seq):
    """Run the tokens the cache hasn't seen yet. Returns their logits (n_fed, vocab)."""
    have = cache.get_seq_length()
    return model(input_ids=torch.tensor([seq[have:]], device=DEVICE), cache=cache).logits[0]


def crop_to(cache, n):
    extra = cache.get_seq_length() - n
    if extra > 0:
        cache.crop(-extra)     # negative = "remove this many from the end"


def greedy(target, t_cache, seq):
    seq = list(seq)
    for _ in range(NEW):
        seq.append(int(feed(target, t_cache, seq)[-1].argmax()))
    return seq[-NEW:], {"big_passes": NEW}


def speculative(target, draft, t_cache, d_cache, seq):
    seq, start = list(seq), len(seq)
    passes = drafted = accepted = 0
    while len(seq) - start < NEW:
        # 1. draft γ tokens with the small model
        guess = []
        for _ in range(GAMMA):
            guess.append(int(feed(draft, d_cache, seq + guess)[-1].argmax()))
        # 2. one big-model pass over [missing tokens + all guesses]
        pred = feed(target, t_cache, seq + guess).argmax(-1).tolist()
        pred = pred[-(GAMMA + 1):]          # pred[i] = big model's choice for the slot of guess[i]
        # 3. accept the agreeing prefix, then take the big model's token at the first disagreement
        a = 0
        while a < GAMMA and guess[a] == pred[a]:
            a += 1
        n0 = len(seq)
        seq += guess[:a] + [pred[a]]
        crop_to(t_cache, n0 + a)            # drop KV of rejected guesses (restores the invariant)
        crop_to(d_cache, n0 + a)
        passes, drafted, accepted = passes + 1, drafted + GAMMA, accepted + a
    return seq[start:start + NEW], {"big_passes": passes, "accept_rate": accepted / drafted,
                                    "tokens_per_pass": NEW / passes}


# --------------------------------------------------------------------------- run
small = load(SMALL)
mapper = load_mapper(DEVICE)


def small_cache(ids):            # what the small model holds after "reading the prompt" (all but last token)
    with torch.no_grad():
        return small(input_ids=ids[:, :-1], use_cache=True).cache


mapped = [map_cache(mapper, [(l.keys, l.values) for l in small_cache(ids).layers]) for ids in prompts]
del mapper                       # 470 MB we no longer need; both models must now fit together
big = load(BIG)

rows = []
for i, ids in enumerate(prompts):
    seq = ids[0].tolist()

    @torch.no_grad()
    def own():                   # big model's own prefill — the cost sd_mapped avoids
        return big(input_ids=ids[:, :-1], use_cache=True).cache

    ref, st_ar = greedy(big, own(), seq)
    out_p, st_p = speculative(big, small, own(), small_cache(ids), seq)
    t_cache = make_cache(with_exact_prefix(big, ids[:, :-1], mapped[i], P_EXACT))
    out_m, st_m = speculative(big, small, t_cache, small_cache(ids), seq)

    first_diff = next((j for j in range(NEW) if out_m[j] != ref[j]), NEW)
    rows.append({"sd_prefill_exact": out_p == ref, **{f"p_{k}": v for k, v in st_p.items()},
                 **{f"m_{k}": v for k, v in st_m.items()},
                 "m_match": float(np.mean([a == b for a, b in zip(out_m, ref)])), "m_first_diff": first_diff})
    print(f"prompt {i}: sd_prefill == reference? {out_p == ref}   "
          f"accept prefill {st_p['accept_rate']:.0%} / mapped {st_m['accept_rate']:.0%}   "
          f"mapped output matches reference for the first {first_diff}/{NEW} tokens")
    if i == 0:
        tok = __import__("transformers").AutoTokenizer.from_pretrained(BIG)
        print("   reference :", repr(tok.decode(ref[:40])))
        print("   sd_mapped :", repr(tok.decode(out_m[:40])))

avg = lambda k: float(np.mean([r[k] for r in rows]))
print(f"\nAveraged over {len(rows)} prompts, {NEW} new tokens, γ={GAMMA}:")
print(f"{'':12s}{'big prefill':>14s}{'big passes':>12s}{'accept':>9s}{'tok/pass':>10s}{'= reference':>13s}")
print(f"{'ar_prefill':12s}{PROMPT - 1:>10d} tok{NEW:>12d}{'-':>9s}{1.0:>10.2f}{'100%':>13s}")
print(f"{'sd_prefill':12s}{PROMPT - 1:>10d} tok{avg('p_big_passes'):>12.1f}{avg('p_accept_rate'):>9.0%}"
      f"{avg('p_tokens_per_pass'):>10.2f}{avg('sd_prefill_exact'):>13.0%}")
print(f"{'sd_mapped':12s}{P_EXACT:>10d} tok{avg('m_big_passes'):>12.1f}{avg('m_accept_rate'):>9.0%}"
      f"{avg('m_tokens_per_pass'):>10.2f}{avg('m_match'):>13.0%}")
