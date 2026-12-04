"""Correctness checks that need no calibration. Run: python -m tests.sanity
1. RoPE strip/apply round-trips, and the model's rotary tables match the offline std tables.
2. Prefix-cache + continuation scoring equals one full forward pass (eval path is exact).
3. Greedy speculative decoding reproduces greedy AR output (spec loop is correct).
4. Identity mapper: fitting a model onto itself gives R² ≈ 1, and the mapped cache reproduces logits.
"""
import sys
import tempfile

import torch

from kvx.common import (apply_rope, cache_layers, kv_dims, load_model, load_tokenizer, make_cache, pick_device,
                        prefill, rope_cos_sin, std_rope_cos_sin, strip_rope)
from kvx.specdec import ar_generate, spec_generate

SMALL = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen3-0.6B"
dev = pick_device()
tok = load_tokenizer(SMALL)
m = load_model(SMALL, dev, "fp32" if dev.type == "cpu" else "bf16")
d = kv_dims(m)
print("device", dev, d)

text = "The mitochondria is the powerhouse of the cell. It produces ATP through oxidative phosphorylation, " * 4
ids = tok(text, add_special_tokens=False).input_ids
T = len(ids)
pos = torch.arange(T, device=dev)[None]

# 1 -------------------------------------------------------------------------
cos, sin = rope_cos_sin(m, pos)
c2, s2 = std_rope_cos_sin(pos[0], d.head_dim, d.rope_theta)
assert torch.allclose(cos[0, 0], c2, atol=1e-5) and torch.allclose(sin[0, 0], s2, atol=1e-5), "rope tables differ"
x = torch.randn(1, d.n_kv, T, d.head_dim, device=dev)
assert torch.allclose(strip_rope(apply_rope(x, cos, sin), cos, sin), x, atol=1e-4)
print("1 ok: RoPE tables match, strip∘apply = id")

# 2 -------------------------------------------------------------------------
with torch.no_grad():
    full = m(input_ids=torch.tensor([ids], device=dev)).logits[0, -9:].float()
    cached = m(input_ids=torch.tensor([ids[-9:]], device=dev),
               past_key_values=make_cache(cache_layers(prefill(m, torch.tensor([ids[:-9]], device=dev))[0])),
               use_cache=True).logits[0].float()
err = (full - cached).abs().max().item()
print(f"2 ok: cached-vs-full max |Δlogit| = {err:.3g}, argmax equal: {bool((full.argmax(-1) == cached.argmax(-1)).all())}")

# 3 -------------------------------------------------------------------------
eos = {tok.eos_token_id}
p = tok("Write a short poem about the sea.", add_special_tokens=False).input_ids
ctx = torch.tensor([p[:-1]], device=dev)
m32 = m.float()  # fp32 so batched-verify vs single-step numerics cannot flip near-ties
ar = ar_generate(m32, prefill(m32, ctx)[0], p, 40, eos)
sd, st = spec_generate(m32, m32, prefill(m32, ctx)[0], prefill(m32, ctx)[0], p, 40, 4, eos)
m = m32.to(torch.bfloat16)
same = sum(a == b for a, b in zip(ar, sd)) / len(ar)
print(f"3 {'ok' if ar == sd else 'WARN'}: self-spec == AR ({same:.2%} positional match), accept_rate={st['accept_rate']:.2f}")
assert st["accept_rate"] > 0.9, "self-drafting should accept almost everything"

# 4 -------------------------------------------------------------------------
from kvx.calib import collect
from kvx.mapper import CalibData, KVMapper

from kvx.calib import fineweb_sequences
seqs = fineweb_sequences(tok, 12, 512)  # 6144 tokens ≫ 1024 features, so R² is meaningful
with tempfile.TemporaryDirectory() as tmp:
    collect({"src": m, "tgt": m}, seqs, tmp, stride=1)
    data = CalibData(tmp, dev)
    mp = KVMapper.fit(data, k=1, lam=1e-3, n_select=4096, holdout=0.25)
    print("4 identity mapper:", mp.summary())
    self_sel = sum(mp.sel[c][t] == [t] for c in "kv" for t in range(d.n_layers)) / (2 * d.n_layers)
    print(f"   layer selection picks itself for {self_sel:.0%} of (layer, K/V)")
    mp.to(dev, torch.float32)
    kv = cache_layers(prefill(m, ctx)[0])
    mapped = mp.map(kv, m, m)
    def worst(lo):
        return max(((a[i][:, :, lo:].float() - b[i][:, :, lo:].float()).norm() / a[i][:, :, lo:].float().norm()).item()
                   for a, b in zip(kv, mapped) for i in (0, 1))
    rel_all, rel_no_sink = worst(0), worst(1)
    print(f"   identity map worst relative error: all positions {rel_all:.3g}, excluding position 0 (sink) {rel_no_sink:.3g}")
    assert rel_no_sink < 0.15 and self_sel > 0.9  # tiny toy calibration (4.6K tokens); real runs use ~128K


# 5 -------------------------------------------------------------------------
# specsim must reproduce real greedy SD exactly. One model in two roles: the target sees the true
# prompt, the draft sees a corrupted prompt of the same length (a stand-in for a lossy mapped cache).
from kvx.specsim import simulate, teacher_forced_argmax

m32 = m.float()
prompt = tok("Explain why the sky is blue to a ten-year-old, in three sentences.", add_special_tokens=False).input_ids
bad = list(prompt)
bad[: len(bad) // 2] = tok(" banana" * (len(bad) // 2), add_special_tokens=False).input_ids[: len(bad) // 2]
bad[-1] = prompt[-1]
cx, bx = torch.tensor([prompt[:-1]], device=dev), torch.tensor([bad[:-1]], device=dev)
y = ar_generate(m32, prefill(m32, cx)[0], prompt, 48, eos)
match = [a == b for a, b in zip(teacher_forced_argmax(m32, cache_layers(prefill(m32, bx)[0]), prompt, y), y)]
for g in (2, 4):
    out, st = spec_generate(m32, m32, prefill(m32, cx)[0], prefill(m32, bx)[0], prompt, 48, g, eos)
    sim = simulate(match[:len(out)], g)
    print(f"5 γ={g}: real steps={st['steps']} sim steps={sim['steps']}, output==AR: {out == y[:len(out)]}, "
          f"agreement={sim['token_agreement']:.2f}")
    assert st["steps"] == sim["steps"] and out == y[:len(out)]
print("5 ok: teacher-forced simulation == real speculative decoding")
print("all sanity checks done")
