"""python -m kvx.cli {calib,fit,eval,spec,bench} ...

Typical pipeline (small→big pair):
  calib : dump RoPE-stripped KV of both models on FineWeb-Edu
  fit   : fit S→L mapper (and L→S with --reverse) from the same calibration dump
  eval  : HellaSwag / ARC-C / WikiText-2 retention of the S→L transfer
  spec  : speculative-decoding experiments (cascade handoff S→L, mapped draft L→S)
  bench : prefill vs. mapping latency across prompt lengths
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import time

import torch

from .common import Timer, cache_layers, kv_dims, load_model, load_tokenizer, make_cache, mem_mb, pick_device, prefill, sync


def _dump(obj, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)
    print(f"wrote {path}")


# ----------------------------------------------------------------------------- calib
def cmd_calib(a):
    from .calib import collect, fineweb_sequences
    dev = pick_device(a.device)
    tok = load_tokenizer(a.src)
    seqs = fineweb_sequences(tok, a.n_seq, a.seq_len)
    from transformers import AutoConfig
    ds, dt = kv_dims(AutoConfig.from_pretrained(a.src)), kv_dims(AutoConfig.from_pretrained(a.tgt))
    print("src", a.src, ds, "\ntgt", a.tgt, dt)
    if (ds.n_kv, ds.head_dim) != (dt.n_kv, dt.head_dim):
        print("WARNING: KV geometry differs; the paper's matched-KV condition does not hold.")
    models = {"src": lambda: load_model(a.src, dev, a.dtype), "tgt": lambda: load_model(a.tgt, dev, a.dtype)}
    meta = collect(models, seqs, a.out, a.stride)
    print(json.dumps({k: v for k, v in meta.items() if k != "roles"}))


# ----------------------------------------------------------------------------- fit
def cmd_fit(a):
    from .mapper import CalibData, KVMapper
    dev = pick_device(a.device)
    data = CalibData(a.calib, dev)
    pairs = [("src", "tgt", a.out)]
    if a.reverse:
        pairs.append(("tgt", "src", a.reverse))
    for s, t, out in pairs:
        t0 = time.time()
        m = KVMapper.fit(data, s, t, k=a.k, lam=a.lam, n_fit=a.n_fit, n_select=a.n_select, strip=not a.no_strip)
        summ = m.summary() | {"fit_seconds": time.time() - t0, "direction": f"{s}->{t}",
                              "src_model": data.dims(s)["model"], "tgt_model": data.dims(t)["model"]}
        print(json.dumps(summ, indent=2))
        m.save(out)
        _dump(summ | {"sel": m.sel, "r2_holdout": m.meta["r2_holdout"], "r2_single": m.meta["r2_single"]},
              os.path.splitext(out)[0] + ".json")


def _load_pair(a, dev):
    from .mapper import KVMapper
    st = torch.load(a.mapper, map_location="cpu")
    src_name, tgt_name = st["meta"]["src"]["model"], st["meta"]["tgt"]["model"]
    del st
    mapper = KVMapper.load(a.mapper, dev, torch.bfloat16 if a.dtype == "bf16" else torch.float32)
    src, tgt = load_model(src_name, dev, a.dtype), load_model(tgt_name, dev, a.dtype)
    return src, tgt, mapper, load_tokenizer(tgt_name)


# ----------------------------------------------------------------------------- eval
def cmd_eval(a):
    from .evaluate import (KVStash, Scorer, add_retention, eval_gsm8k, eval_hotpot, eval_mc, eval_wikitext,
                           eval_winogrande)
    from .mapper import KVMapper
    dev = pick_device(a.device)
    res = {"mapper": a.mapper}

    def run(sc, tok, modes):
        out = {}
        for task in a.tasks:
            if task == "wikitext":
                out[task] = eval_wikitext(sc, tok, a.n_chunks, modes)
            elif task == "winogrande":
                out[task] = eval_winogrande(sc, tok, a.n, modes)
            elif task == "gsm8k":
                out[task] = eval_gsm8k(sc, tok, a.n_gen, modes)
            elif task == "hotpotqa":
                out[task] = eval_hotpot(sc, tok, a.n_gen, modes)
            else:
                out[task] = eval_mc(sc, tok, task, a.n, modes)
        return out

    if not a.low_mem:
        src, tgt, mapper, tok = _load_pair(a, dev)
        res["mapper_summary"] = mapper.summary()
        res.update(run(Scorer(src, tgt, mapper), tok, a.modes))
    else:
        # phase 1: small model only. Score 'source' and stash its caches. Phase 2: big model and mapper only.
        meta = torch.load(a.mapper, map_location="cpu")["meta"]
        tok = load_tokenizer(meta["tgt"]["model"])
        stash = KVStash(os.path.join(os.path.dirname(a.out) or ".", "kvstash"))
        src = load_model(meta["src"]["model"], dev, a.dtype)
        r1 = run(Scorer(src, None, stash=stash), tok, ["source"])
        del src
        _free_dev(dev)
        mapper = KVMapper.load(a.mapper, dev, torch.bfloat16 if a.dtype == "bf16" else torch.float32)
        tgt = load_model(meta["tgt"]["model"], dev, a.dtype)
        res["mapper_summary"] = mapper.summary()
        r2 = run(Scorer(None, tgt, mapper, stash=stash), tok, [m for m in a.modes if m != "source"])
        for task in a.tasks:
            merged = {**r1[task], **r2[task]}
            if "samples" in r1[task] and "samples" in r2[task]:
                # per-question rows come from both phases (same questions, same order): keep the source's too
                merged["samples"] = [{**a, **b} for a, b in zip(r1[task]["samples"], r2[task]["samples"])]
            res[task] = add_retention(merged) if task != "wikitext" else merged
    for task in a.tasks:
        print(task, json.dumps(res[task], indent=2))
    _dump(res, a.out)


def _free_dev(dev):
    import gc
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    elif dev.type == "mps":
        torch.mps.empty_cache()


# ----------------------------------------------------------------------------- spec
def _prompts(kind, tok, n, ctx_len):
    from datasets import load_dataset
    chat = tok.chat_template is not None

    def fmt(text):
        if chat:
            return tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                           add_generation_prompt=True, enable_thinking=False)
        return text + "\nAnswer:"

    if kind == "gsm8k":
        qs = load_dataset("openai/gsm8k", "main", split="test")["question"][:n]
        texts = [q + "\nSolve step by step." for q in qs]
    elif kind == "longdoc":
        from .calib import fineweb_sequences
        seqs = fineweb_sequences(tok, n, ctx_len, skip_docs=20000)  # disjoint from calibration docs
        texts = [tok.decode(s) + "\n\nSummarize the passage above in a few sentences." for s in seqs]
    else:
        raise ValueError(kind)
    return [tok(fmt(t), add_special_tokens=False).input_ids for t in texts]


def cmd_spec(a):
    from .mapper import KVMapper, map_with_exact_prefix
    from .specdec import agreement, ar_generate, run_strategy, spec_generate
    dev = pick_device(a.device)
    src, tgt, m_sl, tok = _load_pair(a, dev)
    m_ls = KVMapper.load(a.reverse_mapper, dev, m_sl.W["k"][0].dtype) if a.reverse_mapper else None
    eos = {tok.eos_token_id} | {i for i in [tok.convert_tokens_to_ids("<|im_end|>")] if isinstance(i, int)}
    prompts = _prompts(a.prompts, tok, a.n + 1, a.ctx_len)
    N, G, P = a.max_new, a.gamma, a.exact_prefix

    rows = []
    for pi, ids in enumerate(prompts):
        warm = pi == 0  # first prompt warms up kernels and is not recorded
        ctx = torch.tensor([ids[:-1]], device=dev)
        s_kv = cache_layers(prefill(src, ctx)[0])   # cascade stage-1 already has this
        t_kv = cache_layers(prefill(tgt, ctx)[0])   # for the L→S scenario: the target already has this
        S = {
            # --- S→L cascade handoff
            "ar_reprefill": lambda cb: (ar_generate(tgt, prefill(tgt, ctx)[0], ids, N, eos, cb), None),
            "sd_reprefill": lambda cb: spec_generate(tgt, src, prefill(tgt, ctx)[0], make_cache(s_kv), ids, N, G, eos, cb),
            "ar_mapped": lambda cb: (ar_generate(tgt, make_cache(map_with_exact_prefix(m_sl, s_kv, src, tgt, ctx, P)), ids, N, eos, cb), None),
            "sd_mapped": lambda cb: spec_generate(tgt, src, make_cache(map_with_exact_prefix(m_sl, s_kv, src, tgt, ctx, P)), make_cache(s_kv), ids, N, G, eos, cb),
            # --- L→S: draft cache for a target that already holds the context
            "sd_draft_prefill": lambda cb: spec_generate(tgt, src, make_cache(t_kv), prefill(src, ctx)[0], ids, N, G, eos, cb),
        }
        if m_ls is not None:
            S["sd_draft_mapped"] = lambda cb: spec_generate(tgt, src, make_cache(t_kv), make_cache(map_with_exact_prefix(m_ls, t_kv, tgt, src, ctx, P)), ids, N, G, eos, cb)
        res = {name: run_strategy(name, fn, dev) for name, fn in S.items()}
        ref = res["ar_reprefill"]["tokens"]
        for name, r in res.items():
            r.update(agreement(ref, r["tokens"]))
            r["prompt_len"] = len(ids)
            r["prompt"] = pi
        if not warm:
            rows.extend(res.values())
            print(f"[{pi}/{a.n}] len={len(ids)} " + "  ".join(
                f"{k}:{v['total_ms']:.0f}ms/acc{v.get('accept_rate', float('nan')):.2f}/match{v['positional_match']:.2f}"
                for k, v in res.items()))
        if pi == 0 and a.show:
            for k, v in res.items():
                print(f"--- {k}\n{tok.decode(v['tokens'])}")

    summary = {}
    for name in dict.fromkeys(r["strategy"] for r in rows):
        rs = [r for r in rows if r["strategy"] == name]
        keys = ["total_ms", "ttft_ms", "ms_per_token", "n_new", "accept_rate", "tokens_per_step",
                "positional_match", "first_divergence"]
        summary[name] = {k: statistics.mean(r[k] for r in rs) for k in keys if k in rs[0] and rs[0][k] is not None}
        summary[name]["exact_match_frac"] = statistics.mean(float(r["exact"]) for r in rs)
    print(json.dumps(summary, indent=2))
    _dump({"args": vars(a), "summary": summary, "rows": [{k: v for k, v in r.items() if k != "tokens"} for r in rows]}, a.out)


# ----------------------------------------------------------------------------- specsim
def cmd_specsim(a):
    """Exact greedy-SD acceptance and projected latency, one model resident at a time."""
    from .mapper import KVMapper
    from .specsim import SpecSim
    dev = pick_device(a.device)
    wdt = torch.bfloat16 if a.dtype == "bf16" else torch.float32
    meta = torch.load(a.mapper, map_location="cpu")["meta"]
    src_name, tgt_name = meta["src"]["model"], meta["tgt"]["model"]
    tok = load_tokenizer(tgt_name)
    eos = {tok.eos_token_id} | {i for i in [tok.convert_tokens_to_ids("<|im_end|>")] if isinstance(i, int)}
    out_dir = os.path.splitext(a.out)[0] + "_work"
    sim = SpecSim(_prompts(a.prompts, tok, a.n, a.ctx_len), out_dir, a.max_new, eos, dev)
    gmax = max(a.gammas)

    tgt = load_model(tgt_name, dev, a.dtype)
    print("phase A: target greedy reference");  sim.phase_a(tgt, gmax)
    del tgt; _free_dev(dev)

    src = load_model(src_name, dev, a.dtype)
    print("phase B: draft (own prefill) vs reference");  sim.phase_b(src)
    del src; _free_dev(dev)

    tgt = load_model(tgt_name, dev, a.dtype)
    m_sl = KVMapper.load(a.mapper, dev, wdt)
    print("phase C: target on S→L-mapped cache");  sim.phase_c(tgt, m_sl, a.exact_prefix)
    del tgt, m_sl; _free_dev(dev)

    src = load_model(src_name, dev, a.dtype)
    m_ls = KVMapper.load(a.reverse_mapper, dev, wdt)
    print("phase D: draft on L→S-mapped cache");  sim.phase_d(src, m_ls, a.exact_prefix)
    del src, m_ls; _free_dev(dev)

    rep = sim.report(tuple(a.gammas))
    rep["args"] = vars(a)
    for g, row in rep["by_gamma"].items():
        print(f"\nγ={g}")
        for name, r in row.items():
            print(f"  {name:38s} " + "  ".join(f"{k}={v:.3g}" for k, v in r.items()))
    print("S→L handoff vs true greedy:", rep["s2l_handoff_vs_true_greedy"])
    _dump(rep, a.out)


# ----------------------------------------------------------------------------- bench
def cmd_bench(a):
    from .calib import fineweb_sequences
    from .mapper import KVMapper
    dev = pick_device(a.device)
    src, tgt, m_sl, tok = _load_pair(a, dev)
    m_ls = KVMapper.load(a.reverse_mapper, dev, m_sl.W["k"][0].dtype) if a.reverse_mapper else None
    base = fineweb_sequences(tok, 1, max(a.lengths), skip_docs=30000)[0]

    def med(fn):
        ts = []
        for i in range(a.reps + 1):
            with Timer(dev) as t:
                fn()
            if i:  # drop the warmup
                ts.append(t.ms)
        return statistics.median(ts)

    out = []
    for T in a.lengths:
        ctx = torch.tensor([base[:T]], device=dev)
        s_kv = cache_layers(prefill(src, ctx)[0])
        t_kv = cache_layers(prefill(tgt, ctx)[0])
        r = {"T": T,
             "src_prefill_ms": med(lambda: prefill(src, ctx)),
             "tgt_prefill_ms": med(lambda: prefill(tgt, ctx)),
             "map_s2l_ms": med(lambda: m_sl.map(s_kv, src, tgt))}
        if m_ls is not None:
            r["map_l2s_ms"] = med(lambda: m_ls.map(t_kv, tgt, src))
        r["speedup_s2l"] = r["tgt_prefill_ms"] / r["map_s2l_ms"]
        if "map_l2s_ms" in r:
            r["speedup_l2s"] = r["src_prefill_ms"] / r["map_l2s_ms"]
        r["mem_mb"] = mem_mb(dev)
        print(json.dumps(r))
        out.append(r)
        del s_kv, t_kv
    _dump({"mapper": a.mapper, "params_M": m_sl.n_params() / 1e6, "device": str(dev), "rows": out}, a.out)


def cmd_hbench(a):
    """Time-to-first-token of each hybrid handoff vs. the big model's own full prefill, one model resident
    at a time (fits 4B+8B on an L4). Handoff = map the small model's cache + prefill the first p and last S
    tokens exactly on top of it. The small model's own prefill is reported separately: in a cascade it
    has already run."""
    import math
    from .calib import fineweb_sequences
    from .mapper import KVMapper, map_with_exact_prefix
    dev = pick_device(a.device)
    meta = torch.load(a.mapper, map_location="cpu")["meta"]
    tok = load_tokenizer(meta["tgt"]["model"])
    base = fineweb_sequences(tok, 1, max(a.lengths), skip_docs=30000)[0]

    def med(fn):
        ts = []
        for i in range(a.reps + 1):
            with Timer(dev) as t:
                fn()
            if i:  # drop the warmup
                ts.append(t.ms)
        return statistics.median(ts)

    rows = {T: {"T": T} for T in a.lengths}
    src_kv = {}
    src = load_model(meta["src"]["model"], dev, a.dtype)
    with torch.no_grad():
        for T in a.lengths:
            ctx = torch.tensor([base[:T]], device=dev)
            rows[T]["src_prefill_ms"] = med(lambda: prefill(src, ctx))
            src_kv[T] = [(k.cpu(), v.cpu()) for k, v in cache_layers(prefill(src, ctx)[0])]
    del src
    _free_dev(dev)
    mapper = KVMapper.load(a.mapper, dev, torch.bfloat16 if a.dtype == "bf16" else torch.float32)
    tgt = load_model(meta["tgt"]["model"], dev, a.dtype)

    def handoff(kv, ctx, p, S):
        T = ctx.shape[1]
        kv = map_with_exact_prefix(mapper, kv, None, tgt, ctx, p)
        if S > 0:
            cache = make_cache([(k[:, :, :T - S], v[:, :, :T - S]) for k, v in kv])
            tgt(input_ids=ctx[:, T - S:], past_key_values=cache, use_cache=True, logits_to_keep=1)

    with torch.no_grad():
        for T in a.lengths:
            ctx = torch.tensor([base[:T]], device=dev)
            kv = [(k.to(dev), v.to(dev)) for k, v in src_kv.pop(T)]
            r = rows[T]
            r["tgt_prefill_ms"] = med(lambda: prefill(tgt, ctx))
            for name, p, S in [("map", 0, 0), ("p16", 16, 0), ("p16_q64", 16, 64),
                               ("p16_f10", 16, max(0, math.ceil(0.10 * T) - 16)),
                               ("p16_f25", 16, max(0, math.ceil(0.25 * T) - 16))]:
                ms = med(lambda: handoff(kv, ctx, p, S))
                r[f"{name}_ms"] = ms
                r[f"{name}_speedup"] = r["tgt_prefill_ms"] / ms
            r["mem_mb"] = mem_mb(dev)
            print(json.dumps(r))
            del kv
    _dump({"mapper": a.mapper, "device": str(dev), "dtype": a.dtype, "rows": [rows[T] for T in a.lengths]}, a.out)


def main():
    p = argparse.ArgumentParser(prog="kvx")
    p.add_argument("--device", default=None)
    p.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("calib")
    c.add_argument("--src", default="Qwen/Qwen3-0.6B")
    c.add_argument("--tgt", default="Qwen/Qwen3-1.7B")
    c.add_argument("--n-seq", type=int, default=500)
    c.add_argument("--seq-len", type=int, default=1024)
    c.add_argument("--stride", type=int, default=4)
    c.add_argument("--out", required=True)

    f = sub.add_parser("fit")
    f.add_argument("--calib", required=True)
    f.add_argument("--k", type=int, default=4)
    f.add_argument("--lam", type=float, default=0.01)
    f.add_argument("--n-fit", type=int, default=None, help="use only the first N calibration tokens")
    f.add_argument("--n-select", type=int, default=16384)
    f.add_argument("--no-strip", action="store_true", help="ablation: map post-RoPE keys directly")
    f.add_argument("--out", required=True)
    f.add_argument("--reverse", default=None, help="also fit the L→S mapper to this path")

    e = sub.add_parser("eval")
    e.add_argument("--mapper", required=True)
    e.add_argument("--tasks", nargs="+", default=["hellaswag", "arc_challenge", "wikitext"],
                   help="hellaswag arc_challenge mmlu winogrande gsm8k hotpotqa wikitext")
    e.add_argument("--n", type=int, default=500)
    e.add_argument("--n-chunks", type=int, default=50)
    e.add_argument("--n-gen", type=int, default=100, help="questions for generation tasks (gsm8k, hotpotqa)")
    e.add_argument("--modes", nargs="+", default=["target", "transfer", "transfer_p64", "source"],
                   help="target | source | transfer | transfer_p<N> (target computes its own first N tokens)")
    e.add_argument("--low-mem", action="store_true", help="never hold both models: two phases via an on-disk KV stash")
    e.add_argument("--out", required=True)

    s = sub.add_parser("spec")
    s.add_argument("--mapper", required=True, help="S→L mapper")
    s.add_argument("--reverse-mapper", default=None, help="L→S mapper")
    s.add_argument("--prompts", default="gsm8k", choices=["gsm8k", "longdoc"])
    s.add_argument("--ctx-len", type=int, default=1024)
    s.add_argument("--n", type=int, default=20)
    s.add_argument("--max-new", type=int, default=128)
    s.add_argument("--gamma", type=int, default=4)
    s.add_argument("--exact-prefix", type=int, default=0, help="receiver computes its own first N tokens")
    s.add_argument("--show", action="store_true")
    s.add_argument("--out", required=True)

    ss = sub.add_parser("specsim")
    ss.add_argument("--mapper", required=True, help="S→L mapper")
    ss.add_argument("--reverse-mapper", required=True, help="L→S mapper")
    ss.add_argument("--prompts", default="gsm8k", choices=["gsm8k", "longdoc"])
    ss.add_argument("--ctx-len", type=int, default=1024)
    ss.add_argument("--n", type=int, default=30)
    ss.add_argument("--max-new", type=int, default=128)
    ss.add_argument("--gammas", type=int, nargs="+", default=[2, 4, 6, 8])
    ss.add_argument("--exact-prefix", type=int, default=0)
    ss.add_argument("--out", required=True)

    b = sub.add_parser("bench")
    b.add_argument("--mapper", required=True)
    b.add_argument("--reverse-mapper", default=None)
    b.add_argument("--lengths", type=int, nargs="+", default=[512, 1024, 2048, 4096, 8192])
    b.add_argument("--reps", type=int, default=3)
    b.add_argument("--out", required=True)

    h = sub.add_parser("hbench", help="TTFT of hybrid exact/mapped handoffs vs. full big-model prefill")
    h.add_argument("--mapper", required=True)
    h.add_argument("--lengths", type=int, nargs="+", default=[512, 1024, 2048, 4096, 8192])
    h.add_argument("--reps", type=int, default=5)
    h.add_argument("--out", required=True)

    a = p.parse_args()
    {"calib": cmd_calib, "fit": cmd_fit, "eval": cmd_eval, "spec": cmd_spec, "specsim": cmd_specsim,
     "bench": cmd_bench, "hbench": cmd_hbench}[a.cmd](a)


if __name__ == "__main__":
    main()
