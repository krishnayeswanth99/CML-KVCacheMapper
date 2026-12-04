"""Exact greedy speculative-decoding analysis with only one model resident at a time.

Greedy SD with draft D and target T is fully determined by the teacher-forced agreement sequence
    match[i] = argmax D(· | prompt, y[:i]) == y[i],   y = T's greedy output.
When drafts are accepted they *are* y tokens, so D's conditioning during real SD equals the
teacher-forced prefix. `simulate` replays the γ-draft/verify loop on match[] and gives the exact
step count. Projected wall-clock = steps × (γ·t_draft_step + t_verify), with latencies measured per model.

Phases (each loads a single model):
  A  target            y* = greedy(T, own prefill); stash T's prompt KV; time prefill/step/verify
  B  source            match_own = D(own prefill) vs y*; stash D's prompt KV; time prefill/step
  C  target + S→L map  y_m = greedy(T, mapped cache) [cascade handoff quality]; time the mapping
  D  source + L→S map  match_mapped = D(mapped from T) vs y*  [L→S mapped draft]
                       match_own_m  = D(own) vs y_m           [draft vs mapped target, sd_mapped]
"""
from __future__ import annotations

import os
import statistics

import torch

from .common import Timer, cache_layers, make_cache, prefill
from .evaluate import KVStash
from .mapper import map_with_exact_prefix
from .specdec import agreement, ar_generate


@torch.no_grad()
def teacher_forced_argmax(model, kv, ids: list[int], traj: list[int]) -> list[int]:
    """kv caches ids[:-1]. Returns argmax predictions for each position of traj."""
    cache = make_cache(kv)
    inp = torch.tensor([[ids[-1]] + traj[:-1]], device=model.device)
    return model(input_ids=inp, past_key_values=cache, use_cache=True).logits[0].argmax(-1).tolist()


def simulate(match: list[bool], gamma: int) -> dict:
    i = steps = acc = drafted = 0
    n = len(match)
    while i < n:
        a = 0
        while a < gamma and i + a < n and match[i + a]:
            a += 1
        steps += 1
        drafted += min(gamma, n - i)
        acc += a
        i += a + 1  # accepted drafts + the target's correction/bonus token
    return {"steps": steps, "accept_rate": acc / max(drafted, 1), "tokens_per_step": n / max(steps, 1),
            "token_agreement": sum(match) / max(n, 1)}


@torch.no_grad()
def _med_ms(dev, fn, reps=5):
    ts = []
    for i in range(reps + 1):
        with Timer(dev) as t:
            fn()
        if i:
            ts.append(t.ms)
    return statistics.median(ts)


@torch.no_grad()
def step_latency(model, ctx_len: int, n_tokens: int, dev) -> float:
    """Latency of one forward over n_tokens new tokens on top of a ctx_len cache."""
    kv = cache_layers(prefill(model, torch.randint(100, 1000, (1, ctx_len), device=dev))[0])
    inp = torch.randint(100, 1000, (1, n_tokens), device=dev)
    return _med_ms(dev, lambda: model(input_ids=inp, past_key_values=make_cache(kv), use_cache=True))


class SpecSim:
    def __init__(self, prompts: list[list[int]], out_dir: str, max_new: int, eos: set[int], dev):
        self.prompts, self.N, self.eos, self.dev = prompts, max_new, eos, dev
        self.stash_t = KVStash(os.path.join(out_dir, "stash_tgt"))
        self.stash_s = KVStash(os.path.join(out_dir, "stash_src"))
        self.state: dict = {"timing": {}}

    def ctx(self, ids):
        return torch.tensor([ids[:-1]], device=self.dev)

    def phase_a(self, tgt, gamma):
        ys = []
        for ids in self.prompts:
            kv = cache_layers(prefill(tgt, self.ctx(ids))[0])
            self.stash_t.put(self.ctx(ids), kv)
            ys.append(ar_generate(tgt, make_cache(kv), ids, self.N, self.eos))
        self.state["y_star"] = ys
        L = int(statistics.mean(map(len, self.prompts)))
        self.state["timing"].update(
            tgt_prefill_ms=_med_ms(self.dev, lambda: prefill(tgt, self.ctx(self.prompts[0]))),
            tgt_step_ms=step_latency(tgt, L, 1, self.dev),
            tgt_verify_ms=step_latency(tgt, L, gamma + 1, self.dev), mean_prompt_len=L)

    def phase_b(self, src):
        own = []
        for ids, y in zip(self.prompts, self.state["y_star"]):
            kv = cache_layers(prefill(src, self.ctx(ids))[0])
            self.stash_s.put(self.ctx(ids), kv)
            own.append([p == t for p, t in zip(teacher_forced_argmax(src, kv, ids, y), y)])
        self.state["match_own"] = own
        L = self.state["timing"]["mean_prompt_len"]
        self.state["timing"].update(
            src_prefill_ms=_med_ms(self.dev, lambda: prefill(src, self.ctx(self.prompts[0]))),
            src_step_ms=step_latency(src, L, 1, self.dev))

    def phase_c(self, tgt, m_sl, p: int):
        ym, agr = [], []
        for ids, y in zip(self.prompts, self.state["y_star"]):
            kv = map_with_exact_prefix(m_sl, self.stash_s.get(self.ctx(ids), self.dev), None, tgt, self.ctx(ids), p)
            out = ar_generate(tgt, make_cache(kv), ids, self.N, self.eos)
            ym.append(out)
            agr.append(agreement(y, out))
        self.state["y_mapped"], self.state["handoff_agreement"] = ym, agr
        s_kv = self.stash_s.get(self.ctx(self.prompts[0]), self.dev)
        self.state["timing"]["map_s2l_ms"] = _med_ms(
            self.dev, lambda: map_with_exact_prefix(m_sl, s_kv, None, tgt, self.ctx(self.prompts[0]), p))

    def phase_d(self, src, m_ls, p: int):
        mapped, own_m = [], []
        for ids, y, ym in zip(self.prompts, self.state["y_star"], self.state["y_mapped"]):
            kv_m = map_with_exact_prefix(m_ls, self.stash_t.get(self.ctx(ids), self.dev), None, src, self.ctx(ids), p)
            mapped.append([a == b for a, b in zip(teacher_forced_argmax(src, kv_m, ids, y), y)])
            kv_o = self.stash_s.get(self.ctx(ids), self.dev)
            own_m.append([a == b for a, b in zip(teacher_forced_argmax(src, kv_o, ids, ym), ym)])
        self.state["match_mapped_draft"], self.state["match_own_vs_mapped_tgt"] = mapped, own_m
        t_kv = self.stash_t.get(self.ctx(self.prompts[0]), self.dev)
        self.state["timing"]["map_l2s_ms"] = _med_ms(
            self.dev, lambda: map_with_exact_prefix(m_ls, t_kv, None, src, self.ctx(self.prompts[0]), p))

    def report(self, gammas=(2, 4, 6, 8)) -> dict:
        T = self.state["timing"]
        rep = {"timing_ms": T, "n_prompts": len(self.prompts), "max_new": self.N, "by_gamma": {}}
        agr = self.state["handoff_agreement"]
        rep["s2l_handoff_vs_true_greedy"] = {k: statistics.mean(float(a[k]) for a in agr)
                                             for k in ("exact", "first_divergence", "positional_match")}
        N = self.N
        # (scenario, strategy, agreement key or None for AR, handoff cost key)
        plan = [("S→L cascade", "ar_reprefill", None, "tgt_prefill_ms"),
                ("S→L cascade", "sd_reprefill", "match_own", "tgt_prefill_ms"),
                ("S→L cascade", "ar_mapped", None, "map_s2l_ms"),
                ("S→L cascade", "sd_mapped", "match_own_vs_mapped_tgt", "map_s2l_ms"),
                ("L→S draft", "sd_draft_prefill", "match_own", "src_prefill_ms"),
                ("L→S draft", "sd_draft_mapped", "match_mapped_draft", "map_l2s_ms")]
        for g in gammas:
            row = {}
            for scen, name, key, hk in plan:
                if key is None:
                    r = {"ms_per_token": T["tgt_step_ms"]}
                else:
                    sims = [simulate(m, g) for m in self.state[key]]
                    n_tok = sum(len(m) for m in self.state[key])
                    steps = sum(s["steps"] for s in sims)
                    r = {"accept_rate": statistics.mean(s["accept_rate"] for s in sims),
                         "tokens_per_step": n_tok / steps,
                         "token_agreement": statistics.mean(s["token_agreement"] for s in sims),
                         "ms_per_token": steps * (g * T["src_step_ms"] + T["tgt_verify_ms"]) / n_tok}
                r["handoff_ms"] = T.get(hk, float("nan"))
                r[f"proj_total_ms_{N}tok"] = r["handoff_ms"] + N * r["ms_per_token"]
                r["decode_speedup_vs_ar"] = T["tgt_step_ms"] / r["ms_per_token"]
                row[f"{scen} | {name}"] = r
            base = row["S→L cascade | ar_reprefill"][f"proj_total_ms_{N}tok"]
            for r in row.values():
                r["e2e_speedup_vs_ar_reprefill"] = base / r[f"proj_total_ms_{N}tok"]
            rep["by_gamma"][g] = row
        return rep
