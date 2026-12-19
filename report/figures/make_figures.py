"""Figures for the final report, built from the result JSONs in runs/.

Run from the repo root (needs matplotlib, which is not in requirements.txt):
    pip install matplotlib && python report/figures/make_figures.py

Writes fig1_handoff_ttft.png, fig2_mapped_context_gain.png, fig3_accuracy_by_mode.png next to this file.
Every number in these figures is also in a table in report/04_results.md (the figures are a view of
those tables, so readers who can't separate the colors still have the numbers).
"""
from __future__ import annotations

import json
import os
import random
import re
import string
from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "..", "..", "runs")
PAIRS = {"0.6B→4B": "gcp_hyb_q06_4b", "4B→8B": "gcp_hyb_q4_8b"}

# validated categorical order (light mode); text never wears a series color
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "figure.dpi": 150,
})


def load(pair, name):
    with open(os.path.join(RUNS, PAIRS[pair], name)) as f:
        return json.load(f)


# ----------------------------------------------------------------------------- paired bootstrap
def paired_ci(a, b, reps=3000, seed=0):
    """Mean of a−b and its 95% percentile bootstrap CI (resampling questions, both modes together)."""
    rng = random.Random(seed)
    d = [x - y for x, y in zip(a, b)]
    n = len(d)
    bs = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(reps))
    return sum(d) / n, bs[int(0.025 * reps)], bs[int(0.975 * reps)]


def _norm(s):
    s = s.lower()
    s = "".join(c for c in s if c not in string.punctuation)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def _f1(p, g):
    p, g = _norm(p).split(), _norm(g).split()
    c = sum((Counter(p) & Counter(g)).values())
    if c == 0:
        return 0.0
    pr, rc = c / len(p), c / len(g)
    return 2 * pr * rc / (pr + rc)


def mmlu_hits(pair):
    d = load(pair, "eval_mmlu_n1500.json")["mmlu"]
    return {m: [int(c) for c in v["items"]] for m, v in d.items() if isinstance(v, dict) and "items" in v}


def gsm_hits(pair):
    d = load(pair, "eval_gsm8k_n500.json")["gsm8k"]
    # modes whose per-question rows were saved (4B→8B 'source' rows were lost in that run; fixed later)
    modes = [m for m, v in d.items() if isinstance(v, dict) and "acc" in v and m in d["samples"][0]]
    return {m: [int(str(r.get(m)) == r["gold"]) for r in d["samples"]] for m in modes}


def hotpot_f1(pair):
    a = load(pair, "eval_hotpot_all.json")["hotpotqa"]["samples"]
    t = load(pair, "eval_hotpot_trunc.json")["hotpotqa"]["samples"]
    for x, y in zip(a, t):
        assert x["gold"] == y["gold"]
        x.update({k: v for k, v in y.items() if k.startswith("trunc_f")})
    modes = [m for m in a[0] if m not in ("gold", "type") and not m.endswith("_text")]
    return {m: [_f1(r[m], r["gold"]) for r in a] for m in modes}


# ----------------------------------------------------------------------------- figure 1
def fig1():
    """Handoff TTFT speed-up vs. context length (hbench), one panel per pair."""
    modes = [("map", "map only"), ("p16", "+ first 16 exact"), ("p16_q64", "+ last 64 exact"),
             ("p16_f10", "+ last 10% exact"), ("p16_f25", "+ last 25% exact")]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, pair in zip(axes, PAIRS):
        rows = load(pair, "hbench.json")["rows"]
        T = [r["T"] for r in rows]
        for (k, label), col in zip(modes, C):
            y = [r[f"{k}_speedup"] for r in rows]
            ax.plot(T, y, color=col, lw=2, marker="o", ms=4.5, mec="white", mew=1)
            ax.annotate(f"{label}  {y[-1]:.1f}×", (T[-1], y[-1]), xytext=(6, 0), textcoords="offset points",
                        va="center", fontsize=8, color=TEXT)
        ax.axhline(1, color=TEXT2, lw=1, ls="--")
        ax.text(T[1], 0.35, "below 1× = slower than the big model's own prefill", fontsize=7.5, color=TEXT2)
        ax.set_xscale("log", base=2)
        ax.set_xticks(T, [f"{t // 1024}K" if t >= 1024 else str(t) for t in T])
        ax.set_xlim(T[0] * 0.85, T[-1] * 3.6)
        ax.set_title(f"{pair}", loc="left", fontsize=10, color=TEXT)
        ax.set_xlabel("prompt tokens")
    axes[0].set_ylabel("TTFT speed-up vs. full big-model prefill")
    axes[0].set_ylim(0, 10)
    fig.suptitle("Handoff time-to-first-token: mapping + exact tokens vs. the big model's own prefill (L4, bf16)",
                 x=0.01, ha="left", fontsize=10.5, color=TEXT)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig1_handoff_ttft.png"), bbox_inches="tight")


# ----------------------------------------------------------------------------- figure 2
def fig2():
    """What the mapped context adds: hybrid minus the same exact tokens with no mapped context."""
    rows = []  # (label, {pair: (mean, lo, hi)})
    specs = [
        ("MMLU · exact question", "mmlu", "transfer_p16_q", "trunc_q"),
        ("MMLU · exact last 10%", "mmlu", "transfer_p16_f10", "trunc_f10"),
        ("MMLU · exact last 25%", "mmlu", "transfer_p16_f25", "trunc_f25"),
        ("GSM8K · exact question", "gsm", "transfer_p16_q", "trunc_q"),
        ("HotpotQA F1 · exact question", "hot", "transfer_p16_q", "trunc_q"),
        ("HotpotQA F1 · exact last 10%", "hot", "transfer_p16_f10", "trunc_f10"),
        ("HotpotQA F1 · exact last 25%", "hot", "transfer_p16_f25", "trunc_f25"),
    ]
    data = {p: {"mmlu": mmlu_hits(p), "gsm": gsm_hits(p), "hot": hotpot_f1(p)} for p in PAIRS}
    for label, task, a, b in specs:
        rows.append((label, {p: tuple(100 * x for x in paired_ci(data[p][task][a], data[p][task][b]))
                             for p in PAIRS}))
    fig, ax = plt.subplots(figsize=(8, 4.4))
    off = {"0.6B→4B": -0.17, "4B→8B": 0.17}
    for i, (label, vals) in enumerate(rows):
        for (pair, (m, lo, hi)), col in zip(vals.items(), C):
            y = i + off[pair]
            ax.plot([lo, hi], [y, y], color=col, lw=2, solid_capstyle="round")
            ax.plot(m, y, "o", color=col, ms=8, mec="white", mew=1.5, label=pair if i == 0 else None)
            ax.annotate(f"{m:+.1f}", (hi, y), xytext=(5, 0), textcoords="offset points", va="center",
                        fontsize=7.5, color=TEXT)
    ax.axvline(0, color=TEXT2, lw=1)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("points gained from the mapped context (paired 95% bootstrap CI)")
    ax.set_title("Mapped context vs. the same exact tokens with no context before them",
                 loc="left", fontsize=10.5, color=TEXT)
    ax.legend(frameon=False, loc="upper right", labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig2_mapped_context_gain.png"), bbox_inches="tight")
    return rows


# ----------------------------------------------------------------------------- figure 3
def fig3():
    """Accuracy by condition, per task and pair."""
    conds = [("source", "small model alone"), ("trunc_q", "big model, question only"),
             ("transfer_p16_q", "hybrid: mapped + exact question"), ("target", "big model, full prompt")]
    tasks = []
    for p in PAIRS:
        mm, gs, hp = mmlu_hits(p), gsm_hits(p), hotpot_f1(p)
        hot_src = load(p, "eval_hotpot_all.json")["hotpotqa"]["source"]["f1"]  # source rows were not saved
        tasks.append((f"MMLU (acc)\n{p}", {c: sum(mm[c]) / len(mm[c]) for c, _ in conds}))
        tasks.append((f"GSM8K (acc)\n{p}", {c: sum(gs[c]) / len(gs[c]) if c in gs else None for c, _ in conds}))
        tasks.append((f"HotpotQA (F1)\n{p}",
                      {c: (hot_src if c == "source" else sum(hp[c]) / len(hp[c])) for c, _ in conds}))
    # where per-question rows are missing, use the recorded aggregate accuracy
    for name, v in tasks:
        for c, _ in conds:
            if v[c] is None:
                v[c] = load("0.6B→4B" if "0.6B" in name else "4B→8B", "eval_gsm8k_n500.json")["gsm8k"][c]["acc"]
    fig, ax = plt.subplots(figsize=(10, 3.9))
    w = 0.2
    for j, ((c, label), col) in enumerate(zip(conds, C)):
        xs = [i + (j - 1.5) * (w + 0.02) for i in range(len(tasks))]
        ys = [v[c] for _, v in tasks]
        ax.bar(xs, ys, width=w, color=col, label=label, edgecolor="white", linewidth=1)
        if c == "transfer_p16_q":
            for x, y in zip(xs, ys):
                ax.text(x, y + 0.015, f"{y:.2f}", ha="center", fontsize=7, color=TEXT)
    ax.set_xticks(range(len(tasks)), [t[0] for t in tasks], fontsize=8)
    ax.set_ylim(0, 1)
    ax.set_ylabel("score")
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, ncol=4, loc="upper left", bbox_to_anchor=(0, 1.13), fontsize=8.5, labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig3_accuracy_by_mode.png"), bbox_inches="tight")


if __name__ == "__main__":
    fig1()
    rows = fig2()
    fig3()
    for label, vals in rows:
        print(label, {p: tuple(round(x, 1) for x in v) for p, v in vals.items()})
