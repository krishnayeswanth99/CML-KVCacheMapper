"""Latency of the three paths on the running service, one request at a time, across prompt lengths:
  small_only : the small model answers (no escalation)
  reprefill  : escalate, big model re-reads the prompt
  mapped     : escalate, big model gets the mapped cache + exact prefix

  python -m service.bench_client --url http://localhost:8000 --tokenizer Qwen/Qwen3-4B --out runs/service/latency.json
"""
from __future__ import annotations

import argparse
import json
import os
import statistics

import requests
from transformers import AutoTokenizer


def make_prompt(tok, n_tokens: int, files: list[str]) -> str:
    text = "\n\n".join(open(f, encoding="utf-8", errors="ignore").read() for f in files if os.path.exists(f))
    ids = tok(text, add_special_tokens=False).input_ids
    while len(ids) < n_tokens:
        ids = ids + ids
    return tok.decode(ids[:n_tokens])


def post(url, body):
    r = requests.post(url + "/generate", json=body, timeout=600)
    r.raise_for_status()
    return r.json()


def med(rows, key):
    return statistics.median(r[key] for r in rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://localhost:8000")
    p.add_argument("--tokenizer", default="Qwen/Qwen3-4B")
    p.add_argument("--lengths", type=int, nargs="+", default=[512, 1024, 2048, 4096, 8192])
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--max-new", type=int, default=32)
    p.add_argument("--text-files", nargs="+", default=["README.md", "TODO.md"])
    p.add_argument("--out", default="runs/service/latency.json")
    a = p.parse_args()

    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    print(requests.get(a.url + "/health", timeout=30).json())
    modes = {"small_only": {"escalate": False},
             "reprefill": {"escalate": True, "handoff": "reprefill"},
             "mapped": {"escalate": True, "handoff": "mapped"}}
    results = []
    for n in a.lengths:
        prompt = make_prompt(tok, n, a.text_files)
        rows = {m: [] for m in modes}
        toks = {}
        for rep in range(a.reps + 1):                      # rep 0 is a warm-up and is dropped
            for m, extra in modes.items():                 # interleaved, so drift hits all modes equally
                r = post(a.url, {"prompt": prompt, "max_new_tokens": a.max_new, "return_tokens": True, **extra})
                if rep:
                    rows[m].append(r)
                    toks[m] = r["token_ids"]
        agree = sum(x == y for x, y in zip(toks["reprefill"], toks["mapped"])) / max(len(toks["reprefill"]), 1)
        row = {"prompt_tokens": rows["mapped"][0]["prompt_tokens"], "mapped_vs_reprefill_token_match": agree}
        for m in modes:
            for k in ("small_prefill_ms", "handoff_ms", "escalation_ttft_ms", "ttft_ms", "total_ms"):
                row[f"{m}_{k}"] = med(rows[m], k)
        row["escalation_ttft_speedup"] = row["reprefill_escalation_ttft_ms"] / row["mapped_escalation_ttft_ms"]
        row["ttft_speedup_whole_request"] = row["reprefill_ttft_ms"] / row["mapped_ttft_ms"]
        results.append(row)
        print(f"T={row['prompt_tokens']:5d}  escalation TTFT  reprefill {row['reprefill_escalation_ttft_ms']:7.1f} ms"
              f"  mapped {row['mapped_escalation_ttft_ms']:7.1f} ms  ({row['escalation_ttft_speedup']:.2f}x)"
              f"   | whole request {row['ttft_speedup_whole_request']:.2f}x   match {agree:.2f}")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump({"args": vars(a), "health": requests.get(a.url + "/health", timeout=30).json(), "rows": results},
              open(a.out, "w"), indent=2)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
