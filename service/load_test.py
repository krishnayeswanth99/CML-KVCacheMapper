"""Load test: N concurrent clients send requests (a fraction of them escalated) and we report throughput,
latency percentiles and an estimated cost per 1,000 requests.

  python -m service.load_test --handoff mapped   --concurrency 1 2 4 8 --price-per-hour 0.85 --out runs/service/load_mapped.json
  python -m service.load_test --handoff reprefill --concurrency 1 2 4 8 --price-per-hour 0.85 --out runs/service/load_reprefill.json
Add --all-big to send every request straight through the big model path (the "no cascade" baseline
is approximated as escalate=True for all requests, which also pays the small prefill).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import time
from concurrent.futures import ThreadPoolExecutor

import requests
from transformers import AutoTokenizer

from service.bench_client import make_prompt


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://localhost:8000")
    p.add_argument("--tokenizer", default="Qwen/Qwen3-4B")
    p.add_argument("--handoff", choices=["mapped", "reprefill"], default="mapped")
    p.add_argument("--prompt-tokens", type=int, nargs="+", default=[1024, 2048, 4096], help="lengths are drawn at random")
    p.add_argument("--escalate-frac", type=float, default=0.3)
    p.add_argument("--all-big", action="store_true")
    p.add_argument("--max-new", type=int, default=32)
    p.add_argument("--concurrency", type=int, nargs="+", default=[1, 2, 4, 8])
    p.add_argument("--requests-per-level", type=int, default=60)
    p.add_argument("--price-per-hour", type=float, default=0.0, help="GPU $/hour, for the cost estimate")
    p.add_argument("--text-files", nargs="+", default=["README.md", "TODO.md"])
    p.add_argument("--out", default="runs/service/load.json")
    a = p.parse_args()

    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    prompts = {n: make_prompt(tok, n, a.text_files) for n in a.prompt_tokens}
    rng = random.Random(0)

    def one(i):
        n = rng.choice(a.prompt_tokens)
        esc = True if a.all_big else rng.random() < a.escalate_frac
        t = time.perf_counter()
        r = requests.post(a.url + "/generate", timeout=1800, json={
            "prompt": prompts[n], "max_new_tokens": a.max_new, "escalate": esc, "handoff": a.handoff})
        r.raise_for_status()
        return (time.perf_counter() - t) * 1e3, r.json()

    one(0)  # warm-up
    levels = []
    for c in a.concurrency:
        t0 = time.perf_counter()
        with ThreadPoolExecutor(c) as ex:
            res = list(ex.map(one, range(a.requests_per_level)))
        wall = time.perf_counter() - t0
        lat = [r[0] for r in res]
        rps = len(res) / wall
        row = {"concurrency": c, "requests": len(res), "wall_s": wall, "req_per_s": rps,
               "latency_ms_mean": statistics.mean(lat), "latency_ms_p50": pct(lat, 0.5),
               "latency_ms_p95": pct(lat, 0.95), "mean_queue_ms": statistics.mean(r[1]["queue_ms"] for r in res),
               "escalated_frac": sum(r[1]["handoff"] is not None for r in res) / len(res)}
        if a.price_per_hour:
            row["cost_per_1000_requests_usd"] = a.price_per_hour / (rps * 3600) * 1000
        levels.append(row)
        print(json.dumps(row))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump({"args": vars(a), "health": requests.get(a.url + "/health", timeout=30).json(), "levels": levels},
              open(a.out, "w"), indent=2)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
