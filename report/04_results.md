# 4. Results

Each table names the JSON it comes from (paths relative to the repo root). Bold marks the rows the report's argument rests on. Suggested ordering for the report:
- **4.1–4.4:** core transfer, as a reproduction of Heo et al.
- **4.5–4.7:** the hybrid study, our main contribution.
- **4.8–4.10:** speed and systems.

---

## 4.1 Mapper fit (held-out R²)

`runs/q06_4b/s2l_k4.json`, `runs/q17_8b/s2l_k4.json`, `runs/gcp_q4_8b/s2l_k8.json`, `l2s_*.json`

| Pair | k | S→L K | S→L V | L→S K | L→S V | Params |
|---|---|---|---|---|---|---|
| 0.6B → 4B | 4 | 0.704 | 0.551 | 0.749 | 0.635 | 302M |
| 1.7B → 8B | 4 | 0.722 | 0.563 | 0.744 | 0.601 | 302M |
| 4B → 8B | 8 | **0.803** | **0.674** | – | – | – |
| Paper, Qwen 14B → 32B† | – | 0.75 | 0.56 | – | – | – |

- **λ sweep** (1, 10, 100, 1000, 3000; standardized units): all within ~0.003 R² on both pairs (`lambda_sweep.txt`).
- **λ = 0.01 at 115K tokens** (investigation E, `runs/gcp_q06_4b/s2l_k4_lam0.01.json`): R² 0.702 / 0.531 vs. 0.704 / 0.551 at λ=1000.
- **Reproducibility:** rebuilding the 0.6B→4B mapper on the L4 gives identical R² (0.7039 / 0.5506).

## 4.2 Ablations, 1.7B → 8B

`runs/q17_8b/eval_k*.json`, `s2l_k*.json`

| Variant | R² K | R² V | HellaSwag transfer | WikiText transfer | WikiText p64 |
|---|---|---|---|---|---|
| k=1 | 0.665 | 0.478 | 0.501 | 14.42 (worse than no context) | 11.19 |
| k=2 | 0.698 | 0.530 | 0.540 | 12.71 | 11.00 |
| k=4 (default) | 0.722 | 0.563 | 0.551 | 11.82 | 10.82 |
| **k=8** | **0.736** | **0.584** | **0.569** | **11.37** | **10.63** |
| k=4, 8K fit tokens | 0.649 | 0.424 | 0.523 | 12.83 | 11.14 |
| k=4, 32K fit tokens | 0.697 | 0.515 | 0.542 | 12.06 | 10.92 |
| k=4, no RoPE stripping | 0.732 | 0.563 | 0.542 | 11.96 | 10.90 |

WikiText no-context = 12.80, target = 9.33. More source layers and more data both still help, so the linear mapper isn't saturated. RoPE stripping barely matters within a family, matching the paper.

## 4.3 Core transfer quality

### WikiText-2 perplexity (lower is better)

`runs/q06_4b/eval_k4.json`, `runs/q17_8b/eval_k4.json`

| Condition | 0.6B → 4B | 1.7B → 8B |
|---|---|---|
| target (big model, own prefill) | 13.12 | 9.33 |
| transfer_p64 (+64 exact first tokens) | 15.17 (59% of gap recovered) | 10.82 (57%) |
| transfer (mapped only) | 16.82 (26%) | 11.82 (28%) |
| no context (big model) | 18.15 | 12.80 |
| source (small model alone) | 20.47 | 16.25 |
| KL / top-1 agreement, transfer | 0.327 / 82.6% | 0.262 / 84.5% |
| KL / top-1 agreement, transfer_p64 | 0.237 / 85.4% | 0.189 / 87.0% |

### Multiple choice, 0-shot (acc_norm, n=1000, ±~3 pts)

`runs/q06_4b/eval_k4.json`, `runs/q17_8b/eval_k4.json`; exact-prefix rerun in `runs/gcp_q06_4b/eval_mc_p4p16.json`

| Condition | HellaSwag 4B | ARC-C 4B | HellaSwag 8B | ARC-C 8B |
|---|---|---|---|---|
| target | 0.587 | 0.540 | 0.639 | 0.569 |
| transfer | 0.504 | 0.329 | 0.551 | 0.432 |
| source | 0.477 | 0.333 | 0.540 | 0.428 |

The A100 run's `transfer_p64` row is **invalid** and must not be reported: HellaSwag/ARC prompts are shorter than 64 tokens, so the big model read the whole prompt (investigation G). Use the p4/p16 rerun instead (0.6B→4B, L4):

| Condition | HellaSwag | ARC-C |
|---|---|---|
| target | 0.591 | 0.541 |
| transfer | 0.508 | 0.335 |
| transfer_p4 | 0.539 | 0.344 |
| **transfer_p16** | **0.558** | **0.424** |
| source | 0.479 | 0.338 |

### The paper's harder benchmarks, 0.6B → 4B (L4)

`runs/gcp_q06_4b/eval_{mmlu,gsm8k,wino}.json`; retention in brackets

| Condition | MMLU 5-shot (n=1000) | GSM8K 8-shot CoT (n=100) | WinoGrande (n=1267) |
|---|---|---|---|
| target | 0.692 | 0.88 | 0.657 |
| transfer | 0.415 (60%) | 0.01 (1%) | 0.553 (84%) |
| transfer_p4 | 0.409 (59%) | – | 0.560 (85%) |
| transfer_p16 | 0.420 (61%) | 0.00 (0%) | 0.640 (97%)* |
| transfer_shared (few-shot exact, question mapped) | 0.381 (55%) | 0.03 (3%) | – |
| **source** | **0.468 (68%)** | **0.45 (51%)** | **0.566 (86%)** |

\* WinoGrande prompts are only ~15–25 tokens, so with 16 exact tokens the big model reads most of the prompt itself.

From a 0.6B source, the mapped cache is *below* the small model alone on MMLU and GSM8K. Making the few-shot block exact doesn't help: the mapped tokens that hurt are the question's.

### Stronger source: 4B → 8B, k=8 (L4, `--low-mem`)

`runs/gcp_q4_8b/eval_{mmlu,gsm8k}.json` (small n; superseded by 4.6)

| Condition | MMLU (n=200, ±3.3) | GSM8K (n=30, ±7) |
|---|---|---|
| target (8B) | 0.77 | 0.90 |
| transfer | 0.69 (90%) | 0.83 (93%) |
| transfer_p16 | 0.69 (90%) | – |
| transfer_shared | 0.70 (91%) | 0.70 (78%) |
| source (4B) | 0.70 | 0.73 |

Retention jumps from 60% to 90% (MMLU) and from 1% to 93% (GSM8K) with the bigger source, into the paper's good-pair range. At n=500 (4.6), 4B→8B GSM8K is transfer 0.768 vs. source 0.846, so the "beats the 4B model alone" result at n=30 **did not hold**.

## 4.4 Comparison with the paper's retention

Paper numbers marked † come from a summary of its appendix. Check them in the PDF.

| | HellaSwag | ARC-C | GSM8K |
|---|---|---|---|
| Paper, good pairs† | 93–98% | 91–101% | 69% (8B→32B) |
| Paper, failed pairs† | 59–68% | 41–44% | 2–3% |
| Ours 0.6B→4B | 86% | 61% | 1% |
| Ours 1.7B→8B | 86% | 76% | – |
| Ours 4B→8B (n=500) | – | – | 86% |
| Ours, small model alone | 81–85% | 62–75% | 51% (0.6B), 95% (4B) |

The small-model row shows that retention flatters small pairs, so always report it alongside.

---

## 4.5 Hybrid study: MMLU 5-shot, n=1500 (acc)

`runs/gcp_hyb_q06_4b/eval_mmlu_n1500.json`, `runs/gcp_hyb_q4_8b/eval_mmlu_n1500.json` (per-question `items` strings). The `trunc_*` modes are the no-context controls.

| Mode | exact | 0.6B → 4B | 4B → 8B |
|---|---|---|---|
| target | 100% | 0.689 | 0.745 |
| source (small model alone) | – | 0.470 | 0.689 |
| transfer_p16 | 3.3% | 0.413 | 0.672 |
| **transfer_p16_q** | **18.3%** | **0.687** | **0.740** |
| trunc_q (question only) | 15.0% | 0.655 | 0.718 |
| transfer_p16_f10 | 10% | 0.512 | 0.685 |
| trunc_f10 | 10% | 0.519 | 0.570 |
| transfer_p16_f25 | 25% | 0.685 | 0.741 |
| trunc_f25 | 25% | 0.671 | 0.719 |

Paired differences, in points, with 95% bootstrap CIs:

| Comparison | 0.6B → 4B | 4B → 8B |
|---|---|---|
| **p16_q − trunc_q** (does the mapped 5-shot block add information?) | **+3.2 [+1.5, +5.0]** | **+2.2 [+0.5, +3.9]** |
| p16_q − source | +21.7 [+18.7, +24.5] | **+5.1 [+3.0, +7.2]** |
| p16_f10 − trunc_f10 | −0.7 [−3.3, +1.8] | **+11.5 [+8.9, +14.3]** |
| p16_f25 − trunc_f25 | +1.3 [−0.3, +3.0] | +2.3 [+0.7, +3.9] |
| p16_f25 − target | −0.5 [−1.9, +1.0] | −0.4 [−1.7, +0.9] |
| p16_q − p16 | +27.4 [+24.3, +30.5] | +6.8 [+4.7, +9.0] |

An earlier n=500 run (`eval_mmlu.json`, `eval_mmlu_trunc.json`) overlaps these questions and agrees. It also has `transfer` (0.450 / 0.704) and `transfer_q` (0.716 / 0.754), which match `transfer_p16` and `transfer_p16_q`. Use n=1500 in the report.

## 4.6 Hybrid study: GSM8K 8-shot CoT, n=500 (acc)

`runs/gcp_hyb_q06_4b/eval_gsm8k_n500.json`, `runs/gcp_hyb_q4_8b/eval_gsm8k_n500.json` (every prediction in `samples`)

| Mode | exact | 0.6B → 4B | 4B → 8B |
|---|---|---|---|
| target | 100% | 0.846 | 0.888 |
| source | – | 0.484 | 0.846 |
| transfer | 0% | 0.03 (n=100, `eval_gsm8k.json`) | **0.768** |
| transfer_p16 | 1.4% | 0.012 | 0.714 |
| **transfer_p16_q** | **7.1%** | **0.792** | 0.712 |
| trunc_q (question only) | 5.7% | 0.560 | 0.498 |

| Comparison | 0.6B → 4B | 4B → 8B |
|---|---|---|
| **p16_q − trunc_q** | **+23.2 [+18.8, +27.8]** | **+21.4 [+16.6, +26.0]** |
| p16_q − source | **+30.8 [+25.8, +35.8]** | n/a (per-question source rows not saved in this run) |
| p16_q − target | −5.4 [−9.4, −1.6] | −17.6 (unpaired) |
| transfer − trunc_q | – | +27.0 [+22.2, +31.6] |
| **p16 − transfer** (exact sink) | – | **−5.4 [−8.6, −2.4]** |
| p16_q − transfer | – | −5.6 [−10.2, −1.0] |

Mean generated tokens (4B→8B): target 99, transfer 155, p16 151, p16_q 109, trunc_q 86. The mapped modes ramble more.

## 4.7 Hybrid study: HotpotQA distractor, n=500 (~1.5K-token contexts)

`runs/gcp_hyb_*/eval_hotpot_all.json` (every prediction in `samples`), `eval_hotpot_trunc.json` (trunc_f10/f25; same questions in the same order)

Each cell: EM / F1 / length-controlled contains. Mean answer length in words in brackets.

| Mode | exact | 0.6B → 4B | 4B → 8B |
|---|---|---|---|
| target | 100% | 0.196 / 0.410 / 0.400 (6.4) | 0.502 / 0.664 / 0.586 (2.6) |
| source | – | 0.008 / 0.018 / – | 0.196 / 0.410 / – |
| transfer | 0% | 0.006 / 0.051 / 0.060 (10.0) | 0.166 / 0.368 / 0.302 (8.0) |
| transfer_p16 | 1.2% | 0.014 / 0.064 / 0.066 (9.3) | 0.426 / 0.575 / 0.496 (2.2) |
| transfer_q | 1.8% | 0.042 / 0.126 / 0.110 (9.6) | 0.208 / 0.405 / 0.360 (7.4) |
| **transfer_p16_q** | **3.1%** | 0.086 / 0.138 / 0.124 (5.9) | **0.430 / 0.574 / 0.492 (2.5)** |
| trunc_q (question only) | 1.8% | 0.062 / 0.133 / 0.132 (8.5) | 0.080 / 0.174 / 0.168 (8.0) |
| transfer_p16_f10 | 10% | 0.078 / 0.166 / 0.172 | 0.408 / 0.550 / 0.474 |
| trunc_f10 | 10% | – / 0.143 / 0.144 | – / 0.175 / 0.166 |
| transfer_p16_f25 | 25% | 0.112 / 0.219 / 0.222 | 0.398 / 0.534 / 0.466 |
| trunc_f25 | 25% | – / 0.184 / 0.182 | – / 0.218 / 0.206 |

Paired F1 differences, in points (recomputed from the saved predictions; they match the recorded F1 exactly):

| Comparison | 0.6B → 4B | 4B → 8B |
|---|---|---|
| **p16_q − trunc_q** | +0.5 [−1.4, +2.7] | **+40.0 [+35.7, +44.2]** |
| p16_f10 − trunc_f10 | +2.3 [+0.2, +4.5] | +37.4 [+33.3, +41.5] |
| p16_f25 − trunc_f25 | +3.5 [+1.4, +5.8] | +31.6 [+27.8, +35.3] |
| p16 − transfer (exact sink) | +1.3 [−0.1, +2.7] | **+20.7 [+17.3, +24.2]** |
| p16_q − target | −27.2 [−30.8, −23.5] | −9.0 [−12.0, −6.0] |

Notes:
- The plain "contains gold answer" metric (`acc_norm` in the JSON) rewards rambling: 4B→8B `source` scores 0.536 on contains but EM 0.196. Use F1/EM.
- Source predictions were not saved, so `source` has no length-controlled number and no paired CI.
- The first HotpotQA run (`eval_hotpot.json`) saved only 50 predictions. `eval_hotpot_all.json` is the same evaluation with all 500 saved; use that.

Figures: `figures/fig2_mapped_context_gain.png` plots all the "− trunc" CIs from 4.5–4.7. `figures/fig3_accuracy_by_mode.png` shows source / question-only / hybrid / target per task.

---

## 4.8 Speed: mapping alone vs. big-model prefill (A100)

`runs/q06_4b/bench.json`, `runs/q17_8b/bench.json` (mapping only; exact-token cost not included)

| Context | 4B prefill | map S→L | speed-up | 8B prefill | map S→L | speed-up |
|---|---|---|---|---|---|---|
| 512 | 60 ms | 18 ms | 3.4× | 61 ms | 18 ms | 3.4× |
| 1024 | 59 ms | 17 ms | 3.4× | 94 ms | 18 ms | 5.3× |
| 2048 | 113 ms | 18 ms | 6.4× | 181 ms | 18 ms | 10.1× |
| 4096 | 228 ms | 34 ms | 6.6× | 356 ms | 35 ms | 10.3× |
| 8192 | 489 ms | 62 ms | 7.9× | 743 ms | 62 ms | 11.9× |

Paper: 17× at 8K with a 32B target†.

## 4.9 Speed: hybrid handoff TTFT (`hbench`, L4, bf16, batch 1, median of 5)

`runs/gcp_hyb_q06_4b/hbench.json`, `runs/gcp_hyb_q4_8b/hbench.json`. Each cell: time in ms (speed-up vs. the big model's full prefill).

| Pair | T | small prefill | big prefill | map only | + first 16 | + first 16 + last 64 | p16_f10 | p16_f25 |
|---|---|---|---|---|---|---|---|---|
| 0.6B→4B | 512 | 44 | 98 | 18.5 (5.3×) | 77 (1.3×) | 138 (0.7×) | 138 (0.7×) | 138 (0.7×) |
| 0.6B→4B | 1K | 44 | 213 | 23.6 (9.0×) | 79 (2.7×) | 139 (1.5×) | 140 (1.5×) | 147 (1.4×) |
| 0.6B→4B | 2K | 80 | 389 | 47.6 (8.2×) | 89 (4.4×) | 150 (2.6×) | 167 (2.3×) | 219 (1.8×) |
| 0.6B→4B | 4K | 191 | 891 | 102 (8.7×) | 147 (6.1×) | 227 (3.9×) | 304 (2.9×) | 459 (1.9×) |
| 0.6B→4B | 8K | 498 | 2044 | 241 (8.5×) | 293 (7.0×) | 411 (5.0×) | 657 (3.1×) | 1080 (1.9×) |
| 4B→8B | 512 | 99 | 186 | 21.4 (8.7×) | 94 (2.0×) | 177 (1.1×) | 175 (1.1×) | 182 (1.0×) |
| 4B→8B | 1K | 208 | 320 | 41.0 (7.8×) | 109 (2.9×) | 197 (1.6×) | 202 (1.6×) | 229 (1.4×) |
| 4B→8B | 2K | 391 | 675 | 82.8 (8.1×) | 152 (4.4×) | 250 (2.7×) | 273 (2.5×) | 368 (1.8×) |
| 4B→8B | 4K | 901 | 1439 | 167 (8.6×) | 240 (6.0×) | 356 (4.0×) | 477 (3.0×) | 670 (2.1×) |
| 4B→8B | 8K | 2058 | 3101 | 399 (7.8×) | 481 (6.4×) | 635 (4.9×) | 954 (3.3×) | 1578 (2.0×) |

- **Fixed cost per exact chunk.** Each extra exact chunk costs a fixed ~60–70 ms, which is one more forward pass through the big model in HF eager mode. That's why short prompts gain little. Two cheap fixes, not yet implemented:
  - cache the exact first-16-token KV once, since it's the same for every request;
  - compute the prefix and suffix chunks in one forward pass.
- **"First 16 + last 64"** stands in for the `_q` mode at these lengths: GSM8K questions average ~60 tokens, HotpotQA ~30 (from `exact_frac` of `trunc_q`).
- **TTFT here excludes the small model's own prefill.** In a cascade that prefill has already happened; if not, add the "small prefill" column.
- **Figure:** `figures/fig1_handoff_ttft.png`.

## 4.10 Systems: cascade service (A100, PR #2)

`runs/service_q06_4b/latency.json`, `runs/service_q17_8b/latency.json`. Escalation TTFT = from the decision to escalate to the big model's first token (handoff + one decode step); median of 5. Mapped handoff uses 16 exact first tokens.

| Prompt tokens | 4B re-prefill | 4B mapped | speed-up | 8B re-prefill | 8B mapped | speed-up |
|---|---|---|---|---|---|---|
| 512 | 115 ms | 136 ms | 0.84× | 120 ms | 135 ms | 0.89× |
| 1024 | 128 ms | 135 ms | 0.95× | 161 ms | 133 ms | 1.21× |
| 2048 | 194 ms | 135 ms | 1.44× | 239 ms | 134 ms | 1.78× |
| 4096 | 288 ms | 135 ms | 2.13× | 414 ms | 137 ms | 3.03× |
| 8192 | 558 ms | 159 ms | **3.52×** | 807 ms | 159 ms | **5.08×** |

- Whole-request TTFT, including the small model's prefill: 2.30× (4B) and 2.67× (8B) faster at 8K.
- **The handoff alone:**
  - mapped: 77–103 ms, nearly flat (a fixed per-layer kernel overhead);
  - re-prefill: grows with length, 59 → 503 ms (4B) and 64 → 750 ms (8B).
- Peak GPU memory with both models loaded: 12.7 GB (4B pair), 22.7 GB (8B pair).
- **Caveats:**
  - These measure speed only. Mapped and re-prefill outputs match on only 0–12% of tokens (open issue H; answer quality through the service is not measured).
  - The prompts are README.md + TODO.md repeated, not natural text.

**Load test** (`load_*.json`). One request runs on the GPU at a time, so throughput is flat across 1–8 clients.

| Setup | 4B pair req/s | 8B pair req/s |
|---|---|---|
| cascade, 30% escalated, mapped handoff | 0.64–0.67 | 0.62–0.66 |
| cascade, 30% escalated, re-prefill handoff | 0.63–0.67 | 0.61–0.66 |
| no cascade (all requests to the big model) | 0.52–0.53 | 0.49–0.50 |

The cascade gives ~24–30% more throughput, but that comes from the small model, not the handoff: 32 decoded tokens (~1.4 s) hide a 100–400 ms handoff. The `$ per 1000 requests` fields in these JSONs used different GPU prices per pair ($0.85/h vs $3.67/h), so **don't compare them**.

## 4.11 Systems: speculative decoding (A100, 1024-token context, 128 new tokens, γ=4, P=16, n=40)

`runs/q06_4b/spec_*.json`, `runs/q17_8b/spec_*.json`; fp32 check `runs/gcp_q06_4b/spec_gsm8k_fp32.json`

| Strategy | 4B GSM8K | 4B longdoc | 8B GSM8K | 8B longdoc |
|---|---|---|---|---|
| ar_reprefill: total / TTFT | 6.9 s / 109 ms | 5.7 s / 130 ms | 7.2 s / 114 ms | 5.6 s / 155 ms |
| ar_mapped: TTFT / positional match | 131 ms / 2% | 133 ms / 2% | 134 ms / 3% | 131 ms / 4% |
| sd_reprefill: total / acceptance | 7.8 s / 71% | 9.5 s / 41% | 7.6 s / 77% | 9.3 s / 49% |
| sd_mapped: total / acceptance | 9.9 s / 51% | 13.8 s / 29% | 9.8 s / 56% | 12.3 s / 36% |
| sd_draft_prefill: acceptance | 71% | 41% | 77% | 49% |
| sd_draft_mapped: acceptance | 64% | 30% | 67% | 33% |

- **The L→S mapped draft is lossless as intended.** `sd_draft_mapped` has the same agreement with the reference as `sd_draft_prefill` on all four sets, and only acceptance drops, by 7–17 pts.
- **Speculative decoding is not faster than plain decoding yet** (60 vs 54–56 ms/token). Per-step overhead dominates in HF eager mode (open issue D).
- **The bf16 mismatch is rounding, not a bug.** `sd_reprefill` matches greedy on only 45–57% of prompts in bf16, but on 5/5 prompts in fp32 (investigation A).
- **`ar_mapped` diverges from re-prefill at the first token** (2–4% positional match) even though top-1 agreement on WikiText is 83–87% (open issue B). The hybrid study shows answer *accuracy* is the better measure: GSM8K 4B→8B fully mapped is still 0.768.
