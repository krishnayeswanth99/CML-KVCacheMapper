# kvx: run status, results, and TODO

Last updated: 2026-12-10, after the GCP L4 runs (investigations A, E, G; the paper's MMLU / GSM8K / WinoGrande) and merging PR #2 (FastAPI cascade service + service benchmarks). PR #1 had the GPU results for both proposal pairs.
Owners: **Krishna**, laptop (8 GB M2); **Sameera**, GPU (A100 40 GB, college HPC) and cloud deployment.

---

## 1. Left to do

### Sameera (GPU / cloud)
- [ ] **Investigations B, D, F, H, I below** (A, C, E, G are answered). They come first: each decides how a result should be reported.
- [x] ~~Build and deploy the FastAPI cascade service~~: done in PR #2 (`service/app.py`, `scripts/service_eval.sh`).
- [x] ~~End-to-end latency on the deployed service~~: done in PR #2 (section 4.7).
- [ ] **Answer quality in the service** (H): the service measures speed only, and mapped answers match re-prefill answers on just 0–12% of tokens.
- [ ] **Cut the fixed ~80 ms mapping cost** (I): it makes mapped slower than re-prefill below ~1K tokens.
- [ ] **Service benchmark clean-ups:** use one `PRICE_PER_HOUR` for both pairs (4B used $0.85/h, 8B $3.67/h, so the $/1000-request numbers can't be compared); use real prompts (FineWeb / longdoc) instead of README.md + TODO.md repeated; for the load test, use more new tokens or report the handoff share, since 32-token decoding hides the handoff.
- [x] ~~Paper benchmark gaps~~: MMLU 5-shot, GSM8K 8-shot CoT and WinoGrande done for 0.6B→4B on the GCP L4 (section 4.3). Not yet run for 1.7B→8B.
- [ ] **Attention-output cosine diagnostic** (section 7): the paper finds it predicts retention far better than R².

### Krishna (laptop)
- [ ] **Change the default `--lam` in `kvx/cli.py` from 0.01 to 1000.** Safe: at 115K tokens every λ from 1 to 3000 scores the same, and at 8K tokens 1000 clearly beats 0.01. Do it after investigation E if you want the 0.01 point at 115K first.
- [ ] Re-run `mini/step5_transfer.py` once. The `map_cache` → `mini/kvmap.py` refactor has only been syntax-checked.
- [ ] Decide what to do with `mini/step6_specdec.py` (killed: both models in memory swaps the 8 GB laptop). Options: rewrite one-model-at-a-time like `kvx/specsim.py`, shrink it, or have Sameera run it on GPU.

### Not built yet (unassigned)
- [ ] MLP mapper variant (see investigation F: the linear mapper hasn't hit its ceiling yet, so it isn't urgent)
- [ ] Nsight profiling (would help answer investigation D)

### Dropped / superseded
- ~~λ sweep on the 0.6B→1.7B laptop calibration~~: answered by the GPU sweeps (λ hardly matters at 115K tokens).
- ~~`kvx.cli specsim` on the laptop~~: `spec` now runs for real on GPU.
- ~~Larger eval for 0.6B→1.7B~~: the proposal pairs at n=1000 replace the n=100 smoke test.

---

## 2. Needs further investigation

Ordered by how much each one changes the conclusions.

### A. Speculative decoding with the big model's own prefill doesn't match plain greedy output ✅ answered (GCP L4, 0.6B→4B)
- **Answer: bf16 rounding, not a bug.** In fp32, `sd_reprefill` and `sd_draft_prefill` reproduce `ar_reprefill` exactly on 5/5 GSM8K prompts (`exact_match_frac` 1.0, acceptance 67%). `runs/gcp_q06_4b/spec_gsm8k_fp32.json`. Only n=5.
- **Also:** `ar_mapped` still diverges at the first token in fp32 (positional match 2.3%), so B is not a precision problem.
- **Evidence:** greedy speculative decoding is supposed to reproduce greedy output *exactly*. But `sd_reprefill` matches `ar_reprefill` on only **57% / 45%** of GSM8K prompts (4B / 8B), diverging after about 90 tokens on average. `sd_draft_prefill` and `sd_reprefill` agree with each other.
- **Likely cause:** bf16 rounding. Verifying 5 tokens in one forward pass gives slightly different logits than decoding them one at a time, which flips near-tie tokens. It could also be a bug in `kvx/specdec.py`.
- **Test:** `spec --dtype fp32 --n 5` on GSM8K. If `exact_match_frac` = 1.0, it's numerics: note it as a caveat and keep bf16. Otherwise debug `spec_generate`.
- **Matters because:** until this is settled, every `positional_match` / `exact_match_frac` number in the spec results is ambiguous.

### B. The mapped cache diverges at the very first generated token (Sameera)
- **Evidence:** `ar_mapped` matches `ar_reprefill` on only 2–4% of positions, with `first_divergence` ≈ 0–2 on every pair and prompt set. Yet on WikiText the mapped cache agrees with the big model's top token **83–87%** of the time.
- **New (PR #2):** the service benchmark sends prompts **without** the chat template, and mapped still matches re-prefill on only **0–12%** of tokens. So the chat template is at most part of the story. Caveat: those prompts are README.md + TODO.md repeated, which is unusual text; re-test on FineWeb.
- **Hypothesis:** all spec prompts use Qwen's chat template, so they end in `<|im_start|>assistant\n<think>\n\n</think>\n\n`. Calibration was plain FineWeb text, so those special tokens are out of distribution, and they're exactly the tokens that decide the first output token.
- **Tests:**
  1. Run the same prompts **without** the chat template (`fmt` in `kvx/cli.py:_prompts`). If first-token agreement jumps, the hypothesis holds.
  2. **"Exact suffix":** map only up to the end of the user text, then let the big model process the template tail itself on top of the mapped prefix (a few tokens, cheap). Needs a small code change.
  3. Add chat-formatted text to the calibration data.
- **Better metric:** GSM8K **answer accuracy** (target vs. mapped), not token-by-token match. A different first token can still lead to a correct answer.

### C. Where does the handoff actually pay off? ✅ answered by PR #2
- **Answer:** the mapped handoff beats re-prefill from about **2K tokens (4B) / 1K tokens (8B)**, reaching 3.5× (4B) and 5.1× (8B) faster escalation TTFT at 8K (section 4.7). Below that it is slower, because mapping has a fixed ~80 ms cost (I). The remaining `spec --ctx-len 4096/8192` re-run and the `bench` exact-prefix change are no longer needed for this question.
- **Original evidence:** at a 1024-token context, big-model prefill on an A100 is only 59–94 ms, so time to first token (TTFT) barely changes: `ar_mapped` 131 ms vs `ar_reprefill` 109 ms (4B); 134 vs 114 ms (8B GSM8K); 131 vs 155 ms (8B longdoc). The benchmark shows mapping is 8–12× faster than prefill only at 4K–8K tokens.
- **Tests:**
  - Re-run `spec --prompts longdoc` at `--ctx-len 4096` and `8192`.
  - Add the exact-prefix prefill cost to `bench` (it currently times the mapping alone, which overstates the speed-up).
- **Output:** a TTFT vs. context-length plot, showing where mapped beats re-prefill.

### D. Speculative decoding is slower than plain decoding (Sameera)
- **Evidence:** even with **71–77% acceptance and 3.8–4.0 tokens per step** (GSM8K, own prefill), `sd_reprefill` takes 60 ms/token vs. 54–56 ms/token for plain greedy. Plain greedy at about 55 ms/token for a 4B model on an A100 suggests per-step overhead (Python, HF eager mode, `DynamicCache`) dominates, so a 0.6B draft step costs nearly as much as a 4B target step.
- **Tests:**
  - Time one draft forward vs. one target forward at batch 1.
  - Try γ=2.
  - Try static cache + `torch.compile` / CUDA graphs, or Nsight to see where the time goes.
- **Matters because:** without this fixed, no spec-decoding variant (mapped or not) can show a speed-up.

### E. Close the λ question ✅ answered (GCP L4, 0.6B→4B)
- **Answer:** λ=0.01 at 115K tokens gives held-out R² K 0.702 / V 0.531, vs. 0.704 / 0.551 at λ=1000. Small loss on V; λ=1000 stays. Safe to change the CLI default.
- The GPU sweeps started at λ=1, so the old default **0.01 was never tested at 115K tokens**. Add `--lam 0.01` for one pair and compare its held-out R² with λ=1000.

### F. Quality ceiling of the linear mapper (Sameera, later)
- More source layers and more data both still help, so the linear mapper isn't saturated:
  - **k:** R² V goes 0.48 → 0.53 → 0.56 → 0.58 for k = 1 → 2 → 4 → 8.
  - **Fit tokens:** 0.42 → 0.52 → 0.56 for 8K → 32K → 115K.
- **Test:** k=8 with about 2× calibration data. Only move to the MLP mapper if that plateaus.

### G. Multiple-choice evals need a valid exact-prefix setting ✅ answered (GCP L4, 0.6B→4B, results in 4.3)
- **Answer:** 16 exact tokens lift both tasks clearly above the small model: HellaSwag 0.508 → 0.558 (retention 86% → 94%), ARC-C 0.335 → 0.424 (62% → 78%; source 0.338). 4 tokens help HellaSwag only. Caveat: MC prompts are short, so 16 tokens can be a large share of the prompt.
- `transfer_p64` on HellaSwag/ARC-C equals `target` exactly (prompts are shorter than 64 tokens, so the big model read them in full). That number is meaningless.
- The plain `transfer` scores ≈ `source` (ARC-C: 0.33 vs 0.33 for 4B, 0.43 vs 0.43 for 8B).
- **Test:** re-run MC evals with `--modes target transfer transfer_p4 transfer_p16 source` to see whether a few exact tokens lift them above the small model.

### H. Answer quality through the service (Sameera)
- **Evidence:** in `runs/service_*/latency.json`, `mapped_vs_reprefill_token_match` is 0.00–0.12 at every length, for both pairs.
- **Test:** send GSM8K questions (completion mode, 8-shot) through `/generate` with `handoff=mapped` and `reprefill`, compare answer accuracy. Also try `EXACT_PREFIX=64`.
- **Matters because:** a faster handoff that changes the answer isn't a usable cascade. This and B are the same problem seen from two sides.

### I. Fixed cost of the mapped handoff (Sameera or Krishna)
- **Evidence:** `mapped_handoff_ms` is ~80 ms from 512 to 4096 tokens and 103 ms at 8K: almost flat, so it is per-layer overhead (many small kernels: strip RoPE, concat, matmul, re-apply RoPE, per layer and K/V) plus the 16-token exact prefix, not compute. `bench` measured the mapping alone at 17–18 ms, so most of the 80 ms is outside the matmul.
- **Tests:** time the pieces separately (mapping vs. exact prefix vs. `make_cache`); batch all layers into one matmul; `torch.compile` / CUDA graphs.
- **Payoff:** at ~20 ms the mapped handoff would win from 512 tokens up.

---

## 3. What we ran

| Run | Where | Settings | Output |
|---|---|---|---|
| **0.6B → 4B, full pipeline** | A100 (PR #1) | 128K calib tokens (115,200 fit), k=4, λ=1000, P=16; λ sweep 1–3000 | `runs/q06_4b/` |
| **1.7B → 8B, full pipeline + ablations** | A100 (PR #1) | same; ablations k ∈ {1,2,8}, 8K/32K fit tokens, no RoPE stripping | `runs/q17_8b/` |
| **Cascade service, both pairs** | A100 (PR #2) | FastAPI, P=16, 32 new tokens; latency at 512–8192 tokens (5 reps); load test 1–8 clients, 30% escalated, 60 requests per level | `runs/service_q06_4b/`, `runs/service_q17_8b/` |
| 0.6B → 1.7B smoke test | laptop | 32K calib tokens, k=2, λ=0.01; MC n=100, WikiText | `runs/q06_17b/` |
| **4B → 8B, k=8, MMLU + GSM8K** | GCP L4, `--low-mem` | 128K calib tokens, λ=1000; MMLU n=200, GSM8K n=30 | `runs/gcp_q4_8b/` |
| **0.6B → 4B checks A, E, G** | GCP L4 (us-central1-a, `infra/gcp` + `scripts/gcp_l4.sh`) | rebuilt calib + mapper (same settings); MC with p4/p16; spec fp32 n=5; fit λ=0.01 | `runs/gcp_q06_4b/` |
| mini steps 1–5 | laptop | 8K calib tokens, k=2, λ=1000 | `mini/data/` |

Job script for the HPC runs: `scripts/kvx_job_slurm.sh`. Calibration dumps, `kvstash/` and the GPU mapper `.pt` files are not in the repo (too large).

---

## 4. Results

"Gap recovered" = (no-context − x) / (no-context − target) in perplexity: how much of the benefit of the big model's own prefill the mapped cache recovers. For the GPU pairs the small model alone is *worse* than the big model with no context (e.g. 20.5 vs 18.1), so no-context is the stricter baseline.

### 4.1 Mapper fit (held-out R², k=4, λ=1000)
| Pair | S→L K | S→L V | L→S K | L→S V | Params |
|---|---|---|---|---|---|
| 0.6B → 4B | 0.704 | 0.551 | 0.749 | 0.635 | 302M |
| 1.7B → 8B | 0.722 | 0.563 | 0.744 | 0.601 | 302M |

λ sweep (1, 10, 100, 1000, 3000): all within ~0.003 R² on both pairs. λ=1000 was picked.

### 4.2 WikiText-2 perplexity (51K tokens, lower is better)
| Condition | 0.6B → 4B | 1.7B → 8B |
|---|---|---|
| target (big model, own prefill) | 13.12 | 9.33 |
| transfer_p64 (+64 exact tokens) | 15.17 (59%) | 10.82 (57%) |
| transfer (mapped only) | 16.82 (26%) | 11.82 (28%) |
| no context (big model) | 18.15 | 12.80 |
| source (small model alone) | 20.47 | 16.25 |
| KL / top-1 agree, transfer | 0.327 / 82.6% | 0.262 / 84.5% |
| KL / top-1 agree, transfer_p64 | 0.237 / 85.4% | 0.189 / 87.0% |

### 4.3 Multiple choice (acc_norm, n=1000, ±~3 pts)
| Condition | HS 4B | ARC 4B | HS 8B | ARC 8B |
|---|---|---|---|---|
| target | 0.587 | 0.540 | 0.639 | 0.569 |
| transfer | 0.504 | 0.329 | 0.551 | 0.432 |
| source | 0.477 | 0.333 | 0.540 | 0.428 |
| ~~transfer_p64~~ | ~~0.587~~ | ~~0.533~~ | ~~0.639~~ | ~~0.563~~ |

transfer_p64 is struck out because it's invalid: the prompts are shorter than 64 tokens (investigation G).

**Exact-prefix re-run, 0.6B→4B** (GCP L4, rebuilt mapper: R² 0.7039 / 0.5506, identical to the A100 one), `runs/gcp_q06_4b/eval_mc_p4p16.json`:
| Condition | HS 4B | ARC 4B |
|---|---|---|
| target | 0.591 | 0.541 |
| transfer | 0.508 | 0.335 |
| transfer_p4 | 0.539 | 0.344 |
| **transfer_p16** | **0.558** | **0.424** |
| source | 0.479 | 0.338 |

**The paper's other benchmarks, 0.6B→4B** (GCP L4, completion mode, no chat template; `runs/gcp_q06_4b/eval_{mmlu,gsm8k,wino}.json`). Retention = x / target. "shared" = the few-shot examples are exact (computed once by the big model, as a deployment would cache a system prompt) and only the question is mapped.
| Condition | MMLU 5-shot (n=1000) | GSM8K 8-shot CoT (n=100) | WinoGrande (n=1267) |
|---|---|---|---|
| target | 0.692 | 0.88 | 0.657 |
| transfer | 0.415 (60%) | 0.01 (1%) | 0.553 (84%) |
| transfer_p4 | 0.409 (59%) | – | 0.560 (85%) |
| transfer_p16 | 0.420 (61%) | 0.00 (0%) | 0.640 (97%)* |
| transfer_shared | 0.381 (55%) | 0.03 (3%) | – |
| source | 0.468 (68%) | 0.45 (51%) | 0.566 (86%) |

\* WinoGrande prompts are only ~15–25 tokens, so with 16 exact tokens the big model reads most of the prompt itself.

- **MMLU:** the mapped cache is *below* the small model (0.415 vs 0.468); exact first tokens don't help. Shared few-shot exact doesn't help either (−3.4 pts, about the noise level): the question tokens, which decide the answer, are still mapped.
- **GSM8K:** generating from the mapped cache fails completely (0–3%). With exact shared examples it writes "The answer is N." right away (~7 tokens, no working): the format survives, the question doesn't.
- **WinoGrande:** transfer ≈ source (0.553 vs 0.566).

**Bigger source: Qwen3-4B → 8B, k=8** (GCP L4, `--low-mem`, closest to the paper's 3B→8B good pair; `runs/gcp_q4_8b/`). Mapper held-out R² **K 0.803 / V 0.674** (vs 0.704 / 0.551 for 0.6B→4B; paper 14B→32B 0.75 / 0.56). Reduced sizes for time.
| Condition | MMLU 5-shot (n=200, ±3.3) | GSM8K 8-shot CoT (n=30, ±7) |
|---|---|---|
| target (8B) | 0.77 | 0.90 |
| transfer | 0.69 (90%) | **0.83 (93%)** |
| transfer_p16 | 0.69 (90%) | – |
| transfer_shared | 0.70 (91%) | 0.70 (78%) |
| source (4B alone) | 0.70 | 0.73 |

- **Source size was the main problem.** Retention jumps MMLU 60% → 90% and GSM8K 1% → 93%, into the paper's good-pair range. On GSM8K the mapped cache beats the 4B model alone (0.83 vs 0.73), so the 8B model really uses the mapped context. Small n: confirm with n=1319.
- On MMLU transfer ≈ source (0.69 vs 0.70): the 4B model is already close to the 8B one, so there is little gap to close.
- Exact shared few-shot block does not help (GSM8K 0.70 vs 0.83, within noise at n=30, but no gain).

### 4.4 Ablations, 1.7B → 8B
| Variant | R² K | R² V | HellaSwag transfer | WikiText transfer | WikiText p64 |
|---|---|---|---|---|---|
| k=1 | 0.665 | 0.478 | 0.501 | 14.42 (worse than no context) | 11.19 |
| k=2 | 0.698 | 0.530 | 0.540 | 12.71 | 11.00 |
| **k=4 (default)** | 0.722 | 0.563 | 0.551 | 11.82 | 10.82 |
| **k=8** | **0.736** | **0.584** | **0.569** | **11.37** | **10.63** |
| k=4, 8K fit tokens | 0.649 | 0.424 | 0.523 | 12.83 | 11.14 |
| k=4, 32K fit tokens | 0.697 | 0.515 | 0.542 | 12.06 | 10.92 |
| k=4, no RoPE stripping | 0.732 | 0.563 | 0.542 | 11.96 | 10.90 |

(no-context WikiText = 12.80, target = 9.33)

### 4.5 Latency: mapping vs. big-model prefill (A100, mapping only, exact-prefix cost not included)
| Context | 4B prefill | map S→L | speed-up | 8B prefill | map S→L | speed-up |
|---|---|---|---|---|---|---|
| 512 | 60 ms | 18 ms | 3.4× | 61 ms | 18 ms | 3.4× |
| 1024 | 59 ms | 17 ms | 3.4× | 94 ms | 18 ms | 5.3× |
| 2048 | 113 ms | 18 ms | 6.4× | 181 ms | 18 ms | 10.1× |
| 4096 | 228 ms | 34 ms | 6.6× | 356 ms | 35 ms | 10.3× |
| 8192 | 489 ms | 62 ms | 7.9× | 743 ms | 62 ms | 11.9× |

### 4.6 Speculative decoding (1024-token context, 128 new tokens, γ=4, P=16, n=40)
| Strategy | 4B GSM8K | 4B longdoc | 8B GSM8K | 8B longdoc |
|---|---|---|---|---|
| ar_reprefill: total / TTFT | 6.9 s / 109 ms | 5.7 s / 130 ms | 7.2 s / 114 ms | 5.6 s / 155 ms |
| ar_mapped: TTFT / pos. match | 131 ms / 2% | 133 ms / 2% | 134 ms / 3% | 131 ms / 4% |
| sd_reprefill: total / accept | 7.8 s / 71% | 9.5 s / 41% | 7.6 s / 77% | 9.3 s / 49% |
| sd_mapped: total / accept | 9.9 s / 51% | 13.8 s / 29% | 9.8 s / 56% | 12.3 s / 36% |
| sd_draft_prefill: accept | 71% | 41% | 77% | 49% |
| sd_draft_mapped: accept | 64% | 30% | 67% | 33% |

`sd_draft_mapped` has exactly the same agreement with the reference as `sd_draft_prefill` (identical positional match and first-divergence on all four sets), which is what a lossless L→S mapped draft should give. It only lowers acceptance. (The JSON files don't store generated tokens, so this is checked through the summary statistics, not token by token.)

### 4.7 Cascade service: escalation latency (A100, PR #2)
Escalation TTFT = from the decision to escalate to the big model's first token (handoff + one decode step). Median of 5.
| Prompt tokens | 4B re-prefill | 4B mapped | speed-up | 8B re-prefill | 8B mapped | speed-up | token match (4B / 8B) |
|---|---|---|---|---|---|---|---|
| 512 | 115 ms | 136 ms | 0.84× | 120 ms | 135 ms | 0.89× | 0.00 / 0.00 |
| 1024 | 128 ms | 135 ms | 0.95× | 161 ms | 133 ms | 1.21× | 0.03 / 0.00 |
| 2048 | 194 ms | 135 ms | 1.44× | 239 ms | 134 ms | 1.78× | 0.00 / 0.03 |
| 4096 | 288 ms | 135 ms | 2.13× | 414 ms | 137 ms | 3.03× | 0.03 / 0.06 |
| 8192 | 558 ms | 159 ms | 3.52× | 807 ms | 159 ms | 5.08× | 0.12 / 0.12 |

- Whole-request TTFT (including the small model's prefill): 2.30× (4B) and 2.67× (8B) at 8K.
- Handoff alone: mapped 77–103 ms (flat); re-prefill 59 → 503 ms (4B), 64 → 750 ms (8B).
- Peak GPU memory with both models loaded: 12.7 GB (4B pair), 22.7 GB (8B pair).

### 4.8 Cascade service: load test (A100, PR #2)
One request on the GPU at a time (a lock), so throughput is flat across 1–8 clients and latency is mostly queueing.
| Setup | 4B pair req/s | 8B pair req/s |
|---|---|---|
| cascade, 30% escalated, mapped handoff | 0.64–0.67 | 0.62–0.66 |
| cascade, 30% escalated, re-prefill handoff | 0.63–0.67 | 0.61–0.66 |
| no cascade (every request to the big model) | 0.52–0.53 | 0.49–0.50 |

- The cascade itself gives ~24–30% more throughput. Mapped vs. re-prefill makes almost no difference here: 32 decoded tokens take ~1.4 s (~45 ms/token, see D), which hides a 100–400 ms handoff at 1–4K-token prompts.
- Cost per 1,000 requests is in the JSON files but used different GPU prices per pair (clean-up task in section 1).

### 4.9 Earlier laptop runs (0.6B → 1.7B), kept for reference
- **kvx smoke test** (k=2, λ=0.01, 29K fit tokens): R² S→L K 0.709 / V 0.284; WikiText target 16.92, p64 18.81, transfer 19.89, no context 22.92. MC at n=100 is too noisy to use.
- **mini** (k=2, 8K fit tokens): λ=0.01 → R² K 0.589 / V 0.353; λ=1000 → K 0.679 / V 0.500. FineWeb continuation: target 15.08, transfer_p16 17.11, transfer 19.36, no context 20.04.

### 4.10 Hybrid exact/mapped tokens (GCP L4, low-mem, Dec 14–15)
Which tokens must the big model compute itself? Mode names: `p16` = first 16 tokens exact, `q` = the question (everything after the last few-shot block / passages) exact, `f10`/`f25` = first 16 + last 10% / 25% of the prompt exact. `trunc_*` gives the big model **only** those exact tokens, with no mapped context before them (the control). Pairs: 0.6B→4B (k=4) and 4B→8B (k=8). Results in `runs/gcp_hyb_q06_4b/` and `runs/gcp_hyb_q4_8b/`.

**MMLU 5-shot (acc_norm, n=500, ±~4 pts)**

| Mode | 0.6B→4B | 4B→8B |
|---|---|---|
| target | 0.724 | 0.784 |
| source (small model alone) | 0.514 | 0.724 |
| transfer | 0.450 | 0.704 |
| transfer_p16 | 0.442 | 0.706 |
| transfer_q | 0.716 | 0.754 |
| transfer_p16_q | 0.718 | 0.754 |
| trunc_q (question only) | 0.686 | 0.732 |
| transfer_p16_f10 / trunc_f10 | 0.562 / 0.550 | **0.712 / 0.566** |
| transfer_p16_f25 / trunc_f25 | 0.730 / 0.700 | 0.768 / 0.740 |

**GSM8K 8-shot CoT (n=100, ±~5 pts)**

| Mode | 0.6B→4B | 4B→8B |
|---|---|---|
| target | 0.88 | 0.90 |
| source | 0.45 | 0.88 |
| transfer | 0.03 | 0.77 |
| transfer_p16_q (~7% exact) | **0.81** | 0.70 |
| trunc_q | 0.55 | 0.53 |

**HotpotQA distractor (n=500, ~1.5K-token contexts).** EM / F1 / contains-gold within the first len(gold)+3 words (length-controlled; plain "contains" rewards long answers). Mean answer length in words in brackets.

| Mode | 0.6B→4B | 4B→8B |
|---|---|---|
| target | 0.196 / 0.410 / 0.400 (6.4) | 0.502 / 0.664 / 0.586 (2.6) |
| source | 0.008 / 0.018 / – | 0.196 / 0.410 / – |
| transfer | 0.006 / 0.051 / 0.060 (10.0) | 0.166 / 0.368 / 0.302 (8.0) |
| transfer_p16 | 0.014 / 0.064 / 0.066 (9.3) | 0.426 / 0.575 / 0.496 (2.2) |
| transfer_p16_q | 0.086 / 0.138 / 0.124 (5.9) | **0.430 / 0.574 / 0.492 (2.5)** |
| trunc_q (question only) | 0.062 / 0.133 / 0.132 (8.5) | 0.080 / 0.174 / 0.168 (8.0) |
| transfer_p16_f10 / trunc_f10 | 0.078 / 0.166 / 0.172 vs – / 0.143 / 0.144 | 0.408 / 0.550 / 0.474 vs – / 0.175 / 0.166 |
| transfer_p16_f25 / trunc_f25 | 0.112 / 0.219 / 0.222 vs – / 0.184 / 0.182 | 0.398 / 0.534 / 0.466 vs – / 0.218 / 0.206 |

Sanity check: `transfer_p16_s99999` (every token exact) equals target exactly on MMLU and GSM8K.

### 4.11 Larger-n reruns with paired 95% CIs + handoff timing (GCP L4, Dec 15–16)
Per-question results are saved, so differences are **paired bootstrap 95% CIs** (same questions, both modes). Exact-token share of the prompt (from `exact_frac`): p16_q = 18.3% on MMLU, 7.1% on GSM8K, 3.1% on HotpotQA; trunc_q = 15.0% / 5.7% / 1.8%. Files: `eval_mmlu_n1500.json`, `eval_gsm8k_n500.json`, `hbench.json` in both `runs/gcp_hyb_*` folders. Note: the n=500 MMLU subset in 4.10 overlaps these questions; these supersede it.

**MMLU 5-shot, n=1500 (acc_norm)**

| Mode | 0.6B→4B | 4B→8B |
|---|---|---|
| target | 0.689 | 0.745 |
| source | 0.470 | 0.689 |
| transfer_p16 | 0.413 | 0.672 |
| **transfer_p16_q** (18% exact) | **0.687** | **0.740** |
| trunc_q | 0.655 | 0.718 |
| transfer_p16_f10 / trunc_f10 | 0.512 / 0.519 | 0.685 / 0.570 |
| transfer_p16_f25 / trunc_f25 | 0.685 / 0.671 | 0.741 / 0.719 |

| Paired difference | 0.6B→4B | 4B→8B |
|---|---|---|
| p16_q − trunc_q (does the mapped 5-shot block add information?) | **+3.2 [+1.5, +5.0]** | **+2.2 [+0.5, +3.9]** |
| p16_q − source | +21.7 [+18.7, +24.5] | **+5.1 [+3.0, +7.2]** |
| p16_f10 − trunc_f10 | −0.7 [−3.3, +1.8] | **+11.5 [+8.9, +14.3]** |
| p16_f25 − trunc_f25 | +1.3 [−0.3, +3.0] | +2.3 [+0.7, +3.9] |
| p16_f25 − target | −0.5 [−1.9, +1.0] | −0.4 [−1.7, +0.9] |
| p16_q − p16 | +27.4 [+24.3, +30.5] | +6.8 [+4.7, +9.0] |

**GSM8K 8-shot CoT, n=500**

| Mode | 0.6B→4B | 4B→8B |
|---|---|---|
| target | 0.846 | 0.888 |
| source | 0.484 | 0.846 |
| transfer | – (0.03 at n=100) | **0.768** |
| transfer_p16 | 0.012 | 0.714 |
| transfer_p16_q | **0.792** | 0.712 |
| trunc_q | 0.560 | 0.498 |

| Paired difference | 0.6B→4B | 4B→8B |
|---|---|---|
| p16_q − trunc_q | **+23.2 [+18.8, +27.8]** | +21.4 [+16.6, +26.0] |
| p16_q − source | **+30.8 [+25.8, +35.8]** | (source per-question rows lost, fixed after this run) |
| p16_q − target | −5.4 [−9.4, −1.6] | – |
| transfer − trunc_q | – | +27.0 [+22.2, +31.6] |
| p16 − transfer (exact sink) | – | **−5.4 [−8.6, −2.4]** |
| p16_q − transfer | – | −5.6 [−10.2, −1.0] |

**Handoff time-to-first-token (`kvx.cli hbench`, L4, bf16, batch 1, median of 5).** Handoff = map the small model's cache + prefill the exact tokens on top. The small model's own prefill is excluded (in a cascade it has already run). Speed-up vs. the big model's full prefill in brackets.

| Pair, T | big prefill | map only | p16 | p16 + last 64 | p16_f10 | p16_f25 |
|---|---|---|---|---|---|---|
| 4B→8B, 512 | 186 ms | 21 (8.7×) | 94 (2.0×) | 177 (1.1×) | 175 (1.1×) | 182 (1.0×) |
| 4B→8B, 2K | 675 ms | 83 (8.1×) | 152 (4.4×) | 250 (2.7×) | 273 (2.5×) | 368 (1.8×) |
| 4B→8B, 8K | 3101 ms | 399 (7.8×) | 481 (6.4×) | 635 (4.9×) | 954 (3.3×) | 1578 (2.0×) |
| 0.6B→4B, 2K | 389 ms | 48 (8.2×) | 89 (4.4×) | 150 (2.6×) | 167 (2.3×) | 219 (1.8×) |
| 0.6B→4B, 8K | 2044 ms | 241 (8.5×) | 293 (7.0×) | 411 (5.0×) | 657 (3.1×) | 1080 (1.9×) |

Each exact chunk costs a fixed ~60–70 ms (one extra forward pass through the big model), so short prompts gain nothing. Cheap fixes: cache the exact first tokens once (they are the same for every request), and run both exact chunks in one forward pass.

---

## 5. Findings so far
1. **Mapping is fast, and the speed-up grows with context:** 3.4× at 512 tokens to 8–12× at 8K (mapping alone). In the deployed service, the mapped handoff wins from ~1–2K tokens and gives 3.5× (4B) / 5.1× (8B) faster escalation TTFT at 8K; below 1K it is slower because of a fixed ~80 ms cost (I).
2. **The mapped cache carries real context, and a few exact tokens matter a lot.** The mapped cache alone recovers 26–28% of the perplexity gap; with the first 64 tokens computed exactly, 57–59%.
3. **On short multiple-choice prompts the mapped cache alone is no better than the small model** (ARC-C transfer ≈ source), **but 16 exact tokens fix that**: ARC-C 0.424 vs. 0.338 for the small model, HellaSwag retention 94% (G).
4. **λ only matters with little data.** At 8K tokens λ=0.01 overfits badly (mini). At 115K tokens anything from 1 to 3000 is equivalent.
5. **More source layers and more data still help** (k=8 best; 8K → 115K tokens raises R² V from 0.42 to 0.56). The linear mapper isn't saturated (F).
6. **RoPE stripping barely matters** for these same-family pairs (no-strip: R² K 0.732 vs 0.722, WikiText 11.96 vs 11.82).
7. **The L→S mapped draft behaves as intended:** output agreement is unchanged (lossless), and acceptance drops by 7–17 points.
8. **Source model size is the deciding factor.** 4B→8B (k=8) reaches MMLU 90% and GSM8K 93% retention (GSM8K above the 4B model alone), in the paper's good-pair range. **On the paper's harder benchmarks the 0.6B→4B mapped cache is no better than the small model:** MMLU 60% retention (small model alone 68%), WinoGrande 84% (86%), GSM8K CoT 1% (51%). Exact first tokens and an exact shared few-shot block don't fix it: the error is in the mapped tokens of the question itself.
9. **Open problems:** generation from the mapped cache diverges immediately, with or without the chat template (B, H), and spec decoding isn't faster than plain decoding yet (D).
10. **The cascade pays off at the system level** (~24–30% more throughput than sending everything to the big model with 30% escalation), but in this load test that comes from the small model, not from the mapped handoff.
11. **Hybrid exact/mapped (4.10): with a good source, a few exact tokens turn the mapped cache into a useful prefill.** 4B→8B HotpotQA: 16 exact first tokens + mapped passages give EM 0.43 / F1 0.575, vs. 0.08 / 0.17 for the 8B model without the passages and 0.20 / 0.41 for the 4B model alone (target 0.50 / 0.66), i.e. ~80% of the context's value at 1.2% exact tokens (p16) / 3.1% (p16_q). The exact prefix also fixes the verbosity of the fully mapped cache (8.0 → 2.2 words). MMLU f10: mapped context adds +15 pts over the same exact tokens alone.
12. **With a weak source (0.6B), the mapped context carries format but not facts.** GSM8K: mapped 8-shot block + exact question = 0.81 (92% retention) vs. 0.55 question-only and 0.45 for the 0.6B model, so the demonstrations transfer. HotpotQA: mapped passages add only 2–7 pts over the same exact tokens alone, and stay far below target (0.12–0.22 vs. 0.40).
13. **Larger-n reruns (4.11) confirm the main claim with paired CIs: an exact question on top of a mapped few-shot block reaches target on MMLU for both pairs** (0.687 vs 0.689; 0.740 vs 0.745) at 18% exact tokens (MMLU questions + options are long; GSM8K is 7%, HotpotQA 3%), and the mapped block adds information beyond the question alone (+3.2 and +2.2 pts, CIs exclude 0). GSM8K 0.6B→4B: 0.792 vs 0.560 question-only and 0.484 for the 0.6B model alone. 4B→8B MMLU: the hybrid beats the 4B model alone by +5.1 pts at ~4× faster TTFT (2K tokens) than the 8B model's own prefill.
14. **The exact first-16-token prefix is task-dependent, not a general fix.** It helps on HotpotQA 4B→8B (mostly by fixing verbosity), is neutral on MMLU, and hurts on GSM8K 4B→8B (−5.4 [−8.6, −2.4] vs. fully mapped). Possible cause (untested): a mismatch between the 8B's own sink KV and the mapped KV after it, which matters for long chain-of-thought. Default recommendation: make the question exact, not the prefix.

## 6. Caveats
- One A100, one run per setting: timings have no error bars.
- MC scores at n=1000 carry about ±3 points of noise.
- `bench` speed-ups exclude the exact-prefix prefill, so real handoff speed-ups are lower.
- `sd_reprefill` not matching greedy in bf16 is rounding (A, fp32 check at n=5); treat bf16 `exact_match` as approximate.
- The service benchmarks only measure speed, not answer quality (H), and their prompts are README.md + TODO.md repeated.
- Results from the laptop smoke test, mini and GPU differ in data size, test text and held-out split. Compare within a section, not across.

---

## 7. Comparison with the paper (Heo et al., arXiv 2608.03893)

Numbers marked † came from a summary of the paper's appendix: check them against the PDF before quoting.

**Matches:**
| | Paper | Ours |
|---|---|---|
| R² K / V | 14B→32B: 0.75 / 0.56 | 0.70–0.72 / 0.55–0.56 (k=4, held-out) |
| K easier than V | ~0.2 gap | 0.15–0.16 gap |
| More source layers help | plateau at k=8 (Qwen 14B→32B) | still improving at k=8 |
| RoPE stripping barely matters | WikiText 7.35 vs 7.33 | 11.96 vs 11.82 |
| Speed-up grows with context and target size | 17× at 8K (32B target) | 7.9× (4B), 11.9× (8B) at 8K |

**Weaker:** paper "retention" = transfer acc / target acc. Our MMLU / GSM8K / WinoGrande retention for 0.6B→4B is 60% / 1% / 84% (section 4.3), at the level of the paper's failed pairs (GSM8K 2–3%); the paper's good pairs reach 69% on GSM8K (8B→32B). Check the paper's MMLU and WinoGrande numbers in the PDF before quoting a comparison.
| | HellaSwag | ARC-C |
|---|---|---|
| Paper, good pairs | 93–98% | 91–101% |
| Paper, failed pairs | 59–68% | 41–44% |
| Ours 0.6B→4B | 86% | 61% |
| Ours 1.7B→8B | 86% | 76% |
| Ours, small model alone | 81–85% | 62–75% |

- The small-model row shows this metric flatters small pairs; we should always report it alongside.
- WikiText transfer/target perplexity: paper 1.08–1.18†, ours 1.27–1.28 (protocols may differ).

**Beyond the paper:** exact-prefix tokens (attention sink), speculative decoding and the L→S mapped draft, end-to-end TTFT in a deployed service. The paper reports mapping compute only.

**Pointers from the paper:**
- GSM8K is the paper's weakest task too (69% retention for 8B→32B, 18% for 8B→70B), and it uses completion mode with no chat template.
- Its λ=0.01 is on raw features; ours is in standardized units, so the values aren't comparable.
- Calibration R² predicts retention poorly (r = −0.20); attention-output cosine does better (r = +0.57).
- The MLP mapper only helped failed pairs; try k=8 + more data first (F).
