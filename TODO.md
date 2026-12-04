# kvx — run status, results, and TODO

Last updated: 2026-12-04. Hardware so far: 8 GB M2 laptop only, no GPU runs yet.

---

## 1. What still needs to run

### Before handing anything off (laptop, minutes)
- [ ] **λ sweep on the existing 0.6B→1.7B calibration.** CPU only, reuses `runs/q06_17b/calib`.
      ```bash
      for L in 1 100 1000 3000; do
        python -m kvx.cli fit --calib runs/q06_17b/calib --k 2 --lam $L --out runs/q06_17b/s2l_k2_lam$L.pt
      done
      ```
      Compare `holdout_r2_k` / `holdout_r2_v`, then re-run `eval` (WikiText + ARC-C) on the best one.
- [x] **Fixed `scripts/run_pair.sh`:** it now passes `--lam $LAM` (default 1000) to every fit and `--exact-prefix $P` (default 16) to `spec`. Before this, every fit silently used λ=0.01 and spec used the raw mapped cache.
- [ ] **Change the default `--lam` in `kvx/cli.py`** if the sweep confirms a larger λ wins.

### GPU (teammate). Needs ≥ 24 GB VRAM (40 GB safer for 8B) and ~40 GB disk per pair
- [ ] **Proposal pair 1: Qwen3 0.6B → 4B, full pipeline.** Calib (500 × 1024), fit, eval, spec, bench.
      `bash scripts/run_pair.sh Qwen/Qwen3-0.6B Qwen/Qwen3-4B q06_4b`
- [ ] **Proposal pair 2: Qwen3 1.7B → 8B, with ablations** (calibration size, k ∈ {1,2,8}, no RoPE stripping).
      Defaults are LAM=1000, P=16; override e.g. `LAM=100 bash scripts/run_pair.sh ...` once the sweep picks a value.
      `ABLATE=1 bash scripts/run_pair.sh Qwen/Qwen3-1.7B Qwen/Qwen3-8B q17_8b`
- [ ] **λ sweep per pair** on its own calibration data. The best λ shrinks as data grows, so it must be re-checked at 128K tokens.
- [ ] **Real wall-clock numbers** (`spec`, `bench`). Laptop timings are meaningless: swap made a 1.7B prefill take 58 s.
- [ ] Send back `runs/<tag>/` **without** `calib/` and `kvstash/` (huge).

### Cloud deployment (teammate)
- [ ] **Build and deploy the FastAPI cascade service** (proposal step 5). It doesn't exist yet. It should serve requests with the small model, escalate to the big model, and hand off the mapped KV cache (+ exact first 16 tokens) instead of re-prefilling.
- [ ] Measure end-to-end latency on the deployed service: escalation with mapped cache vs. with re-prefill.

### Never run yet
- [ ] `kvx.cli spec`: S→L cascade handoff and L→S mapped draft (needs both models resident, so GPU).
- [ ] `kvx.cli specsim`: one model at a time, **can run on the laptop**:
      `python -m kvx.cli specsim --mapper runs/q06_17b/s2l_k2.pt --reverse-mapper runs/q06_17b/l2s_k2.pt --exact-prefix 16 --out runs/q06_17b/specsim.json`
- [ ] `kvx.cli bench`: prefill vs mapping latency across context lengths (GPU).
- [ ] Larger eval for 0.6B→1.7B: the runs below used n=100, which is too noisy (see caveats).
- [ ] `mini/step6_specdec.py`: written, killed (both models in memory, so 8 GB swap). Options: rewrite one-model-at-a-time like `specsim`, shrink it, or run on GPU.
- [ ] Re-run `mini/step5_transfer.py` once to confirm it still works after `map_cache` moved into `mini/kvmap.py` (the refactor has been syntax-checked only).

### Not built yet (from the proposal / README)
- [ ] FastAPI cascade service (proposal step 5): teammate, see *Cloud deployment* above
- [ ] MLP mapper variant
- [ ] Nsight profiling

---

## 2. What we ran

| Run | Where | Settings | Output |
|---|---|---|---|
| kvx calibration, 0.6B → 1.7B | laptop | SMOKE: 128 seqs × 1024 tok, stride 4 → 32,768 tokens | `runs/q06_17b/calib/` |
| kvx fit S→L and L→S | laptop | k=2, λ=0.01, 29,492 fit tokens | `runs/q06_17b/{s2l,l2s}_k2.{pt,json}` |
| kvx eval, multiple choice | laptop, `--low-mem` | HellaSwag + ARC-C, n=100 each | `runs/q06_17b/eval_mc_k2.json` |
| kvx eval, WikiText-2 | laptop | 6,144 tokens | `runs/q06_17b/eval_wt_k2.json` |
| mini steps 1–5 | laptop | 32 seqs × 1024 tok, stride 4 → 8,192 tokens; held out last 4 docs | `mini/data/` |

`runs/q06_17b/eval.log` is an earlier eval attempt (n=200) that produced no results file. Ignore it.

---

## 3. Results

### 3.1 kvx mapper fit (0.6B ↔ 1.7B, k=2, λ=0.01)
| Direction | Held-out R² K | Held-out R² V | Params |
|---|---|---|---|
| S→L (0.6B → 1.7B) | 0.709 | **0.284** | 117.5M |
| L→S (1.7B → 0.6B) | 0.740 | 0.617 | 117.5M |

### 3.2 kvx WikiText-2 (S→L), perplexity, lower is better
| Condition | PPL | KL vs target | Top-1 agree | Gap recovered* |
|---|---|---|---|---|
| target (1.7B own prefill) | 16.92 | 0 | 100% | — |
| transfer_p64 | 18.81 | 0.238 | 86.0% | 58% |
| transfer_p4 | 19.41 | 0.291 | 84.0% | 45% |
| transfer | 19.89 | 0.319 | 82.6% | 34% |
| source (0.6B alone) | 21.43 | — | — | 0% |
| no prefix (1.7B, no context) | 22.92 | — | — | — |

\* (source − x) / (source − target)

### 3.3 kvx multiple choice (S→L), acc_norm, n=100
| Condition | HellaSwag | ARC-C |
|---|---|---|
| target (1.7B) | 0.46 | 0.46 |
| source (0.6B) | 0.48 | 0.34 |
| transfer | 0.45 | 0.34 |
| transfer_p4 | 0.48 | 0.36 |
| transfer_p16 | 0.46 | 0.38 |

### 3.4 mini (0.6B → 1.7B, 8K calibration tokens)
**Step 4, mapper fit (held-out R², whole unseen documents):**
| Setting | K | V |
|---|---|---|
| k=1, λ=0.01 | 0.635 | 0.435 |
| k=2, λ=0.01 | 0.589 | 0.353 |
| k=1, λ=1000 | 0.667 | 0.490 |
| **k=2, λ=1000** | **0.679** | **0.500** |

**Step 5, FineWeb continuation** (768-tok context, 256-tok continuation, 8 unseen docs):
| Condition | PPL | KL | Top-1 agree |
|---|---|---|---|
| target | 15.08 | 0 | 100% |
| transfer_p16 | 17.11 | 0.183 | 85.5% |
| source | 18.87 | — | — |
| transfer | 19.36 | 0.257 | 81.3% |
| no context | 20.04 | — | — |

---

## 4. Findings so far
1. **The mapped cache carries real context, and the first tokens decide whether it pays off.** On both WikiText (kvx) and FineWeb (mini), the raw mapped cache is only about as good as the small model alone. Letting the big model compute its own first 4–64 tokens recovers roughly half of the small→big gap (kvx p64: 58%; mini p16: 47%).
2. **λ = 0.01 overfits.** In mini, raising λ (standardized units) to about 1000 improved held-out R² on every layer tested. With λ=0.01, adding a second source layer (k=2) made results worse than k=1. kvx's S→L V R² (0.28) is far below mini's (0.50) despite 4× more data, which points the same way. **Not yet confirmed in kvx.** That is the first TODO.
3. **V is harder than K** (S→L: K 0.71 vs V 0.28 in kvx). The last layer is the hardest (mini layer 27: K 0.46, V 0.16).
4. **Same-index layers match best for 0.6B ↔ 1.7B** (both have 28 layers). Layer selection should matter more for 0.6B → 8B (36 layers).
5. **L→S is much easier than S→L** (V R² 0.62 vs 0.28). That is promising for the "mapped draft" spec-decoding use, which is lossless.

## 5. Caveats
- **HellaSwag at n=100 can't tell the models apart** (source 0.48 ≥ target 0.46), so it says nothing about transfer quality at this size. ARC-C at n=100 has roughly ±5 points of noise. Treat 3.3 as a smoke test.
- kvx and mini numbers aren't directly comparable: different test text (WikiText vs FineWeb), held-out splits (last 10% of rows vs whole documents), and data size.
- All timings so far come from a swapping 8 GB laptop and aren't usable.
