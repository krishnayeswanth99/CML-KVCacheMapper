# Cross-Model KV Cache Mapping for Faster LLM Cascade Handoffs

In a small→large LLM cascade, escalating a request means the large model re-reads the whole prompt.
This project reimplements closed-form **cross-model KV cache mapping**
(Heo et al., arXiv [2608.03893](https://arxiv.org/abs/2608.03893); no official code was released) for
Qwen3 pairs, so the large model can start from the small model's mapped KV cache instead of its own prefill.
On top of the mapping it adds:

- **Hybrid exact/mapped prefill**: the large model computes a few tokens itself (the question, the first
  tokens, or the last F% of the prompt) on top of the mapped cache.
- **No-context controls** (`trunc_*`): the same exact tokens with no mapped context. These measure what the
  mapped cache actually contributes, with paired bootstrap CIs.
- **Performance characterisation** of the handoff (512–8K tokens, A100 and L4).
- **A FastAPI cascade service** with mapped vs. re-prefill handoff, plus latency and load tests.
- **Speculative decoding** with mapped target and draft caches.
- **Cloud infrastructure**: Terraform-provisioned GCP L4 VM with a result bucket, and a low-memory mode that
  fits a 4B + 8B pair on one 24 GB GPU.

**Team:** Krishna Yeswanth Peddi (kp3487), Sameera Bangaru (sb10517). Cloud and Machine Learning, Fall 2026.

## Deliverables

| What | Where |
|---|---|
| Final report (PDF) | [`report/latex/main.pdf`](report/latex/main.pdf) (LaTeX source: `report/latex/main.tex`, `refs.bib`) |
| Presentation slides | `KV_Cache_Transfer_20_Slides_25min.pptx` |
| Code | this repository (setup and run instructions below) |
| All result files | `runs/` (JSON per experiment; see [Results map](#results-map)) |
| Proposal | `proposal.pdf` |

## Key results

| Finding | Number |
|---|---|
| Mapping alone vs. large-model prefill | 3.4–11.9× faster (A100), 5.3–9.0× (L4) |
| Plain transfer retention, MMLU / GSM8K | 0.6B→4B: 60% / 1%; 4B→8B: 90% / 86% |
| Question computed exactly, MMLU (n=1500) | within 2 points of the large model for both pairs (0.687 vs 0.689; 0.740 vs 0.745; paired 95% CI of the gap ⊂ [−2.0, +1.3]), 18% exact tokens |
| Question computed exactly, GSM8K 0.6B→4B (n=500) | 3% → 79% (large model 85%), 7% exact tokens |
| What the mapped context adds (hybrid − no-context control) | GSM8K: +23 (0.6B), +21 (4B) · HotpotQA F1: +0.5 (0.6B), +40 (4B) · MMLU: +2–3 |
| Hybrid handoff TTFT speed-up, 2K–8K tokens (L4) | 4.4–7.0× with 16 exact tokens; 2.6–5.0× with 16 + last 64 exact |
| Cascade service escalation TTFT at 8K (A100) | 3.5× (4B) and 5.1× (8B) faster than re-prefill |

Full tables, confidence intervals and discussion are in the report.

## Repository layout

```
kvx/                    core library
  common.py             model/tokenizer loading, KV cache access, RoPE tables
  calib.py              calibration: runs both models over FineWeb-Edu, dumps RoPE-stripped K/V
  mapper.py             layer selection, ridge fit, KVMapper.map, map_with_exact_prefix
  evaluate.py           evaluation modes (target/source/transfer*/trunc*), KV stash, all task protocols
  specdec.py            greedy speculative decoding and the handoff strategies
  specsim.py            exact single-model-at-a-time simulation of speculative decoding
  cli.py                command-line entry point (calib, fit, eval, spec, specsim, bench, hbench)
service/                FastAPI cascade service (app.py) + latency (bench_client.py) and load (load_test.py) clients
infra/gcp/main.tf       Terraform: L4 VM (g2-standard-16) + Cloud Storage bucket for mappers/results
scripts/
  run_pair.sh           full pipeline for one pair (calib → fit → eval → spec → bench, optional ablations)
  kvx_job_slurm.sh      the same pipeline split into Slurm jobs (NYU HPC A100)
  service_eval.sh       start the service, run latency + load tests, stop it (Slurm or any GPU box)
  gcp_l4.sh             create/destroy the GCP VM, ship code, start jobs, pull results
  gcp_remote*.sh        job scripts that ran on the VM (one per batch of experiments)
tests/sanity.py         RoPE, cache, speculative-decoding and identity-mapper checks
mini/                   step-by-step educational rebuild of the method (runs on an 8 GB laptop)
runs/                   all results (JSON + logs); small mappers via Git LFS
report/                 final report (latex/), section notes (*.md), figures/ + make_figures.py
```

## Setup

**Requirements:** Python 3.10+, PyTorch ≥ 2.4, `transformers` ≥ 4.56, `datasets` ≥ 3.0 (see `requirements.txt`).
Models (`Qwen/Qwen3-0.6B`, `-1.7B`, `-4B`, `-8B`) and datasets download from the Hugging Face Hub on first use.

```bash
git clone https://github.com/krishnayeswanth99/CML-KVCacheMapper.git
cd CML-KVCacheMapper
git lfs pull                                   # small committed mappers (*.pt)
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt                # library
pip install -r service/requirements.txt        # only for the cascade service
pip install matplotlib                         # only for regenerating the figures
python -m tests.sanity                         # should end with "all sanity checks done"
```

**Hardware:**

| Task | Needs |
|---|---|
| 0.6B→1.7B smoke test, `mini/` walkthrough, `specsim` | laptop (8 GB Apple M-series or CPU) |
| 0.6B→4B, 1.7B→8B (both models resident) | one GPU with ≥ 40 GB (A100) |
| 4B→8B | one 24 GB GPU (L4) with `--low-mem` |
| Mapper fit | ~64 GB host RAM |
| Calibration dump | ~15 GB (0.6B) to ~19 GB (4B/8B) disk per model, ~35–40 GB per 4B/8B pair |

All commands run from the repo root. Commands default to bf16; pass `--dtype fp16|fp32` **before** the
subcommand (e.g. `python -m kvx.cli --dtype fp32 spec ...`). `--device` is picked automatically (CUDA, then MPS, then CPU).

## Reproducing the results

> **Ridge λ:** every reported result uses `--lam 1000` (standardized units). The CLI default is 0.01, so pass
> `--lam 1000` explicitly. `scripts/run_pair.sh` already does.

### 1. Calibrate and fit a mapper

```bash
python -m kvx.cli calib --src Qwen/Qwen3-0.6B --tgt Qwen/Qwen3-4B --n-seq 500 --out runs/q06_4b/calib
python -m kvx.cli fit --calib runs/q06_4b/calib --k 4 --lam 1000 --n-select 16384 \
    --out runs/q06_4b/s2l_k4.pt --reverse runs/q06_4b/l2s_k4.pt
```

- `calib`: 500 FineWeb-Edu sequences × 1024 tokens, every 4th token kept (~128K tokens). `--n-seq`, `--seq-len`, `--stride`.
- `fit`: `--k` source layers per target layer (4 default; 8 for 4B→8B), `--n-select` tokens for layer selection,
  `--n-fit` to use fewer calibration tokens, `--no-strip` to skip RoPE stripping (ablation),
  `--reverse` to also fit the large→small mapper. Writes held-out R² to a `.json` next to the `.pt`.
- Calibration + fit takes ~1 h (0.6B→4B) to ~1.5 h (4B→8B) on an L4. The fitted mappers for the large pairs are
  0.6–1.2 GB and are not in Git; rebuild them with these two commands.

### 2. Core pipeline for one pair (quality, speculative decoding, speed)

```bash
bash scripts/run_pair.sh Qwen/Qwen3-0.6B Qwen/Qwen3-4B q06_4b               # pair 1
ABLATE=1 bash scripts/run_pair.sh Qwen/Qwen3-1.7B Qwen/Qwen3-8B q17_8b      # pair 2 + k / data / RoPE ablations
SMOKE=1 bash scripts/run_pair.sh Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B q06_17b    # laptop smoke test
```

Env vars: `K` (source layers), `LAM` (default 1000), `P` (exact prefix tokens in speculative decoding, default 16).
It skips calibration if `runs/<tag>/calib/meta.json` exists.

### 3. Quality evaluation and the hybrid study

```bash
# MMLU, both models resident (A100) or --low-mem (L4: one model at a time)
python -m kvx.cli eval --low-mem --mapper runs/X/s2l_k8.pt --tasks mmlu --n 1500 \
  --modes target source transfer_p16 transfer_p16_q trunc_q transfer_p16_f10 trunc_f10 transfer_p16_f25 trunc_f25 \
  --out runs/X/eval_mmlu_n1500.json

# GSM8K 8-shot chain of thought (generation)
python -m kvx.cli eval --low-mem --mapper runs/X/s2l_k8.pt --tasks gsm8k --n-gen 500 \
  --modes target source transfer transfer_p16 transfer_p16_q trunc_q --out runs/X/eval_gsm8k_n500.json

# HotpotQA distractor (generation, ~1.5K-token contexts)
python -m kvx.cli eval --low-mem --mapper runs/X/s2l_k8.pt --tasks hotpotqa --n-gen 500 \
  --modes target source transfer transfer_p16 transfer_q transfer_p16_q trunc_q transfer_p16_f10 transfer_p16_f25 \
  --out runs/X/eval_hotpot_all.json
python -m kvx.cli eval --low-mem --mapper runs/X/s2l_k8.pt --tasks hotpotqa --n-gen 500 \
  --modes trunc_f10 trunc_f25 --out runs/X/eval_hotpot_trunc.json
```

- `--tasks`: `hellaswag arc_challenge mmlu winogrande gsm8k hotpotqa wikitext`.
- `--n`: questions for scored tasks; `--n-gen`: questions for generation tasks (gsm8k, hotpotqa);
  `--n-chunks`: WikiText chunks.
- `--low-mem`: phase 1 runs the small model and stashes its KV caches in `runs/X/kvstash/`; phase 2 runs the large
  model and the mapper. Never holds both models.
- Output JSON has accuracy (or EM/F1), retention, `exact_frac` per mode, and per-question results
  (`items` for MMLU, `samples` for generation tasks) for paired bootstrap CIs.

**Mode names:**

| Mode | Large model computes | Rest of the prompt |
|---|---|---|
| `target` | everything (upper bound) | – |
| `source` | – (small model answers alone) | – |
| `transfer` | nothing | mapped |
| `transfer_p<N>` | first N tokens | mapped |
| `transfer_s<S>` | last S tokens | mapped |
| `transfer_q` | the question (everything after the few-shot block / passages) | mapped |
| `transfer_f<F>` | last F% of the prompt (prefix counts toward F) | mapped |
| `transfer_shared` | the few-shot block (like a cached system prompt) | question mapped |
| `trunc_q`, `trunc_f<F>`, `trunc_s<S>` | the same exact tokens, **with no context before them** (control) | dropped |

Suffixes combine, e.g. `transfer_p16_q` = first 16 tokens + question exact. Sanity check:
`transfer_p16_s99999` makes every token exact and must reproduce `target`.

### 4. Speed: mapping and hybrid handoff

```bash
python -m kvx.cli bench  --mapper runs/X/s2l_k4.pt --reverse-mapper runs/X/l2s_k4.pt --out runs/X/bench.json
python -m kvx.cli hbench --mapper runs/X/s2l_k8.pt --out runs/X/hbench.json
```

- `bench`: mapping time vs. large-model prefill, `--lengths 512 1024 2048 4096 8192`, median of `--reps 3`.
- `hbench`: full hybrid handoff (map + exact first 16, + last 64, + last 10% / 25%) vs. full prefill, median of
  `--reps 5`. Measures the small model's prefill, frees it, then loads the large one (fits 4B+8B on an L4).

### 5. Speculative decoding

```bash
python -m kvx.cli spec --mapper runs/X/s2l_k4.pt --reverse-mapper runs/X/l2s_k4.pt \
    --prompts gsm8k --exact-prefix 16 --n 40 --out runs/X/spec_gsm8k.json
python -m kvx.cli spec --mapper runs/X/s2l_k4.pt --reverse-mapper runs/X/l2s_k4.pt \
    --prompts longdoc --ctx-len 1024 --exact-prefix 16 --n 40 --out runs/X/spec_longdoc.json
```

Strategies compared: `ar_reprefill`, `ar_mapped`, `sd_reprefill`, `sd_mapped` (S→L cascade handoff) and
`sd_draft_prefill`, `sd_draft_mapped` (L→S mapped draft, lossless by verification). Flags: `--gamma` (draft length, 4),
`--max-new` (128), `--show` to print outputs. `specsim` (same flags, plus `--gammas 2 4 6 8`) computes the same
acceptance statistics with one model in memory at a time, for small-memory machines.

### 6. Cascade service (FastAPI)

```bash
SRC_MODEL=Qwen/Qwen3-0.6B TGT_MODEL=Qwen/Qwen3-4B MAPPER_PATH=runs/q06_4b/s2l_k4.pt \
  uvicorn service.app:app --host 0.0.0.0 --port 8000
```

Env vars: `SRC_MODEL`, `TGT_MODEL`, `MAPPER_PATH`, `DTYPE` (bf16), `EXACT_PREFIX` (16), `MAX_PROMPT_TOKENS` (8192).
One GPU, so requests are served one at a time (a lock around the models).

| Endpoint | What it does |
|---|---|
| `GET /health` | device, models, mapper path, exact-prefix setting, peak GPU memory |
| `POST /generate` | `{"prompt": ..., "max_new_tokens": 64, "escalate": false, "handoff": "mapped" \| "reprefill", "chat": false, "return_tokens": false}`. The small model answers; with `escalate: true` the large model takes over by the chosen handoff. Returns `text`, `model_used`, `small_prefill_ms`, `handoff_ms`, `escalation_ttft_ms`, `ttft_ms`, `total_ms`, `prompt_tokens`, `new_tokens` and `queue_ms`. `chat: true` wraps the prompt in the Qwen chat template. |

Demo: send the same long prompt twice with `"escalate": true`, once with `"handoff": "mapped"` and once with
`"reprefill"`, and compare `escalation_ttft_ms`.

```bash
python service/bench_client.py --url http://localhost:8000 --out runs/service/latency.json   # latency vs. length
python service/load_test.py   --url http://localhost:8000 --handoff mapped --escalate-frac 0.3 \
    --concurrency 1 2 4 8 --out runs/service/load.json                                     # throughput
bash scripts/service_eval.sh q06_4b     # all of the above end to end (Slurm or any GPU machine)
```

`load_test.py --all-big` sends every request to the large model (the no-cascade baseline).

### 7. Figures and report

```bash
python report/figures/make_figures.py                 # rebuilds report/figures/*.png from runs/
cd report/latex && tectonic -X compile main.tex       # or upload main.tex, refs.bib and ../figures/ to Overleaf
```

## Running in the cloud

### Google Cloud (L4)

Prerequisites: `gcloud` (logged in), Terraform, a project with L4 quota. Set your project in
`infra/gcp/main.tf` (`variable "project"`) and at the top of `scripts/gcp_l4.sh` (`PROJECT`, and the
`--account` in `G=`).

```bash
DISK_GB=300 bash scripts/gcp_l4.sh up               # Terraform apply; tries L4 zones in turn until one has capacity
REMOTE=gcp_remote_hybrid5.sh bash scripts/gcp_l4.sh run   # ship the working tree, start the job with nohup
bash scripts/gcp_l4.sh status                       # tail of the remote log
bash scripts/gcp_l4.sh pull                         # results from the bucket (works after the VM is gone)
bash scripts/gcp_l4.sh down                         # destroy the VM; the bucket with mappers/results is kept
```

Other subcommands: `sync` (re-ship code without starting), `go` (release a job that waits for it), `fetch`
(copy results straight from the VM). The VM is a `g2-standard-16` (1× L4 24 GB, 16 vCPU, 64 GB RAM) with a
Deep Learning CUDA image. Job scripts install the environment on first boot, fetch cached mappers from the bucket
if present (skipping the ~1 h calibration), and upload every finished result immediately.

| Job script | Produced |
|---|---|
| `gcp_remote.sh` | `runs/gcp_q06_4b/` (λ, fp32 and short-prompt checks; MMLU / GSM8K / WinoGrande for 0.6B→4B) |
| `gcp_remote_q4_8b.sh` | `runs/gcp_q4_8b/` (4B→8B, k=8, first MMLU / GSM8K run) |
| `gcp_remote_hybrid.sh` … `hybrid4.sh` | `runs/gcp_hyb_*/eval_{mmlu,mmlu_trunc,gsm8k,hotpot,hotpot_all,hotpot_trunc}.json` |
| `gcp_remote_hybrid5.sh` | `runs/gcp_hyb_*/{eval_mmlu_n1500,eval_gsm8k_n500,hbench}.json` |

**Run times on one L4:** calib + fit ~1 h (0.6B→4B) / ~1.5 h (4B→8B); MMLU n=1500, 9 modes ~55 / ~75 min;
GSM8K n=500, 5–6 modes ~4 / ~6.5 h; HotpotQA n=500, 9 modes ~75 min; hbench ~3–4 min.

### HPC with Slurm (A100)

```bash
sbatch scripts/kvx_job_slurm.sh 1   # setup, sanity checks, pair 1 calibration + λ sweep
sbatch scripts/kvx_job_slurm.sh 2   # pair 1 fit, eval, spec, bench
sbatch scripts/kvx_job_slurm.sh 3   # pair 2 calibration + λ sweep
sbatch scripts/kvx_job_slurm.sh 4   # pair 2 fit, eval, spec, bench
sbatch --time=06:00:00 scripts/kvx_job_slurm.sh 5   # pair 2 ablations
sbatch --gres=gpu:a100:1 scripts/service_eval.sh q06_4b   # cascade service benchmarks
```

Set `WORK_DIR` to persistent storage (~150 GB; default `$SCRATCH/kvx-work`). Resubmitting a part skips finished steps.

## Results map

| Directory | Hardware | Contents |
|---|---|---|
| `runs/q06_4b/`, `runs/q17_8b/` | A100 | mapper R² (`s2l_*.json`, `l2s_*.json`), λ sweeps, core quality (`eval_k*.json`), ablations, `spec_*.json`, `bench.json` |
| `runs/q06_17b/` | laptop | smoke-test pair (mappers committed) |
| `runs/gcp_q06_4b/` | L4 | short-prompt exact-prefix rerun, λ=0.01 check, MMLU / GSM8K / WinoGrande |
| `runs/gcp_q4_8b/` | L4 | first 4B→8B run (small n) |
| `runs/gcp_hyb_q06_4b/`, `runs/gcp_hyb_q4_8b/` | L4 | hybrid study (MMLU n=1500, GSM8K n=500, HotpotQA n=500, controls) and `hbench.json` |
| `runs/service_q06_4b/`, `runs/service_q17_8b/` | A100 | service latency and load tests |

## Implementation notes

- **Matched KV.** Qwen3 0.6B–8B all have 8 KV heads × 128 dims, and share a tokenizer. `calib` re-checks this.
- **RoPE factoring.** Source keys are stripped of RoPE using the source rotary tables, mapped in position-free
  space, and the target RoPE is re-applied. Values are mapped directly. Qwen3 applies `k_norm` before RoPE, so
  the stripped keys are the post-norm keys. RoPE tables are rebuilt from configs, so mapping never needs the
  source model in memory.
- **Per-head ridge, one solve per layer.** All heads of a target layer share the same features (k selected
  layers × 8 heads × 128); one `(k·1024 × 1024)` closed-form solve in float64 gives every per-head `W^{l,h}` as
  its column blocks. No parameters are shared across heads.
- **Standardization before the Gram.** Qwen3 V has massive-activation channels (row norm ~250 vs. a median of 30
  in some layers), so the raw Gram spans ~1e6 to 1e-3. Columns are standardized and the scale folded back into W
  (identity-mapping test: V R² 0.97 → 0.996). λ is therefore in standardized units.
- **Held-out layer selection.** With tokens ≈ features, in-sample single-source R² goes to 1 for every layer, so
  selection scores on a held-out 20%.
- **Exact tokens.** Under causal attention the KV of token i depends only on tokens ≤ i, so an exact prefix is
  computed by prefilling the first N tokens alone, and an exact suffix by letting the large model run those tokens
  on top of the mapped cache.

## Known limitations

Qwen3 only (one family, one tokenizer); targets up to 8B; hybrid-study prompts up to ~1.5K tokens. Exact tokens
are chosen by task structure, not a learned score. Single run per setting (accuracy has paired CIs; timings are
medians). The service measures speed, not answer quality, and uses synthetic prompts. All code runs in Hugging
Face eager mode (no CUDA graphs / `torch.compile`), which is why speculative decoding is not faster than plain
decoding here. The MLP mapper variant and Nsight profiling were not done. See the report, Section 7.

## References

- T. Heo et al., *Cross-Model KV Cache Transfer in LLM Families: A Closed-Form Linear Mapping for Prefill Reuse*, arXiv:2608.03893, 2026.
- S. Sarkar et al., *RaReCache: Bridging the Gap in Cross-Model KV Cache Reuse via Rank Disagreement-based Selective Recomputation*, arXiv:2610.11358, 2026.
- Full bibliography: `report/latex/refs.bib`.
