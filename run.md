# Run Guide

This guide covers setup and the main commands for reproducing the project experiments. Run commands from the repository root unless stated otherwise.

## Requirements

- Python 3.10+
- PyTorch 2.4+
- `transformers` 4.56+
- `datasets` 3.0+
- Hugging Face access for the Qwen3 models and datasets

See `requirements.txt` for the full Python dependency list.

## Install

```bash
git clone https://github.com/krishnayeswanth99/CML-KVCacheMapper.git
cd CML-KVCacheMapper
git lfs pull
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m tests.sanity
```

The sanity check should finish with `all sanity checks done`. For the FastAPI service, also install its dependencies:

```bash
pip install -r service/requirements.txt
```

## Hardware notes

| Workload                                     | Suggested hardware                                                 |
| -------------------------------------------- | ------------------------------------------------------------------ |
| 0.6B→1.7B smoke run, `mini/`, or `specsim`   | Laptop or CPU; the mini walkthrough is designed for low-memory use |
| 0.6B→4B or 1.7B→8B with both models resident | GPU with at least 40 GB memory                                     |
| 4B→8B with `--low-mem`                       | 24 GB GPU (L4 used in the report)                                  |
| Mapper fitting                               | Approximately 64 GB host RAM                                       |

Calibration needs substantial disk space: allow about 15–19 GB per model and 35–40 GB for a 4B/8B pair.

## Fit a mapper

The reported runs use `--lam 1000` in standardized units. The CLI default is `0.01`, so set this value explicitly.

```bash
python -m kvx.cli calib \
  --src Qwen/Qwen3-0.6B \
  --tgt Qwen/Qwen3-4B \
  --n-seq 500 \
  --out runs/q06_4b/calib

python -m kvx.cli fit \
  --calib runs/q06_4b/calib \
  --k 4 \
  --lam 1000 \
  --n-select 16384 \
  --out runs/q06_4b/s2l_k4.pt \
  --reverse runs/q06_4b/l2s_k4.pt
```

Calibration uses FineWeb-Edu. The example processes 500 sequences of 1,024 tokens, keeping every fourth token. Use `--n-seq`, `--seq-len`, and `--stride` to change the calibration sample. Use `--k 8` for the reported 4B→8B configuration. The reverse mapper is optional and is needed for experiments that use it.

## Run the project pipeline

```bash
# Main 0.6B→4B pair
bash scripts/run_pair.sh Qwen/Qwen3-0.6B Qwen/Qwen3-4B q06_4b

# 1.7B→8B pair with ablations
ABLATE=1 bash scripts/run_pair.sh Qwen/Qwen3-1.7B Qwen/Qwen3-8B q17_8b

# Smaller smoke-test pair
SMOKE=1 bash scripts/run_pair.sh Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B q06_17b
```

The script skips calibration when `runs/<tag>/calib/meta.json` already exists. Common environment variables include `K` (source layers), `LAM` (ridge regularization), and `P` (exact prefix length for speculative decoding).

## Evaluate quality and controls

Example MMLU run:

```bash
python -m kvx.cli eval --low-mem \
  --mapper runs/X/s2l_k8.pt \
  --tasks mmlu \
  --n 1500 \
  --modes target source transfer_p16 transfer_p16_q trunc_q \
  --out runs/X/eval_mmlu_n1500.json
```

Example GSM8K run:

```bash
python -m kvx.cli eval --low-mem \
  --mapper runs/X/s2l_k8.pt \
  --tasks gsm8k \
  --n-gen 500 \
  --modes target source transfer transfer_p16 transfer_p16_q trunc_q \
  --out runs/X/eval_gsm8k_n500.json
```

Example HotpotQA run:

```bash
python -m kvx.cli eval --low-mem \
  --mapper runs/X/s2l_k8.pt \
  --tasks hotpotqa \
  --n-gen 500 \
  --modes target source transfer transfer_p16 transfer_q transfer_p16_q trunc_q \
  --out runs/X/eval_hotpot_all.json
```

`--low-mem` runs the source model first, saves its KV cache, then loads the target model and mapper. It avoids keeping both models in GPU memory simultaneously. `--n` controls scored-question count; `--n-gen` controls generation-task count. Output JSON contains metrics and per-item outputs where available.

Paired bootstrap intervals are appropriate only when modes have paired item-level outputs. Identify other comparisons as unpaired or descriptive. In particular, the report's 3% mapped-only GSM8K result uses a separate n=100 run; do not present it as a paired improvement over the n=500 hybrid result.

## Benchmark speed

Mapping-only benchmark:

```bash
python -m kvx.cli bench \
  --mapper runs/X/s2l_k4.pt \
  --reverse-mapper runs/X/l2s_k4.pt \
  --out runs/X/bench.json
```

Hybrid handoff benchmark:

```bash
python -m kvx.cli hbench \
  --mapper runs/X/s2l_k8.pt \
  --out runs/X/hbench.json
```

`bench` measures mapping against target prefill. `hbench` measures mapping plus selected exact tokens against full target prefill. Keep these results separate and report hardware, prompt length, and included timing components. The report uses medians over repeated measurements.

## Speculative decoding

```bash
python -m kvx.cli spec \
  --mapper runs/X/s2l_k4.pt \
  --reverse-mapper runs/X/l2s_k4.pt \
  --prompts gsm8k \
  --exact-prefix 16 \
  --n 40 \
  --out runs/X/spec_gsm8k.json
```

Strategies include autoregressive and speculative decoding with re-prefill or mapped caches. The reverse-mapped draft is verified by the target, preserving target greedy output while affecting acceptance. A mapped target cache can change target behavior. The reported eager-mode runs were not faster than plain decoding in this setup.

## Run the FastAPI service

```bash
SRC_MODEL=Qwen/Qwen3-0.6B \
TGT_MODEL=Qwen/Qwen3-4B \
MAPPER_PATH=runs/q06_4b/s2l_k4.pt \
uvicorn service.app:app --host 0.0.0.0 --port 8000
```

The service accepts `POST /generate`. Set `escalate` to `true` and choose `handoff` as `mapped` or `reprefill` to compare escalation behavior. The benchmark clients are:

```bash
python service/bench_client.py --url http://localhost:8000 --out runs/service/latency.json
python service/load_test.py --url http://localhost:8000 --handoff mapped \
  --escalate-frac 0.3 --concurrency 1 2 4 8 --out runs/service/load.json
```

The service results measure latency and load with synthetic prompts; they do not evaluate answer quality.

## Rebuild figures and report

```bash
pip install matplotlib        # figures only; not in requirements.txt
python report/figures/make_figures.py
cd report/latex && tectonic -X compile main.tex
```

## Cloud and HPC runs

For GCP L4 runs, see `scripts/gcp_l4.sh` and the `gcp_remote*.sh` job scripts. They require `gcloud`, Terraform, an appropriately configured project, and L4 quota. For NYU HPC A100 runs, submit the stages in `scripts/kvx_job_slurm.sh` with `sbatch`. See the report and scripts for the exact job configuration.

## Interpreting results

The experiments cover selected Qwen3 pairs in one model family. Treat reported scores and speedups as results for those tested tasks, sample sizes, prompt lengths, and hardware. MMLU hybrid scores were within 2 points of target (paired 95% CI: −0.3 [−1.9, +1.3] for 0.6B→4B, −0.5 [−2.0, +0.9] for 4B→8B); this bounds the gap but does not establish statistical equivalence. The service benchmark measures speed rather than quality, and speculative decoding was not faster in the reported eager-mode setup.
