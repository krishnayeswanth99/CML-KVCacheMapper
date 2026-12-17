# 8. Reproducibility

## 8.1 Code map

| Path | What |
|---|---|
| `kvx/calib.py` | FineWeb-Edu calibration: dumps RoPE-stripped K/V of both models |
| `kvx/mapper.py` | Ridge mapper (fit, load, map), layer selection, `map_with_exact_prefix` |
| `kvx/evaluate.py` | `Scorer` (all modes incl. hybrid and `trunc_*`), `KVStash`, tasks (WikiText, HellaSwag, ARC, MMLU, GSM8K, WinoGrande, HotpotQA) |
| `kvx/specdec.py` | Greedy speculative decoding and handoff strategies |
| `kvx/cli.py` | `calib`, `fit`, `eval` (`--low-mem`), `spec`, `specsim`, `bench`, `hbench` |
| `service/` | FastAPI cascade service, latency and load clients (PR #2) |
| `scripts/kvx_job_slurm.sh`, `scripts/run_pair.sh` | HPC A100 pipeline (PR #1) |
| `scripts/gcp_l4.sh`, `infra/gcp/main.tf` | GCP L4 VM via Terraform (+ result bucket) |
| `scripts/gcp_remote*.sh` | The job scripts that ran on the VM (one per batch) |
| `mini/` | Step-by-step educational rebuild (laptop) |
| `report/figures/make_figures.py` | Regenerates the report figures from `runs/` |

## 8.2 Commands

```bash
pip install -r requirements.txt     # torch, transformers>=4.56, datasets, accelerate, numpy, tqdm

# 1. calibrate (both models over FineWeb-Edu; ~35-40 GB of fp16 memmaps for 4B/8B) and fit
python -m kvx.cli calib --src Qwen/Qwen3-4B --tgt Qwen/Qwen3-8B --n-seq 500 --out runs/X/calib
python -m kvx.cli fit --calib runs/X/calib --k 8 --lam 1000 --n-select 16384 --out runs/X/s2l_k8.pt

# 2. hybrid study (one model resident at a time; fits 4B+8B on a 24 GB L4)
python -m kvx.cli eval --low-mem --mapper runs/X/s2l_k8.pt --tasks mmlu --n 1500 \
  --modes target source transfer_p16 transfer_p16_q trunc_q transfer_p16_f10 trunc_f10 transfer_p16_f25 trunc_f25 \
  --out runs/X/eval_mmlu_n1500.json
python -m kvx.cli eval --low-mem --mapper runs/X/s2l_k8.pt --tasks gsm8k --n-gen 500 \
  --modes target source transfer transfer_p16 transfer_p16_q trunc_q --out runs/X/eval_gsm8k_n500.json
python -m kvx.cli eval --low-mem --mapper runs/X/s2l_k8.pt --tasks hotpotqa --n-gen 500 \
  --modes target source transfer transfer_p16 transfer_q transfer_p16_q trunc_q transfer_p16_f10 transfer_p16_f25 \
  --out runs/X/eval_hotpot_all.json
python -m kvx.cli eval --low-mem --mapper runs/X/s2l_k8.pt --tasks hotpotqa --n-gen 500 \
  --modes trunc_f10 trunc_f25 --out runs/X/eval_hotpot_trunc.json

# 3. handoff timing
python -m kvx.cli hbench --mapper runs/X/s2l_k8.pt --out runs/X/hbench.json

# 4. figures (needs matplotlib)
python report/figures/make_figures.py
```

The `--dtype` flag (bf16 / fp16 / fp32) goes **before** the subcommand: `python -m kvx.cli --dtype fp32 spec ...`.

## 8.3 GCP workflow (what produced `runs/gcp_*`)

```bash
gcloud auth login                       # account kp3487@nyu.edu, project cml-hw1
DISK_GB=300 ZONES="asia-east1-a asia-east1-b us-central1-a" bash scripts/gcp_l4.sh up   # Terraform, tries zones until an L4 is free
REMOTE=gcp_remote_hybrid5.sh bash scripts/gcp_l4.sh run   # tars the working tree, starts the job with nohup
bash scripts/gcp_l4.sh status           # tail of the remote log
bash scripts/gcp_l4.sh pull             # results from gs://kvx-artifacts-cml-hw1 (no .pt)
bash scripts/gcp_l4.sh down             # destroys the VM only; the bucket is kept
```

- **Mappers.** The job scripts fetch fitted mappers from the bucket when present (`runs/gcp_hyb_*/s2l_k*.pt`), so reruns skip the ~1 h calibration and fit.
- **Uploads.** Each finished result is uploaded immediately, so stopping the VM loses nothing that already finished.
- **L4 stock-outs.** In December 2026, US and EU zones were often out of L4s. asia-east1 worked.
- **Machine and cost.** `g2-standard-16` + 1× L4, about $1.2/h. The quota is 1 GPU.
- **Total GCP spend** for all December runs was about $60–70 of the $298.65 welcome credit (estimate; check Billing).

| Script | Produced |
|---|---|
| `gcp_remote.sh` | `runs/gcp_q06_4b/` (investigations A, E, G; MMLU/GSM8K/WinoGrande) |
| `gcp_remote_q4_8b.sh` | `runs/gcp_q4_8b/` |
| `gcp_remote_hybrid.sh` … `hybrid4.sh` | `runs/gcp_hyb_*/eval_{mmlu,hotpot,hotpot_all,gsm8k,hotpot_trunc,mmlu_trunc}.json` |
| `gcp_remote_hybrid5.sh` | `runs/gcp_hyb_*/{hbench,eval_mmlu_n1500,eval_gsm8k_n500}.json` |

## 8.4 Run times on one L4 (for planning reruns)

| Job | 0.6B→4B | 4B→8B |
|---|---|---|
| calib + fit (approx.) | ~1 h | ~1.5 h |
| MMLU n=1500, 9 modes | ~55 min | ~75 min |
| GSM8K n=500, 5–6 modes | ~4 h | ~6.5 h |
| HotpotQA n=500, 9 modes | ~75 min | ~75 min |
| hbench | ~3 min | ~4 min |
