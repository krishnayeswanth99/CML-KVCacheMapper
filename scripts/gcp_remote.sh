#!/usr/bin/env bash
# Runs ON the GCP L4 VM (started by scripts/gcp_l4.sh). 0.6B -> 4B pair only.
# Re-runnable: finished steps are skipped. Results go to ~/kvx/runs/gcp_q06_4b/.
# Order = priority for the presentation: G (MC with a few exact tokens), A (spec in fp32), E (lambda 0.01).
set -euo pipefail
cd ~/kvx
export HF_HOME=~/hf
# the image installs the NVIDIA driver on first boot; wait for it (up to 15 min)
for i in $(seq 1 90); do nvidia-smi > /dev/null 2>&1 && break; echo "waiting for the GPU driver..."; sleep 10; done
if [ ! -f ~/.setup_done ]; then
  python3 -m venv --help > /dev/null 2>&1 && python3 -c 'import ensurepip' 2>/dev/null || {
    sudo apt-get update -qq && sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq python3-venv; }
  rm -rf ~/venv
  python3 -m venv ~/venv
  ~/venv/bin/pip install -q --upgrade pip
  ~/venv/bin/pip install -q torch --index-url https://download.pytorch.org/whl/cu128
  ~/venv/bin/pip install -q -r requirements.txt
  touch ~/.setup_done
fi
source ~/venv/bin/activate
nvidia-smi --query-gpu=name,memory.total --format=csv

D=runs/gcp_q06_4b
mkdir -p $D
step() { local out=$1; shift; if [ -f "$out" ]; then echo "skip: $out"; else echo "== $(date +%T) making $out"; "$@"; fi; }

# Same settings as the A100 run (scripts/run_pair.sh, full mode), forward mapper only.
step $D/calib/meta.json python -m kvx.cli calib --src Qwen/Qwen3-0.6B --tgt Qwen/Qwen3-4B --n-seq 500 --out $D/calib
step $D/s2l_k4.json     python -m kvx.cli fit --calib $D/calib --k 4 --lam 1000 --n-select 16384 --out $D/s2l_k4.pt

# Done on 2026-12-10 (first L4 run, results committed): G eval_mc_p4p16, A spec_gsm8k_fp32, E s2l_k4_lam0.01.

# The paper's other benchmarks (completion mode, no chat template). Waits for ~/go so code can be fixed first.
while [ ! -f ~/go ]; do echo "waiting for ~/go"; sleep 20; done
step $D/eval_mmlu.json python -m kvx.cli eval --mapper $D/s2l_k4.pt --tasks mmlu \
  --modes target transfer transfer_p4 transfer_p16 transfer_shared source --n 1000 --out $D/eval_mmlu.json
step $D/eval_gsm8k.json python -m kvx.cli eval --mapper $D/s2l_k4.pt --tasks gsm8k \
  --modes target transfer transfer_p16 transfer_shared source --n-gen 100 --out $D/eval_gsm8k.json
step $D/eval_wino.json python -m kvx.cli eval --mapper $D/s2l_k4.pt --tasks winogrande \
  --modes target transfer transfer_p4 transfer_p16 source --n 1267 --out $D/eval_wino.json

echo "== $(date +%T) ALL DONE"
