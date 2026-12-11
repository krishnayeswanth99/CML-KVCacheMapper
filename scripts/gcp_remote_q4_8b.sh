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

# Qwen3-4B -> 8B, k=8: the closest match to the paper's 3B->8B "good" pair. Does a bigger source fix
# MMLU / GSM8K? The two models + mapper don't fit in 24 GB together, so the evals use --low-mem
# (small model first, its caches stashed on disk, then big model + mapper). Calibration already loads
# one model at a time.
D=runs/gcp_q4_8b
mkdir -p $D
step $D/calib/meta.json python -m kvx.cli calib --src Qwen/Qwen3-4B --tgt Qwen/Qwen3-8B --n-seq 500 --out $D/calib
step $D/s2l_k8.json     python -m kvx.cli fit --calib $D/calib --k 8 --lam 1000 --n-select 16384 --out $D/s2l_k8.pt
rm -rf $D/calib   # frees ~38 GB for the KV stash

ev() { # out tasks... ; one stash per eval, deleted afterwards (MMLU at n=500 is ~50 GB)
  local out=$1; shift
  step $D/$out python -m kvx.cli eval --low-mem --mapper $D/s2l_k8.pt "$@" --out $D/$out
  rm -rf $D/kvstash
}
# reduced for time (presentation at 9pm): MMLU n=200 (+-3.5 pts), GSM8K n=30
ev eval_mmlu.json  --tasks mmlu  --n 200   --modes target transfer transfer_p16 transfer_shared source
ev eval_gsm8k.json --tasks gsm8k --n-gen 30 --modes target transfer transfer_shared source

echo "== $(date +%T) ALL DONE"
