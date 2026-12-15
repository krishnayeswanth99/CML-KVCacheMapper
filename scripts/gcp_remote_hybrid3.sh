#!/usr/bin/env bash
# Runs ON the GCP L4 VM: hybrid KV transfer, third part (GSM8K, after gcp_remote_hybrid2.sh).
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

# ---------------------------------------------------------------------------------------------
# Angle A: hybrid KV transfer. Which prompt tokens must the big model compute itself?
# Modes (see kvx/evaluate.py): all mapped; exact sink (p16); exact question (q); budgets (f10, f25);
# and trunc_q, the big model reading only the question with no context (same budget, no mapping).
# Mappers and every finished result are copied to gs://$BUCKET, so nothing is lost with the VM and a
# later VM skips calibration + fit.
BUCKET=${BUCKET:-kvx-artifacts-cml-hw1}
step() { local out=$1; shift; if [ -f "$out" ]; then echo "skip: $out"; else echo "== $(date +%T) making $out"; "$@"; fi; }
save() { gcloud storage cp "$@" "gs://$BUCKET/$(dirname "$1")/" --quiet || echo "WARN: upload failed: $*"; }

mapper() { # src tgt dir k : fetch the mapper from the bucket, or calibrate + fit + upload it
  local src=$1 tgt=$2 d=$3 k=$4
  mkdir -p "$d"
  [ -f "$d/s2l_k$k.pt" ] || gcloud storage cp "gs://$BUCKET/$d/s2l_k$k.pt" "gs://$BUCKET/$d/s2l_k$k.json" "$d/" 2>/dev/null || true
  if [ ! -f "$d/s2l_k$k.pt" ]; then
    step "$d/calib/meta.json" python -m kvx.cli calib --src "$src" --tgt "$tgt" --n-seq 500 --out "$d/calib"
    python -m kvx.cli fit --calib "$d/calib" --k "$k" --lam 1000 --n-select 16384 --out "$d/s2l_k$k.pt"
    save "$d/s2l_k$k.pt" "$d/s2l_k$k.json"
  fi
  rm -rf "$d/calib"   # ~35-40 GB each; the stash needs the room
}

ev() { # dir out args... ; low-mem eval (one model resident at a time), stash deleted afterwards
  local d=$1 out=$2; shift 2
  step "$d/$out" python -m kvx.cli eval --low-mem "$@" --out "$d/$out"
  rm -rf "$d/kvstash"
  [ -f "$d/$out" ] && save "$d/$out"
}

A=runs/gcp_hyb_q06_4b; B=runs/gcp_hyb_q4_8b
mapper Qwen/Qwen3-0.6B Qwen/Qwen3-4B $A 4
mapper Qwen/Qwen3-4B   Qwen/Qwen3-8B $B 8

# Third wrapper: GSM8K after gcp_remote_hybrid2.sh is done (one GPU, one eval at a time).
# Reported as "does the hybrid remove the damage of mapping", since the question alone already
# scores near target here (HotpotQA is the test of whether the mapped context adds information).
while pgrep -f "gcp_remote_hybrid2.sh" > /dev/null; do sleep 60; done
GEN="target source transfer transfer_p16_q trunc_q"
ev $A eval_gsm8k.json --mapper $A/s2l_k4.pt --tasks gsm8k --n-gen 100 --modes $GEN
ev $B eval_gsm8k.json --mapper $B/s2l_k8.pt --tasks gsm8k --n-gen 100 --modes $GEN

echo "== $(date +%T) ALL DONE"
