#!/bin/bash
#SBATCH --job-name=kvx
#SBATCH --gres=gpu:1            # your cluster may need e.g. gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=kvx_%j.log
#
# Usage:  sbatch kvx_job.sh <part 1-5>
#   1  setup, sanity checks, pair 1 calibration + lambda sweep
#   2  pair 1 fit, eval, spec, bench
#   3  pair 2 calibration + lambda sweep
#   4  pair 2 fit, eval, spec, bench
#   5  pair 2 ablations        (sbatch --time=06:00:00 kvx_job.sh 5)
# If a job fails or times out, submit the same part again: finished steps are skipped.

set -euo pipefail
PART=${1:?give a part number from 1 to 5}

# Needs about 150 GB. Must be storage that is NOT wiped between jobs.
WORK=${WORK_DIR:-${SCRATCH:-$HOME}/kvx-work}
REPO=$WORK/repo
export HF_HOME=$WORK/hf
mkdir -p "$WORK"

# Uncomment and edit if your cluster loads Python through modules (needs 3.10 or newer):
# module load python/3.11

setup() {
  [ -f "$WORK/.setup_done" ] && return 0
  python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else "Python 3.10+ needed")'
  [ -d "$REPO/.git" ] || GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/krishnayeswanth99/CML-KVCacheMapper.git "$REPO"
  python3 -m venv "$WORK/venv"
  "$WORK/venv/bin/pip" install --upgrade pip
  "$WORK/venv/bin/pip" install torch --index-url https://download.pytorch.org/whl/cu128
  "$WORK/venv/bin/pip" install -r "$REPO/requirements.txt"
  touch "$WORK/.setup_done"
}

# step <output file> <command...>: skip if the output already exists
step() {
  local out=$1
  shift
  if [ -f "$out" ]; then echo "skip: $out"; else echo "== making $out"; "$@"; fi
}

calib_and_sweep() { # src tgt tag
  local d=runs/$3
  mkdir -p "$d"
  step "$d/calib/meta.json" python -m kvx.cli calib --src "$1" --tgt "$2" --n-seq 500 --out "$d/calib"
  for L in 1 10 100 1000 3000; do
    step "$d/s2l_k4_lam$L.json" python -m kvx.cli fit --calib "$d/calib" --k 4 --lam "$L" --out "$d/s2l_k4_lam$L.pt"
    rm -f "$d/s2l_k4_lam$L.pt"
  done
  # Best V among the values whose K is within 0.02 of the best K.
  python - "$d" <<'PY'
import json, sys
d = sys.argv[1]
lams = [1, 10, 100, 1000, 3000]
r = {l: json.load(open(f"{d}/s2l_k4_lam{l}.json")) for l in lams}
best_k = max(x["holdout_r2_k"] for x in r.values())
pick = max((l for l in lams if r[l]["holdout_r2_k"] >= best_k - 0.02), key=lambda l: r[l]["holdout_r2_v"])
with open(f"{d}/lambda_sweep.txt", "w") as f:
    for l in lams:
        f.write(f"lam={l} K={r[l]['holdout_r2_k']:.4f} V={r[l]['holdout_r2_v']:.4f}\n")
    f.write(f"picked={pick}\n")
    if pick in (lams[0], lams[-1]):
        f.write("NOTE: picked value is at the edge of the sweep; try a value beyond it.\n")
open(f"{d}/lambda.txt", "w").write(str(pick))
print(open(f"{d}/lambda_sweep.txt").read())
PY
}

# Same settings as the full (non-SMOKE) run in scripts/run_pair.sh
full_run() { # tag
  local d=runs/$1
  local lam
  lam=$(cat "$d/lambda.txt")
  local maps=(--mapper "$d/s2l_k4.pt" --reverse-mapper "$d/l2s_k4.pt")
  step "$d/l2s_k4.json" python -m kvx.cli fit --calib "$d/calib" --k 4 --lam "$lam" --n-select 16384 --out "$d/s2l_k4.pt" --reverse "$d/l2s_k4.pt"
  step "$d/eval_k4.json" python -m kvx.cli eval --mapper "$d/s2l_k4.pt" --n 1000 --n-chunks 100 --out "$d/eval_k4.json"
  step "$d/spec_gsm8k.json" python -m kvx.cli spec "${maps[@]}" --prompts gsm8k --exact-prefix 16 --n 40 --out "$d/spec_gsm8k.json"
  step "$d/spec_longdoc.json" python -m kvx.cli spec "${maps[@]}" --prompts longdoc --ctx-len 1024 --exact-prefix 16 --n 40 --out "$d/spec_longdoc.json"
  step "$d/bench.json" python -m kvx.cli bench "${maps[@]}" --lengths 512 1024 2048 4096 8192 --out "$d/bench.json"
}

ablation() { # tag name evalname fit-args...
  local d=runs/$1 name=$2 ev=$3
  shift 3
  step "$d/$name.json" python -m kvx.cli fit --calib "$d/calib" --lam "$(cat "$d/lambda.txt")" --n-select 16384 --out "$d/$name.pt" "$@"
  step "$d/$ev.json" python -m kvx.cli eval --mapper "$d/$name.pt" --tasks hellaswag wikitext --n 1000 --n-chunks 100 --out "$d/$ev.json"
}

pack() {
  tar czf "$WORK/results_part$PART.tgz" -C "$REPO" \
    --exclude=calib --exclude=kvstash --exclude=q06_17b \
    --exclude='*_lam*.pt' --exclude='*_n*.pt' --exclude='*_norope.pt' runs
  echo "results: $WORK/results_part$PART.tgz"
}

setup
cd "$REPO"
source "$WORK/venv/bin/activate"
nvidia-smi
python -c 'import torch, sys; sys.exit(0 if torch.cuda.is_available() else "no GPU visible to PyTorch")'
trap pack EXIT

case $PART in
  1) step "$WORK/.sanity_done" bash -c "python -m tests.sanity && touch '$WORK/.sanity_done'"
     calib_and_sweep Qwen/Qwen3-0.6B Qwen/Qwen3-4B q06_4b ;;
  2) full_run q06_4b ;;
  3) calib_and_sweep Qwen/Qwen3-1.7B Qwen/Qwen3-8B q17_8b ;;
  4) full_run q17_8b ;;
  5) for NF in 8192 32768; do
       ablation q17_8b "s2l_k4_n$NF" "eval_k4_n$NF" --k 4 --n-fit "$NF"
     done
     for KK in 1 2 8; do
       ablation q17_8b "s2l_k$KK" "eval_k$KK" --k "$KK"
     done
     ablation q17_8b s2l_k4_norope eval_k4_norope --k 4 --no-strip ;;
  *) echo "part must be 1 to 5"; exit 1 ;;
esac
