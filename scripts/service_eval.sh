#!/bin/bash
#SBATCH --job-name=kvx-svc
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=kvx_svc_%j.log
#
# Starts the cascade service, runs the latency benchmark and the load tests against it, then stops it.
#
# Slurm (add your account/partition flags):
#   sbatch --account=ACCOUNT --partition=PARTITION --gres=gpu:a100:1 scripts/service_eval.sh q06_4b
# Any machine with a GPU (for example a GCP VM): bash scripts/service_eval.sh q06_4b
#
# Argument: the run tag (q06_4b or q17_8b). Env vars: WORK_DIR (default $SCRATCH/kvx-work),
# PRICE_PER_HOUR ($/hour of the GPU, for the cost estimate), PORT (default 8000).
#
# Run it from anywhere; it copies nothing into your repo except runs/service_<tag>/ results.

set -euo pipefail
TAG=${1:?give a run tag, q06_4b or q17_8b}
case $TAG in
  q06_4b) SRC=Qwen/Qwen3-0.6B; TGT=Qwen/Qwen3-4B ;;
  q17_8b) SRC=Qwen/Qwen3-1.7B; TGT=Qwen/Qwen3-8B ;;
  *) echo "unknown tag $TAG"; exit 1 ;;
esac
WORK=${WORK_DIR:-${SCRATCH:-$HOME}/kvx-work}
PORT=${PORT:-8000}
export HF_HOME=$WORK/hf
source "$WORK/venv/bin/activate"
cd "$WORK/repo"
[ -f service/app.py ] || { echo "service/ folder is missing from $WORK/repo; copy it there"; exit 1; }
pip install -q -r service/requirements.txt

OUT=runs/service_$TAG
mkdir -p "$OUT"
export SRC_MODEL=$SRC TGT_MODEL=$TGT MAPPER_PATH=runs/$TAG/s2l_k4.pt EXACT_PREFIX=${EXACT_PREFIX:-16}
nvidia-smi --query-gpu=name,memory.total --format=csv

uvicorn service.app:app --host 127.0.0.1 --port "$PORT" > "$OUT/server.log" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null || true' EXIT

echo "waiting for the service (loading models)..."
for i in $(seq 1 120); do
  curl -sf "http://127.0.0.1:$PORT/health" > /dev/null && break
  kill -0 $SERVER 2>/dev/null || { echo "server died:"; tail -30 "$OUT/server.log"; exit 1; }
  sleep 5
done
curl -sf "http://127.0.0.1:$PORT/health" || { echo "service did not start in 10 minutes"; tail -30 "$OUT/server.log"; exit 1; }
URL=http://127.0.0.1:$PORT

python -m service.bench_client --url $URL --tokenizer "$TGT" --out "$OUT/latency.json"
for H in mapped reprefill; do
  python -m service.load_test --url $URL --tokenizer "$TGT" --handoff $H \
    --price-per-hour "${PRICE_PER_HOUR:-0}" --out "$OUT/load_$H.json"
done
# baseline without a cascade: every request goes to the big model by re-prefill
python -m service.load_test --url $URL --tokenizer "$TGT" --handoff reprefill --all-big \
  --price-per-hour "${PRICE_PER_HOUR:-0}" --out "$OUT/load_all_big.json"

tar czf "$WORK/service_results_$TAG.tgz" "$OUT"
echo "results: $WORK/service_results_$TAG.tgz"
