#!/usr/bin/env bash
# Full pipeline for one small→big pair.
#   bash scripts/run_pair.sh Qwen/Qwen3-0.6B Qwen/Qwen3-4B  q06_4b   # cloud GPU
#   SMOKE=1 bash scripts/run_pair.sh Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B q06_17b   # laptop smoke test
# Env vars: K (source layers per target layer), LAM (ridge λ, standardized units), P (exact prefix tokens
# the receiver computes itself in spec decoding). LAM=1000 beat 0.01 on the 0.6B→1.7B smoke data (TODO.md);
# re-check it per pair with a λ sweep, since the best λ depends on calibration size.
set -euo pipefail
SRC=$1; TGT=$2; TAG=$3
PY=${PY:-python}
K=${K:-4}
LAM=${LAM:-1000}
P=${P:-16}
if [[ "${SMOKE:-0}" == "1" ]]; then
  NSEQ=128; NEVAL=200; NCH=20; NSPEC=10; LENS="512 1024 2048 4096"; NSEL=16384; K=${K_SMOKE:-2}
else
  NSEQ=500; NEVAL=1000; NCH=100; NSPEC=40; LENS="512 1024 2048 4096 8192"; NSEL=16384
fi
D=runs/$TAG; mkdir -p $D

[[ -f $D/calib/meta.json ]] || $PY -m kvx.cli calib --src $SRC --tgt $TGT --n-seq $NSEQ --out $D/calib
$PY -m kvx.cli fit --calib $D/calib --k $K --lam $LAM --n-select $NSEL --out $D/s2l_k$K.pt --reverse $D/l2s_k$K.pt
$PY -m kvx.cli eval --mapper $D/s2l_k$K.pt --n $NEVAL --n-chunks $NCH --out $D/eval_k$K.json
$PY -m kvx.cli spec --mapper $D/s2l_k$K.pt --reverse-mapper $D/l2s_k$K.pt --prompts gsm8k --exact-prefix $P --n $NSPEC --out $D/spec_gsm8k.json
$PY -m kvx.cli spec --mapper $D/s2l_k$K.pt --reverse-mapper $D/l2s_k$K.pt --prompts longdoc --ctx-len 1024 --exact-prefix $P --n $NSPEC --out $D/spec_longdoc.json
$PY -m kvx.cli bench --mapper $D/s2l_k$K.pt --reverse-mapper $D/l2s_k$K.pt --lengths $LENS --out $D/bench.json

# Ablations (proposal step 3/4): calibration size, k, and no-RoPE-stripping
if [[ "${ABLATE:-0}" == "1" ]]; then
  for NF in 8192 32768; do
    $PY -m kvx.cli fit --calib $D/calib --k $K --lam $LAM --n-fit $NF --n-select $NSEL --out $D/s2l_k${K}_n$NF.pt
    $PY -m kvx.cli eval --mapper $D/s2l_k${K}_n$NF.pt --tasks hellaswag wikitext --n $NEVAL --n-chunks $NCH --out $D/eval_k${K}_n$NF.json
  done
  for KK in 1 2 8; do
    $PY -m kvx.cli fit --calib $D/calib --k $KK --lam $LAM --n-select $NSEL --out $D/s2l_k$KK.pt
    $PY -m kvx.cli eval --mapper $D/s2l_k$KK.pt --tasks hellaswag wikitext --n $NEVAL --n-chunks $NCH --out $D/eval_k$KK.json
  done
  $PY -m kvx.cli fit --calib $D/calib --k $K --lam $LAM --no-strip --n-select $NSEL --out $D/s2l_k${K}_norope.pt
  $PY -m kvx.cli eval --mapper $D/s2l_k${K}_norope.pt --tasks hellaswag wikitext --n $NEVAL --n-chunks $NCH --out $D/eval_k${K}_norope.json
fi
