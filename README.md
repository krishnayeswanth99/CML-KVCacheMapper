# kvx: cross-model KV cache transfer on small models, plus speculative decoding

This reimplements Heo et al., *Cross-Model KV Cache Transfer in LLM Families: A Closed-Form Linear Mapping
for Prefill Reuse* (arXiv 2608.03893) for small Qwen3 pairs, following `proposal.pdf`. It also
extends the method to speculative decoding.

## Method (follows paper Sec. 2–3)
- **Matched KV.** Qwen3 0.6B, 1.7B, 4B and 8B all have 8 KV heads with head dim 128, so every pair qualifies. `calib` re-checks this from the configs.
- **RoPE factoring.** Source keys are stripped of RoPE using the source rotary tables. The map runs in position-free space, and the target RoPE is re-applied afterwards. Values are mapped directly. Qwen3 applies `k_norm` before RoPE, so the stripped keys are the post-norm keys.
- **Layer selection.** A single-source ridge probe gives a head-averaged R² for every (target layer, source layer) pair. For each target layer, the top-k source layers are chosen separately for K and V.
- **Per-head ridge** with λ in standardized units (`--lam`; CLI default 0.01, `run_pair.sh` default 1000 — see TODO.md), using centered closed-form solves in float64. All heads of a target layer share the same features (k selected layers × 8 heads × 128). One `(k·1024 × 1024)` solve per layer therefore gives every per-head `W^{l,h}` at once, as its column blocks. No parameters are shared across heads.
- **Calibration** uses FineWeb-Edu with 500 × 1024 tokens and stride-4 subsampling, so about 128K tokens. The data is stored once as fp16 memmaps in `runs/<tag>/calib`. Both mapping directions (S→L and L→S) are fit from the same dump.

## Speculative decoding extensions (`kvx.cli spec`)
| scenario | strategies compared | what it tests |
|---|---|---|
| **S→L cascade handoff.** The small model already prefilled the prompt; the request escalates to the big model. | `ar_reprefill` (baseline cascade), `sd_reprefill`, `ar_mapped`, `sd_mapped` | The cascade's small model is reused as the draft model, so a mapped handoff needs **zero prefill on either side**. Does a target whose state came from the draft's own KV **accept more drafted tokens**? What is the end-to-end latency? How closely does the output match true-prefill greedy? |
| **L→S mapped draft.** The big model holds the context; a draft must be added, e.g. a new draft model or a mid-conversation switch. | `sd_draft_prefill` vs `sd_draft_mapped` | The draft cache is synthesized from the target's KV. Verification guarantees the **output is identical to target greedy**, so mapper error can only reduce the acceptance rate. This is a lossless use of an approximate mapper. |

Each strategy records total time, TTFT, ms per token, acceptance rate, tokens per step, and agreement with `ar_reprefill`.

**`specsim` (one model resident at a time).** Greedy speculative decoding is fully determined by the teacher-forced agreement between the draft's argmax and the target's greedy trajectory. `specsim` computes that agreement in four single-model phases, replays the γ-draft/verify loop exactly, and projects wall-clock from measured per-step latencies. Sanity check 5 verifies that the simulated step counts equal real `spec_generate` step counts. Use it on small-memory machines; on a GPU, `spec` measures real wall-clock.

## Implementation notes
- **Feature standardization before the Gram.** Qwen3 V has "massive activation" channels and tokens (row norm about 250 vs a median of 30 in layers 13–14 of 0.6B). The raw Gram spans roughly 1e6 to 1e-3, below fp32 accumulation precision. Columns are standardized and the scale is folded back into W. On the identity-mapping test this raised V R² from 0.97 to 0.996.
- **Held-out layer selection.** With tokens ≈ features, in-sample single-source R² goes to 1 for every layer, so selection scores on a held-out 20%.
- **`transfer_p<N>` (extension).** The receiver prefills its own first N tokens (exact under causal attention) and uses mapped KV for the rest. This targets the attention sink and early outlier tokens.
- **`--low-mem` eval.** Never holds both models. Phase 1 runs the small model and stashes its KV to disk; phase 2 runs the big model and the mapper. This is the same serialized handoff a cross-process cascade performs.

## Run
```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
python -m tests.sanity                                         # RoPE, cache, spec-decoding and identity-mapper checks
SMOKE=1 bash scripts/run_pair.sh Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B q06_17b   # laptop (8 GB M2)
bash scripts/run_pair.sh Qwen/Qwen3-0.6B Qwen/Qwen3-4B q06_4b               # cloud GPU (proposal pair 1)
ABLATE=1 bash scripts/run_pair.sh Qwen/Qwen3-1.7B Qwen/Qwen3-8B q17_8b      # proposal pair 2, plus ablations
```
Disk use for the full calibration run is roughly 0.5 GB per layer-model at 128K tokens: about 15 GB for 0.6B and 19 GB for 4B or 8B.

## Layout
- `kvx/common.py`: models, cache access, RoPE
- `kvx/calib.py`: calibration dump
- `kvx/mapper.py`: layer selection, ridge fit, `KVMapper.map`
- `kvx/evaluate.py`: HellaSwag, ARC-C, WikiText-2, KL and top-1 agreement
- `kvx/specdec.py`: greedy speculative decoding and handoff strategies
- `kvx/cli.py`: command-line entry point

## Not yet done
The FastAPI cascade service (proposal step 5), the MLP mapper variant, and Nsight profiling.
