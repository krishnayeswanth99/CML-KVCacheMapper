# 3. Experimental setup

## 3.1 Model pairs

All models are Qwen3 base checkpoints from the HF Hub (`Qwen/Qwen3-*`). Pairs within the family share a tokenizer, which the mapping needs. Every Qwen3 size has 8 KV heads × 128 dims.

| Pair | Size ratio | k | Where | Role in the report |
|---|---|---|---|---|
| 0.6B → 4B | 6.7× | 4 | A100 (PR #1), GCP L4 | Weak-source pair: main pair of the hybrid study |
| 1.7B → 8B | 4.7× | 4 (ablations k=1,2,8) | A100 (PR #1) | Ablations, spec decoding, service |
| 4B → 8B | 2× | 8 | GCP L4 (`--low-mem`) | Strong-source pair: second pair of the hybrid study |
| 0.6B → 1.7B | 2.8× | 2 | Laptop (M2, 8 GB) | Early smoke test only |

## 3.2 Hardware

| Where | GPU | Used for |
|---|---|---|
| NYU HPC | A100 40 GB | PR #1 transfer results and ablations, spec decoding, `bench`; PR #2 service |
| GCP `g2-standard-16` (asia-east1 / us-central1) | NVIDIA L4 24 GB | Investigations A/E/G, the paper's benchmarks, 4B→8B, the whole hybrid study, `hbench` |
| MacBook M2, 8 GB | – (MPS/CPU) | `mini/` step-by-step rebuild, 0.6B→1.7B smoke test |

All runs use bf16 unless marked fp32 (investigation A).

## 3.3 Tasks and protocols

Everything runs in completion mode with no chat template.

| Task | Data / split | Protocol | n | Metric |
|---|---|---|---|---|
| WikiText-2 | `Salesforce/wikitext` raw, test | 50 chunks; perplexity of the continuation given the prefix cache | 51K tokens | PPL, KL to target, top-1 agreement |
| HellaSwag | `Rowan/hellaswag` validation | 0-shot MC, sum log-prob of the continuation | 1000 | acc_norm (length-normalized) |
| ARC-Challenge | `allenai/ai2_arc` test | 0-shot MC | 1000 | acc_norm |
| MMLU | `cais/mmlu` all: test shuffled (seed 0), 5-shot from the subject's dev split (lm-eval format) | Score the letters ' A'..' D' (acc = acc_norm) | 1000 (paper benchmarks), 500 (hybrid, first run), **1500** (hybrid, final) | acc |
| GSM8K | `openai/gsm8k` main: first n test problems; 8 shots = first 8 train problems, `<<…>>` notes removed, each ending "The answer is N." | Greedy CoT, max 256 new tokens, stop at a blank line; exact match on the final number | 100 / **500** | acc |
| WinoGrande | `winogrande_xl` validation | Partial scoring | 1267 | acc |
| HotpotQA | `hotpotqa/hotpot_qa` distractor validation, shuffled (seed 0) | Prompt "Answer the question using the passages below. Answer with a few words only." + 10 passages (~1.5K tokens) + "Question: … Short answer:"; greedy, max 24 new tokens, stop at newline | 500 | EM, F1 (SQuAD-style), contains-gold |

- **Where "the question" starts (`_q` modes):**
  - MMLU: after the last blank line, so the question *and* its four options are exact;
  - GSM8K: after the 8-shot block;
  - HotpotQA: after the passages.
- **Share of prompt tokens computed exactly** (recorded `exact_frac`):

| Mode | MMLU | GSM8K | HotpotQA |
|---|---|---|---|
| `transfer_p16` | 3.3% | 1.4% | 1.2% |
| `transfer_p16_q` | **18.3%** | **7.1%** | **3.1%** |
| `trunc_q` | 15.0% | 5.7% | 1.8% |
| `_f10` / `_f25` | 10% / 25% | – | 10% / 25% |

## 3.4 Metrics

- **Retention** = transfer accuracy / target accuracy (the paper's metric). Always report it next to the **small model alone**: that bar is what decides whether transfer is worth anything.
- **Perplexity gap recovered** = (no-context − x) / (no-context − target). No-context is the big model with no prefix, a stricter baseline than the small model here.
- **HotpotQA.** EM and F1 use SQuAD normalization: lower-case, remove punctuation and articles. "contains" = the gold string appears in the prediction, which rewards long answers. The fully mapped cache produces 8–10-word answers, so report **F1/EM** as primary. A length-controlled "contains" (gold within the first len(gold)+3 words) is in `04_results.md`.
- **Speed.**
  - `bench`: mapping time vs. the big model's prefill, median of 3 after warm-up.
  - `hbench`: hybrid handoff time (map + exact-token prefills) vs. the big model's full prefill, median of 5 after warm-up, batch 1. The small model's prefill is excluded, since in a cascade it has already run.
  - Service: end-to-end escalation TTFT.

## 3.5 Statistics

- **Paired bootstrap 95% CIs.** Every comparison between two modes in the hybrid study resamples questions with replacement, keeping the two modes' outcomes on the same question together. We use 3000–5000 resamples and the percentile interval. This works because the final runs save per-question results:
  - MMLU: `items` string per mode;
  - GSM8K and HotpotQA: `samples` with every prediction.
- **Unpaired noise, for reference:** MC at n=1000 ≈ ±3 pts; MMLU n=1500 ≈ ±2.3; GSM8K n=500 ≈ ±4.
- **Known gap.** In the 4B→8B GSM8K n=500 run, the low-memory merge dropped the `source` per-question rows. The aggregate 0.846 is correct, but no paired CI against source is available. The bug was fixed (`kvx/cli.py`) before the 0.6B→4B run, which has paired source rows.
- **Single runs.** Each setting ran once (one seed; decoding is greedy). Timings have no error bars beyond the median of repeats.
