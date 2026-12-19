# 6. Related work

⚠ **Verify before citing.** These entries come from a web search on 2026-12-16. Paper numbers come from abstracts or model-extracted summaries, not the PDFs, so check every number you quote, and fill in full author lists from arXiv. Entries marked "(not opened)" were seen only in search results.

## 6.1 The base method

**Heo et al., "Cross-Model KV Cache Transfer in LLM Families: A Closed-Form Linear Mapping for Prefill Reuse," arXiv 2608.03893.** https://arxiv.org/pdf/2608.03893
- Per-head ridge regression from the small model's RoPE-stripped KV to the large model's, with top-k source-layer selection. Within-family only.
- Reports that four pairs keep 73–98% of standalone accuracy on five benchmarks (small→large), with lower prefill latency than re-prefilling.
- **Relation to us:** we reimplement this mapper (`kvx/mapper.py`). Our R² and speed-ups match its trends (section 4.4). We add exact tokens, hybrid modes, controls, a deployed cascade and spec decoding.
- **From its appendix** (per our earlier summary, ⚠ verify):
  - GSM8K is its weakest task: 69% retention for 8B→32B, 18% for 8B→70B, and 2–3% for failed pairs.
  - Calibration R² predicts retention poorly (r = −0.20), while attention-output cosine predicts it better (r = +0.57).
  - An MLP mapper helped only the failed pairs.

## 6.2 Closest concurrent work: selective recomputation on a mapped cache

**RaReCache (Sarkar et al.), "Bridging the Gap in Cross-Model KV Cache Reuse via Rank disagreement-based Selective Recomputation," arXiv 2610.11358 (Oct 2026).** https://arxiv.org/html/2610.11358v1

This is the closest paper to our hybrid study, and the report must discuss it.

- **Setup:**
  - Qwen3-0.6B / 1.7B / 4B → Qwen3-14B, plus Llama 3.2-3B → 3.1-8B and 3.1-8B → 3.3-70B (GSM8K only).
  - Benchmarks: GSM8K (n=1319), MMLU-Redux (0-shot, n=5700), ARC-C, ARC-E, LongBench-E QA 0–4K (which includes HotpotQA).
- **Method:** recompute a budget ρ of token positions in the target. Positions are chosen by "rank disagreement": how much of a token's mapped KV energy falls outside the calibration subspace.
- **Baselines (per the summary, ⚠):**
  - random tokens (30% recompute closes 42% of the gap on GSM8K);
  - CacheBlend-style ℓ2 error (no better than random);
  - attention-based selection (below random);
  - DroidSpeak-style layer recompute.
- **Headline numbers:**
  - 0.6B→14B, ρ=0.3: 94.8% of the 14B's GSM8K accuracy (71.6% → 90.2%).
  - ρ=0.5: matches the 14B on GSM8K; 92.4% on MMLU-Redux, 90.7% on LongBench-E.
  - Up to 3.04× prefill speed-up, and 5.0× lower median TTFT at target saturation with ρ=0.3.
- **Its limitations:**
  - calibration must match the task;
  - source and target must share a tokenizer;
  - reverse direction doesn't help;
  - single-GPU eager-mode latency.

**How we differ.** Be explicit in the report:

| | RaReCache | Ours |
|---|---|---|
| Recompute selection | learned score (rank disagreement); random/ℓ2/attention/layer baselines | **task structure**: question, first tokens, last F% |
| **No-context control** (target sees only the recomputed tokens) | **absent** (per the summary) | **`trunc_*` for every budget, paired CIs** |
| Question-only recompute | not evaluated | evaluated: reaches target on MMLU at 18% |
| First-N / last-N recompute | not evaluated | evaluated (sink prefix task-dependent; tail budgets) |
| Format vs. facts / source strength | "source size dominates" without recompute; doesn't separate format from facts | GSM8K vs. HotpotQA show format transfers from 0.6B and facts don't |
| Pairs | 0.6/1.7/4B → 14B, Llama | 0.6B → 4B, 1.7B → 8B, 4B → 8B |
| Deployed cascade | no | FastAPI service, escalation TTFT |

- **Fair statement:** RaReCache has the stronger *method* (learned selection, larger targets, more pairs). Our contribution is *analysis*: controls showing how much of a recompute gain comes from the mapped context, and on which kinds of content.
- **Don't claim** that our 18% beats their 30–50% budgets. Their MMLU-Redux is 0-shot, so the question *is* the prompt; the settings differ.
- **Strongest follow-up:** run their selector against question-exact and `trunc_*` at matched budgets on the same tasks (section 07).

## 6.3 Other cross-model KV sharing

| Work | What | Difference from ours |
|---|---|---|
| **DroidSpeak** (Liu et al., arXiv 2411.02820; NSDI '26). https://arxiv.org/abs/2411.02820 | KV reuse between fine-tunes of the *same base model*; recomputes the ~10% of *layers* most sensitive to the difference; up to ~3× throughput, 2.6–3.1× faster prefill (abstract, ⚠ versions differ) | Same size and architecture; recomputes layers, not tokens |
| **Cache-to-Cache (C2C)**, arXiv 2510.03215. https://arxiv.org/html/2510.03215v1 | Trained neural "fuser" projects and fuses one model's KV into another's; works across families and sizes | Needs training; it's for semantic communication between models, not prefill reuse |
| **KVComm**, arXiv 2510.03346. https://arxiv.org/pdf/2510.03346 | Selective sharing of KV from chosen *layers* between LLMs | Layer selection, not token recompute |
| **CacheBridge**, arXiv 2609.00891 (not opened). https://arxiv.org/pdf/2609.00891 | Cross-model KV transfer for multi-model serving | Check before citing |
| **CacheLink**, arXiv 2610.15509 (not opened). https://arxiv.org/pdf/2610.15509 | "Functional KV transport for zero-prefill cross-model context handoff" | Check before citing |
| **BridgeKV**, arXiv 2611.11761 (not opened). https://arxiv.org/abs/2611.11761 | The opposite direction: big-model prefill, small-model decode via KV translation | Opposite direction |
| **Translating KV caches between hybrid-attention LMs** (Kvedaras & Rasymas), arXiv 2611.12062. https://arxiv.org/abs/2611.12062 | KV translation for MLA / linear-attention / sparse-indexer models; a **tail re-prefill** baseline (re-prefill the last f of the prompt natively; f=5% helps CoQA F1 0.526 → 0.657 vs. native 0.726, ⚠ from summary) | Different architectures. Their tail re-prefill is our `_f` / `_s` mode, so cite it as prior use of a native tail |
| **vllm-cross-model-kv** (GitHub, alesha-pro). https://github.com/alesha-pro/vllm-cross-model-kv | Independent vLLM implementation of Heo et al., Qwen3 0.6B→1.7B, last 16 tokens recomputed | Engineering reference |

## 6.4 Same-model KV reuse with selective recomputation

- **CacheBlend** (Yao et al., EuroSys 2025): when combining separately cached RAG chunks, it recomputes a small share of tokens (~15%) with the highest KV deviation. This is the same-model analogue of hybrid recompute. ⚠ Add the full citation.
- **CacheClip**, arXiv 2606.13361 (not opened): small auxiliary models guide which tokens to recompute when reusing KV. ⚠
- Position-independent caching (EPIC, LegoLink, APE and others): recompute the first tokens of each reused chunk. This is related to our exact prefix. ⚠ Cite only if needed.

## 6.5 Background

- **Attention sinks** (Xiao et al., StreamingLLM, ICLR 2024): the first tokens get disproportionate attention. This motivates the exact prefix (`_p16`). Our finding 4 shows that fixing the sink is not always beneficial with mapped caches.
- **Speculative decoding** (Leviathan et al., ICML 2023; Chen et al., 2023): greedy draft-and-verify reproduces the target's output exactly. It's the basis for our spec-decoding strategies (2.6).
- **LLM cascades / routing** (e.g. FrugalGPT, Chen et al., 2023): small-to-large escalation, the deployment setting for our service. ⚠ Add the citation the report's style needs.
- **KV mapping and R² vs. downstream quality:** Heo et al. find attention-output cosine predicts retention better than R². We did not run this diagnostic (section 07).
