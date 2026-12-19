# 7. Limitations and future work

## 7.1 Limitations (state these in the report)

1. **One model family.** Every pair is Qwen3, sharing a tokenizer and 8 KV heads × 128. We don't know whether the findings carry over to Llama, Gemma or other families.
2. **Small targets and short contexts.**
   - Targets are 4B and 8B.
   - Hybrid-study prompts are at most ~1.5K tokens, while the speed-up only becomes large at ≥2K–4K tokens.
   - Quality and speed are measured at different lengths.
3. **Fixed token-selection rules.** Our exact tokens are chosen by task structure (question, first 16, last F%), not by a learned or adaptive score. RaReCache's learned selection may do better at equal budgets; we haven't compared.
4. **Single runs.** One seed and one run per setting.
   - Accuracy differences carry paired bootstrap CIs.
   - Timings are medians of 3–5 repeats with no error bars.
   - A100 and L4 timings aren't comparable with each other.
5. **Missing paired data.**
   - The 4B→8B GSM8K run lost the source model's per-question rows (bug fixed afterwards), so source comparisons for that cell are unpaired.
   - HotpotQA source predictions were not saved.
6. **Calibration on generic text.** The mapper is fitted on FineWeb-Edu, never on chat-formatted text or task text. RaReCache reports that calibration should match the task, so our transfer numbers may be pessimistic.
7. **Generation from mapped caches.**
   - Token-level agreement with re-prefill is 2–4% (open issue B).
   - Answer *accuracy* holds up much better: 4B→8B GSM8K is 0.768 fully mapped. Report accuracy, not token match.
8. **Service measurements.**
   - Speed only; no answer quality (issue H).
   - Synthetic prompts (README + TODO repeated).
   - One request at a time.
   - The `$/1000 requests` field used inconsistent GPU prices.
9. **Fixed overheads not optimized.**
   - Each exact chunk costs ~60–70 ms; the service handoff costs ~80 ms (issue I).
   - Everything is HF eager mode, with no CUDA graphs or `torch.compile`.
10. **Speculative decoding** is not yet faster than plain decoding (issue D).

## 7.2 Future work, in priority order

1. **Compare with RaReCache at matched budgets on the same tasks.** Run the following on 4B→8B (which fits on an L4), with their MMLU-Redux 0-shot and LongBench-E QA settings, and with paired CIs:
   - question-exact;
   - `trunc_*`;
   - random tokens;
   - their rank-disagreement selection.
   
   The question is whether a cheap structural rule matches a learned selector, and how much of each selector's gain survives the no-context control.
2. **A second model family.** Llama 3.2-1B/3B → 3.1-8B fits on the L4 with `--low-mem`.
3. **Long contexts.** LongBench / RULER subsets at 4K–16K tokens, where the speed-up matters.
4. **Remove the fixed overheads:**
   - cache the exact first-16-token KV once per deployment;
   - run the prefix and suffix chunks in one forward pass;
   - batch all layers' mapping into one matmul;
   - CUDA graphs.
   
   This would move the break-even below 1K tokens.
5. **Find out why the exact sink hurts GSM8K 4B→8B.** Ideas:
   - try `p4` or `p64`;
   - re-scale the mapped KV norms next to the exact sink;
   - check whether the effect grows with the length of the chain of thought.
6. **Task-matched calibration** (add chat-formatted and few-shot text) and the paper's **attention-output cosine diagnostic**.
7. **A better mapper:**
   - k=8 with 2× the calibration data (the linear mapper isn't saturated);
   - only then try the MLP mapper.
8. **Service quality:** GSM8K accuracy through `/generate` with mapped / mapped+exact-question / re-prefill handoffs (issue H), on real prompts.
