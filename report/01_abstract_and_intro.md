# 1. Abstract and introduction (draft)

## Draft abstract

In a small→large model cascade, escalating a request to the big model usually means the big model re-reads the whole prompt. Cross-model KV cache transfer avoids that: a closed-form linear map turns the small model's KV cache into the big model's, 6–12× faster than the big model's own prefill at 2K–8K tokens.

We reproduce this mapping for Qwen3 pairs (0.6B→4B, 1.7B→8B, 4B→8B) and confirm the earlier finding that retention depends strongly on the source model: 0.6B→4B keeps 60% of MMLU accuracy and 1% of GSM8K, while 4B→8B keeps 86–90% (GSM8K n=500, MMLU n=500).

We then study **hybrid prefill**, where the big model computes a few tokens itself on top of the mapped cache. We add a control that related work omits: the same exact tokens with *no* mapped context. Results:
- Computing the question exactly reaches the big model's own MMLU accuracy for both pairs (18% of tokens exact).
- It lifts 0.6B→4B GSM8K from 3% to 79%, against 85% for the big model (7% of tokens exact).
- The control shows **what the mapped cache actually carries**:
  - worked-example format transfers even from a 0.6B source (+23 points over the question alone on GSM8K);
  - passage facts transfer only from a strong source (HotpotQA F1 +40 points from 4B, +0.5 from 0.6B);
  - on MMLU the question alone does most of the work.
- Computing the first tokens exactly (the "attention sink") depends on the task: it helps on HotpotQA and hurts on GSM8K.

The hybrid handoff keeps a 4–6× TTFT speed-up at 2K–8K tokens. We also deploy the mapped handoff in a FastAPI cascade service, where it gives 3.5–5.1× faster escalation TTFT at 8K tokens.

## Motivation

- **Cascades** answer easy requests with a small model and escalate hard ones to a big model. Escalation is expensive: the big model must prefill the whole prompt again, so TTFT grows with context length (A100: 4B 489 ms, 8B 743 ms at 8K; L4: 4B 2.0 s, 8B 3.1 s at 8K).
- **KV mapping** reuses the work the small model already did. The mapped cache has a different numeric distribution from the big model's own cache, so accuracy drops, and the drop depends heavily on the pair.
- **Open questions:**
  - Which prompt tokens must the big model compute itself to recover accuracy?
  - Does the mapped context then contribute anything, or do the recomputed tokens do all the work?
  - What does the speed-up look like once those recomputed tokens are paid for?

## Contributions (suggested list; trim to what the report needs)

1. **Reproduction** of closed-form cross-model KV mapping (Heo et al.) on three Qwen3 pairs:
   - R² matches the paper (K 0.70–0.80, V 0.55–0.67);
   - mapping-only speed-ups of 3.4–11.9× (A100) and 5.3–9.0× (L4);
   - the same "source size decides retention" pattern.
2. **Hybrid exact/mapped prefill with no-context controls.** We pair every hybrid mode with a `trunc_*` baseline: the big model reads only those exact tokens. Every difference has a paired bootstrap 95% CI (MMLU n=1500, GSM8K n=500, HotpotQA n=500). As far as we found, concurrent work (RaReCache) has no such control.
3. **What a mapped cache carries depends on the source model:** format and demonstrations transfer from any source, facts only from a strong one.
4. **A negative result:** the exact first-16-token prefix ("attention sink") is task-dependent. It is not a universal fix.
5. **Cost of hybrid handoffs** (`hbench`): TTFT for each hybrid mode against the big model's full prefill, 512–8K tokens. Each extra exact chunk costs a fixed ~60–70 ms.
6. **Systems:**
   - a deployed FastAPI cascade with mapped handoff (escalation TTFT 3.5×/5.1× faster at 8K tokens);
   - speculative decoding with a mapped draft cache;
   - a low-memory evaluation mode that runs the two models in separate phases, so 4B+8B fits on a 24 GB GPU.
