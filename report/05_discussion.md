# 5. Discussion: findings and framing

These are suggested framings, each tied to the numbers in `04_results.md`. Findings 1–4 carry the report.

## Finding 1: an exact question on top of the mapped context recovers the big model's accuracy

- **MMLU** (n=1500): `transfer_p16_q` matches target for both pairs.
  - 0.6B→4B: 0.687 vs 0.689.
  - 4B→8B: 0.740 vs 0.745.
  - This uses 18% exact tokens. The fully mapped cache is far below (0.413 / 0.672 with p16).
- **GSM8K** (n=500), with 7% exact tokens:
  - 0.6B→4B goes from 0.03 fully mapped to **0.792** (target 0.846, small model alone 0.484).
  - For 4B→8B the hybrid does *not* help (0.712 vs 0.768 fully mapped); see finding 4.
- **Why it works:** under causal attention, the question tokens are the ones every answer token attends to most directly. When the big model computes them itself, its own representation of "what is being asked" is exact. The mapped context only has to supply background.

## Finding 2: the no-context control shows how much of that is the mapped context

The `trunc_*` control gives the big model the same exact tokens with no mapped cache before them (figure 2).

- **MMLU:** the question alone already reaches 0.655 / 0.718. The mapped 5-shot block adds a small but real **+3.2 [+1.5, +5.0]** and **+2.2 [+0.5, +3.9]** points. Most of finding 1 on MMLU is therefore the question itself. Any paper that reports hybrid-recompute gains on MMLU-style tasks without this control overstates what the mapped cache contributes.
- **GSM8K:** the mapped 8-shot block adds **+23.2** (0.6B) and **+21.4** (4B) points over question-only. It does real work.
- **HotpotQA:** this depends on the source model; see finding 3.

## Finding 3: what the mapped cache carries depends on the source model (format vs. facts)

| | Format / demonstrations (GSM8K 8-shot) | Facts in passages (HotpotQA F1) |
|---|---|---|
| 0.6B source | **+23.2** [+18.8, +27.8] | +0.5 [−1.4, +2.7]: nothing |
| 4B source | **+21.4** [+16.6, +26.0] | **+40.0** [+35.7, +44.2] |

- **Format transfers from any source.** The style of the worked examples ("…The answer is N.") and the step-by-step layout get through even from a 0.6B model: the hybrid beats the 0.6B model alone by +30.8 points.
- **Facts transfer only from a strong source.** The 0.6B model's representations of the passages carry almost none of the answer. Even with 25% of the prompt exact, the mapped passages add only +3.5 F1, and the hybrid stays 27 F1 below target.
- **The same pattern in the earlier results:** from 0.6B, mapped-cache accuracy tracks the small model's own accuracy (MMLU transfer 0.415 vs. source 0.468). In short, the mapped cache passes on the small model's *understanding*, plus whatever format it saw.
- **For 4B→8B**, the hybrid reaches 0.574 F1 against 0.410 for the 4B model alone and 0.664 for target. That's a large share of the context's value at 3% exact tokens.

## Finding 4: the exact-sink prefix is task-dependent (negative result)

Computing the first 16 tokens exactly:

| Task (4B→8B) | Effect |
|---|---|
| HotpotQA | **+20.7 F1** [+17.3, +24.2]; mostly fixes rambling (answers go from 8.0 to 2.2 words) |
| MMLU | neutral |
| GSM8K | **−5.4** [−8.6, −2.4] vs. fully mapped (0.714 vs 0.768); adding the exact question on top doesn't recover it (0.712) |

For 0.6B→4B it does little on its own. On ARC-C and HellaSwag (0-shot, short prompts) it helps: ARC-C rises from 0.335 to 0.424.

**Possible cause (untested):** the big model's own sink KV next to mapped KV creates a distribution mismatch, which matters over long chains of thought. **Recommendation:** make the question exact, not the prefix, and don't present the sink trick as general. This is worth stating in the report because related work (and our own earlier runs) tended to treat exact prefixes as an attention-sink fix.

## Finding 5: what the hybrid costs in time

From `hbench` (L4) and figure 1:
- Mapping alone is 7.8–9.0× faster than the big model's prefill at 1K–8K tokens.
- Every extra exact chunk adds a fixed ~60–70 ms (one forward pass in HF eager mode). With 16 exact first tokens the speed-up is 4.4× at 2K and 6.4–7.0× at 8K. With the last 64 tokens exact as well it is 2.6–2.7× at 2K and ~5× at 8K. Fixed 10% / 25% budgets cap at ~3× / ~2×.
- **Below ~1K tokens** a hybrid handoff is barely faster than, or slower than, re-reading the prompt.
- **Conclusion:** the hybrid pays off for long prompts (≥2K tokens) with a short exact suffix. The question-exact mode is exactly that shape.

## Finding 6: source model size decides plain transfer (reproduces Heo et al.)

- **0.6B→4B** retention: MMLU 60%, GSM8K 1%, WinoGrande 84%. This is the paper's "failed pair" range, and below the small model alone.
- **4B→8B** (k=8, R² 0.80 / 0.67): MMLU 90%, GSM8K 86%, in the paper's good-pair range.
- **Both of the following hold:**
  - the mapper R² improves with the bigger source;
  - the information available in the small model's own representations sets a ceiling on what any map can transfer.

## Finding 7: systems

- **The deployed cascade's mapped handoff beats re-prefill from ~1–2K tokens**, reaching 3.5× (4B) and 5.1× (8B) faster escalation TTFT at 8K. A fixed ~80 ms cost per handoff makes it slower below 1K.
- **The cascade gives +24–30% throughput** over sending everything to the big model, but that gain comes from the small model, not the mapped handoff.
- **Speculative decoding:**
  - The L→S mapped draft is lossless, as intended, and lowers acceptance by 7–17 pts.
  - Speculative decoding is not yet faster than plain greedy decoding (HF per-step overhead).

## Suggested one-line takeaway

> A mapped KV cache carries the small model's understanding of the context plus its format; letting the big model compute the question itself recovers its own accuracy wherever that understanding suffices. A no-context control is needed to tell the two apart.
