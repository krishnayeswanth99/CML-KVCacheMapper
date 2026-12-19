# 2. Method

## 2.1 Cross-model KV mapping (reimplementation of Heo et al., arXiv 2608.03893)

Code: `kvx/mapper.py`, `kvx/calib.py`.

For each target layer *l* and each cache type *c* ∈ {K, V}:

    Ŷ_t^l = [X_s^{l1} ‖ … ‖ X_s^{lk}] W^l + b^l

- **Inputs.** X_s^{li} are the source model's features from *k* selected source layers. All KV heads are flattened, giving 8 KV heads × 128 dims in Qwen3.
- **Shared features, per-head weights.** Every target head uses the same features, so one ridge solve of size (k·F_s × F_t) per layer gives all heads at once. Column block *h* of W^l is the paper's per-head W^{l,h}; no weights are shared across heads.
- **RoPE handling.** Keys are mapped in position-free space. The source RoPE is removed (rotate by −angle) before mapping, and the target's RoPE is re-applied afterwards. When a model is not loaded, its RoPE tables are rebuilt from its config, so the mapper can run without the source model in memory.
- **Fit.** Closed-form ridge regression on standardized features, λ = 1000 in standardized units. This λ is *not* comparable to the paper's λ = 0.01, which is on raw features. With 115K fit tokens, every λ from 1 to 3000 gives R² within ~0.003.
- **Layer selection.** For each target layer, we compute the head-averaged held-out R² of predicting it from each single source layer: the paper's Sec. 2.3 probe, on 16,384 tokens with 20% held out. The top-*k* source layers are kept: k=4 by default, k=8 for 4B→8B.
- **Calibration data.** FineWeb-Edu text packed into 500 sequences of 1024 tokens. Both models run over it, and the RoPE-stripped K/V of every 4th token is dumped. That gives 128K tokens, of which 115,200 are used for fitting and 10% are held out for R².
- **Size.** A k=4 mapper for 0.6B→4B or 1.7B→8B has 302M parameters (bf16 on GPU).
- **Reverse map.** An L→S (big→small) mapper is fitted the same way. It is used for the mapped *draft* in speculative decoding (2.6).

## 2.2 Hybrid prefill: exact tokens on top of the mapped cache

Code: `kvx/evaluate.py` (`Scorer.prefix`, `_split`) and `kvx/mapper.py` (`map_with_exact_prefix`).

Under causal attention, the KV of token *i* depends only on tokens ≤ *i*. This gives two cheap ways for the big model to compute some tokens itself:

- **Exact prefix (`_p<P>`).** The big model prefills the first *P* tokens alone and its KV replaces the mapped KV there. This targets the attention sink and the early "massive activation" tokens, which a linear map extrapolates badly.
- **Exact suffix (`_s<S>`, `_q`, `_f<F>`).** The mapped KV of the last *S* tokens is dropped. The big model then runs those *S* tokens itself, attending to the mapped (+ exact-prefix) cache before them, so their KV is computed with the mapped context. The suffix size can be set three ways:
  - `_s<S>`: a fixed number *S* of tokens;
  - `_q`: the question, meaning everything after the task's context block (the few-shot block for MMLU and GSM8K, the passages for HotpotQA);
  - `_f<F>`: a budget of *F*% of the prompt in total, with the prefix included in the budget.

Modes combine, e.g. `transfer_p16_q` = first 16 tokens + question exact, everything else mapped. `exact_frac` (the share of prompt tokens the big model computed) is recorded for every mode.

| Mode | Big model computes | Mapped |
|---|---|---|
| `target` | everything (upper bound) | – |
| `source` | – (the small model answers alone) | – |
| `transfer` | nothing | everything |
| `transfer_p16` | first 16 tokens | rest |
| `transfer_q` / `transfer_p16_q` | question (+ first 16) | context block |
| `transfer_p16_f10` / `_f25` | first 16 + last 10% / 25% of the prompt | rest |
| `transfer_shared` | few-shot block (as a cached system prompt would be) | the question |

**Sanity check.** `transfer_p16_s99999` makes every token exact. It reproduces `target` exactly on MMLU (0.75 = 0.75) and GSM8K (1.0), with `exact_frac` = 1.0.

## 2.3 No-context controls (`trunc_*`): our key methodological addition

A hybrid mode's gain can come from two sources:
- the **mapped context**;
- the **exact tokens themselves**. On MMLU, for example, the big model reading only the question and options is already strong.

To separate the two, every hybrid budget has a control in which the big model reads **only** the same exact tokens, with no mapped cache before them:
- `trunc_q`: only the question;
- `trunc_f10` / `trunc_f25`: only the last 10% / 25% of the prompt.

*hybrid − trunc* (paired, on the same questions) measures what the mapped cache contributes. As far as we found, none of the related work (see 06) reports this control.

## 2.4 Low-memory evaluation (`--low-mem`)

Code: `kvx/cli.py:cmd_eval`, `kvx/evaluate.py:KVStash`.

The 4B and 8B models (8 + 16 GB in bf16) don't fit together on a 24 GB L4, so evaluation runs in two phases:
1. **Small model only.** It scores the `source` mode and writes its KV caches to an on-disk stash, keyed by context tokens.
2. **Big model and mapper only.** They score every other mode from the stashed caches.

This is also exactly the cross-process handoff a real cascade would do. `hbench` uses the same idea: it measures the small model's prefill first, frees that model, then loads the big one.

## 2.5 Cascade service (PR #2, Sameera)

Code: `service/app.py` (FastAPI).

- The small model answers. When the caller sets `escalate`, the big model takes over by one of two handoffs:
  - **mapped:** `map_with_exact_prefix` with `EXACT_PREFIX = 16`;
  - **re-prefill:** the big model prefills the whole prompt.
- **Logged per request:** `handoff_ms`, `ttft_ms` (whole request: small prefill + handoff + first token) and peak GPU memory.
- **Clients:** `service/bench_client.py` (latency vs. length) and `service/load_test.py` (throughput, 1–8 clients, 30% escalation).

## 2.6 Speculative decoding with mapped caches

Code: `kvx/specdec.py`.

Greedy speculative decoding (γ = 4) with the small model drafting and the big model verifying. Handoff strategies:

| Strategy | What it does |
|---|---|
| `ar_reprefill` | big model prefills the prompt, decodes alone (reference) |
| `ar_mapped` | big model decodes from the mapped cache |
| `sd_reprefill` | speculative decoding, big model's own prefill |
| `sd_mapped` | speculative decoding, the big model's cache is mapped from the small one |
| `sd_draft_prefill` / `sd_draft_mapped` | the reverse direction: the draft's cache comes from its own prefill / from the L→S map of the big model's cache |

`sd_draft_mapped` is lossless by construction: the big model verifies every token, so the output equals plain greedy decoding. The question there is only how much acceptance drops.
