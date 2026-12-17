# kvx final report: hand-over pack

This folder holds the material for the final report, **one Markdown file per section**. Each file has results tables with file paths, the figures, the literature and the open items. The job left is to put it into the required format. You shouldn't need to re-derive anything.

Every number here comes from a JSON file under `runs/`, and the path is given next to each table. `TODO.md` (sections 4–7) is the running lab notebook these files were built from. If the two ever disagree, trust the JSON.

## Files

| File | What it is | State |
|---|---|---|
| `01_abstract_and_intro.md` | Draft abstract, motivation, contributions | Draft prose, ready to edit |
| `02_method.md` | Mapper, exact tokens and hybrid modes, no-context controls, low-memory eval, cascade service, speculative decoding | Complete |
| `03_experimental_setup.md` | Models, pairs, data, tasks, metrics, hardware, statistics | Complete |
| `04_results.md` | All results tables with file paths (core transfer, hybrid study, timing, service, spec decoding) | Complete |
| `05_discussion.md` | The findings and how to frame them | Draft prose |
| `06_related_work.md` | Literature, how we differ, what to verify before citing | Needs a final citation check (marked ⚠) |
| `07_limitations_and_future_work.md` | Limitations and next experiments | Complete |
| `08_reproducibility.md` | Commands, scripts, cloud setup, costs | Complete |
| `figures/` | 3 PNGs plus `make_figures.py`, which regenerates them from `runs/` | Complete |

## The story in one paragraph

A linear map (Heo et al., arXiv 2608.03893) turns a small Qwen3 model's KV cache into a big one's, 6–12× faster than the big model's own prefill at 2K–8K tokens. The fully mapped cache loses a lot of accuracy, especially from a weak source: 0.6B→4B GSM8K drops to 3%. **Letting the big model compute a small set of tokens itself (the question) on top of the mapped context recovers most of it.** On MMLU this reaches the big model's own accuracy for both pairs, with 18% of tokens exact. On GSM8K 0.6B→4B it scores 0.79 against 0.85 for the big model, with 7% exact. Our main contribution is a **control that related work does not run**: we give the big model the same exact tokens *without* the mapped context. That separates what the mapped cache carries from what the recomputed tokens carry.
- **Worked-example format transfers even from 0.6B:** GSM8K +23 points over question-only.
- **Passage facts transfer only from a strong source:** HotpotQA F1 +40 points from 4B, +0.5 (not significant) from 0.6B.
- **On MMLU the question alone does most of the work:** the mapped context adds only +2 to +3 points.

The handoff keeps a 4–6× time-to-first-token (TTFT) speed-up at 2K–8K tokens with 16 exact tokens, and 2.6–5× with the last 64 tokens exact. One negative result: computing the first 16 tokens exactly (the "attention sink") depends on the task. It helps on HotpotQA and hurts on GSM8K 4B→8B by −5.4 points.

## ⚠ Before writing, read these

1. **Concurrent work overlaps heavily.** RaReCache (arXiv 2610.11358, Oct 2026) maps Qwen3 0.6B/1.7B/4B→14B and recomputes 20–50% of tokens, picked by a learned "rank disagreement" score. "Hybrid recompute on a mapped cache" is therefore *not* new, and the report must say so. What is ours:
   - the no-context control;
   - the format-vs-facts result about source strength;
   - question-as-the-exact-tokens as a cheap baseline;
   - the negative result on the exact first 16 tokens;
   - the deployed cascade service.
   See `06_related_work.md`.
2. **Don't say "~7% exact tokens" for MMLU.** It's 18.3%, because MMLU questions and answer options are long next to the 5-shot block. It's 7.1% on GSM8K and 3.1% on HotpotQA. (An earlier summary said 7% for everything; it's fixed in TODO.md.)
3. **Don't compare our MMLU exact-token budget directly with RaReCache's.** Their MMLU-Redux is 0-shot, so there the question *is* the whole prompt.
4. **Paper numbers marked † or ⚠ come from summaries** of the papers, not the PDFs. Check them before quoting.

## State of the infrastructure

- The GCP VM is **destroyed**. The bucket `gs://kvx-artifacts-cml-hw1` (project `cml-hw1`) is kept. It holds every result JSON plus the fitted mapper `.pt` files, so reruns skip calibration.
- About $230 of the GCP welcome credit is left, expiring **Dec 22, 2026**. That's an estimate; check Billing → Credits.
- All code and results are on branch **`hybrid-kv`** (not merged into `main` yet). This report folder will be committed there too.

## Who did what (for the contributions section; edit as needed)

- **Krishna:**
  - core `kvx` library (calibration, mapper, eval, spec decoding);
  - `mini/` step-by-step rebuild;
  - GCP runs: investigations A, E and G, the paper's benchmarks, 4B→8B, the hybrid study, hbench.
- **Sameera:**
  - A100 HPC runs for both pairs and the ablations (PR #1);
  - the FastAPI cascade service, its latency and load tests (PR #2).
