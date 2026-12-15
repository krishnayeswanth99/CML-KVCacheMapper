"""Quality evaluation of a mapped cache.

Every multiple-choice condition goes through the same path. A prefix cache for ctx[:-1] is built
(by the scorer itself, or mapped from the other model), then the scorer runs [ctx[-1]] + continuation.
For "target" that is numerically the same as a full forward pass, so the comparison is fair.

modes:
  target   – big model, its own prefill (upper bound)
  source   – small model, its own prefill
  transfer – big model scoring on top of the small model's cache mapped by the S→L mapper
hybrid transfer (the big model computes some prompt tokens itself, the rest is mapped):
  transfer_p<P>        – exact first P tokens (attention sink)
  transfer_s<S>        – exact last S tokens, computed by the big model on top of the mapped cache
  transfer_q           – exact suffix = the question (task-defined: after the few-shot block)
  transfer_f<F>        – exact budget: F% of the prompt in total (first P if given, rest as suffix)
  combinations, e.g. transfer_p16_q, transfer_p16_f10
  transfer_shared      – the few-shot block is exact, the question is mapped (the inverse of _q)
baselines with the same budget but no mapped context:
  trunc_q, trunc_s<S>  – the big model reads only the question / the last S tokens
"""
from __future__ import annotations

import math
import re
from collections import defaultdict

import torch
import torch.nn.functional as F
from datasets import load_dataset
from tqdm import tqdm

from .common import cache_layers, make_cache, prefill
from .mapper import map_with_exact_prefix


class KVStash:
    """Source caches on disk, keyed by the context tokens. Lets the low-memory eval run the two
    models in separate phases. It is also exactly the handoff a real cascade does across processes."""

    def __init__(self, path: str):
        import os
        self.path = path
        os.makedirs(path, exist_ok=True)

    def _f(self, ids: torch.Tensor) -> str:
        import hashlib
        import os
        return os.path.join(self.path, hashlib.sha1(ids.cpu().numpy().tobytes()).hexdigest() + ".pt")

    def put(self, ids, kv):
        torch.save([(k.cpu(), v.cpu()) for k, v in kv], self._f(ids))

    def get(self, ids, device):
        return [(k.to(device), v.to(device)) for k, v in torch.load(self._f(ids))]


class Scorer:
    """src or tgt may be None (low-memory phases). With a stash, 'source' saves the small model's
    cache and 'transfer*' reads it back, so the two models never need to be resident together."""

    def __init__(self, src, tgt, mapper=None, stash: KVStash | None = None):
        self.src, self.tgt, self.mapper, self.stash = src, tgt, mapper, stash
        self.device = (tgt if tgt is not None else src).device
        # per mode: summed fraction of prompt tokens the big model computed itself, and count
        self.exact_frac = defaultdict(lambda: [0.0, 0])

    def _note(self, key: str, exact: int, total: int):
        e = self.exact_frac[key]
        e[0] += exact / max(total, 1)
        e[1] += 1

    def exact_summary(self) -> dict:
        return {m: v[0] / v[1] for m, v in self.exact_frac.items() if v[1]}

    @staticmethod
    def _split(mode: str, T: int, q_start: int | None) -> tuple[int, int]:
        """(P exact first tokens, S exact last tokens) for a hybrid mode over a T-token prompt."""
        P = S = 0
        m = re.search(r"_p(\d+)", mode)
        if m:
            P = int(m.group(1))
        m = re.search(r"_s(\d+)", mode)
        if m:
            S = int(m.group(1))
        if re.search(r"_q(_|$)", mode):
            if q_start is None:
                raise ValueError(f"{mode}: this task does not define where the question starts")
            S = T - q_start
        m = re.search(r"_f(\d+)", mode)
        if m:
            S = max(0, math.ceil(int(m.group(1)) / 100 * T) - P)
        P, S = min(P, T), min(S, T)
        return P, min(S, T - P)

    @torch.no_grad()
    def prefix(self, mode: str, ctx_ids: torch.Tensor, q_start: int | None = None, key: str | None = None):
        """Returns (scorer model, kv list for ctx_ids). q_start: index of the first question token
        (for _q modes). key: name to record the exact-token fraction under (defaults to mode)."""
        key = key or mode
        T = ctx_ids.shape[1]
        if mode == "target":
            self._note(key, T, T)
            return self.tgt, cache_layers(prefill(self.tgt, ctx_ids)[0])
        if mode.startswith("trunc"):
            _, S = self._split(mode, T, q_start)
            S = max(S, 1)
            self._note(key, S, T)
            return self.tgt, cache_layers(prefill(self.tgt, ctx_ids[:, T - S:])[0])
        if mode == "source":
            kv = cache_layers(prefill(self.src, ctx_ids)[0])
            if self.stash is not None:
                self.stash.put(ctx_ids, kv)
            return self.src, kv
        if mode.startswith("transfer"):
            # the target computes its own exact KV for the first p and the last S prompt tokens
            p, S = self._split(mode, T, q_start)
            if self.src is not None:
                kv = cache_layers(prefill(self.src, ctx_ids)[0])
            else:
                kv = self.stash.get(ctx_ids, self.device)
            kv = map_with_exact_prefix(self.mapper, kv, self.src, self.tgt, ctx_ids, p)
            if S > 0:
                # exact suffix: drop the mapped KV of the last S tokens and let the big model compute
                # them itself, attending to the mapped (+ exact-prefix) cache before them
                cache = make_cache([(k[:, :, :T - S], v[:, :, :T - S]) for k, v in kv])
                self.tgt(input_ids=ctx_ids[:, T - S:], past_key_values=cache, use_cache=True)
                kv = cache_layers(cache)
            self._note(key, min(p, T) + S, T)
            return self.tgt, kv
        raise ValueError(mode)

    @torch.no_grad()
    def logits_after(self, model, kv, tokens: list[list[int]], pad: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Feed right-padded token batches on top of the prefix. Right padding needs no mask:
        under causal attention a real token never attends to the pads after it."""
        B, m = len(tokens), max(map(len, tokens))
        ids = torch.full((B, m), pad, device=self.device)
        for i, t in enumerate(tokens):
            ids[i, :len(t)] = torch.tensor(t, device=self.device)
        cache = make_cache(kv, batch=B) if kv else None
        out = model(input_ids=ids, past_key_values=cache, use_cache=cache is not None)
        return out.logits.float(), ids

    def mc_scores(self, mode, ctx: list[int], conts: list[list[int]], pad: int, q_start: int | None = None,
                  key: str | None = None) -> torch.Tensor:
        """Sum log-prob of each continuation given ctx."""
        model, kv = self.prefix(mode, torch.tensor([ctx[:-1]], device=self.device), q_start, key)
        toks = [[ctx[-1]] + c for c in conts]
        logits, ids = self.logits_after(model, kv, toks, pad)
        lp = F.log_softmax(logits[:, :-1], -1).gather(-1, ids[:, 1:, None])[..., 0]
        mask = torch.zeros_like(lp)
        for i, c in enumerate(conts):
            mask[i, :len(c)] = 1
        return (lp * mask).sum(1).cpu()


# ----------------------------------------------------------------------------- tasks
def _hs_pre(text: str) -> str:
    text = text.strip().replace(" [title]", ". ")
    text = re.sub(r"\[.*?\]", "", text)
    return text.replace("  ", " ")


def hellaswag_docs(n: int):
    ds = load_dataset("Rowan/hellaswag", split="validation")
    for doc in ds.select(range(min(n, len(ds)))):
        ctx = _hs_pre(doc["activity_label"] + ": " + doc["ctx_a"] + " " + doc["ctx_b"].capitalize())
        yield ctx, [" " + _hs_pre(e) for e in doc["endings"]], int(doc["label"])


def arc_docs(n: int):
    ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    for doc in ds.select(range(min(n, len(ds)))):
        labels = doc["choices"]["label"]
        if doc["answerKey"] not in labels:
            continue
        yield (f"Question: {doc['question']}\nAnswer:", [" " + t for t in doc["choices"]["text"]],
               labels.index(doc["answerKey"]))


def mmlu_docs(n: int, shots: int = 5):
    """MMLU, 5-shot from the subject's dev split (lm-eval format). Answers are the single letters
    ' A'..' D', so acc and acc_norm coincide. n questions are drawn with a fixed seed across subjects."""
    test = load_dataset("cais/mmlu", "all", split="test").shuffle(seed=0)
    dev = load_dataset("cais/mmlu", "all", split="dev")
    by_subj: dict[str, list] = {}
    for d in dev:
        by_subj.setdefault(d["subject"], []).append(d)

    def block(d, ans: bool):
        s = d["question"].strip() + "\n" + "".join(f"{l}. {c}\n" for l, c in zip("ABCD", d["choices"])) + "Answer:"
        return s + (f" {'ABCD'[d['answer']]}\n\n" if ans else "")

    for doc in test.select(range(min(n, len(test)))):
        subj = doc["subject"]
        head = f"The following are multiple choice questions (with answers) about {subj.replace('_', ' ')}.\n\n"
        yield head + "".join(block(d, True) for d in by_subj[subj][:shots]) + block(doc, False), \
            [" A", " B", " C", " D"], doc["answer"]


TASKS = {"hellaswag": hellaswag_docs, "arc_challenge": arc_docs, "mmlu": mmlu_docs}


def eval_winogrande(scorer: Scorer, tok, n: int, modes: list[str]) -> dict:
    """WinoGrande (xl, validation), lm-eval 'partial' scoring: the context is the sentence up to the
    blank with each option filled in; the shared rest of the sentence is scored. The two options give
    two different contexts, so each one gets its own (own or mapped) prefix cache."""
    ds = load_dataset("allenai/winogrande", "winogrande_xl", split="validation")
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    hits = {m: 0 for m in modes}
    total = 0
    for doc in tqdm(ds.select(range(min(n, len(ds)))), desc="winogrande"):
        i = doc["sentence"].index("_")
        cont = tok(" " + doc["sentence"][i + 1:].strip(), add_special_tokens=False).input_ids
        ctxs = [tok(doc["sentence"][:i] + o, add_special_tokens=False).input_ids for o in (doc["option1"], doc["option2"])]
        label = int(doc["answer"]) - 1
        for m in modes:
            s = torch.stack([scorer.mc_scores(m, c, [cont], pad)[0] for c in ctxs])
            hits[m] += int(s.argmax() == label)
        total += 1
    res = {m: {"acc": h / total, "acc_norm": h / total} for m, h in hits.items()}
    res["n"], res["chance"] = total, 0.5
    return add_retention(res)


_NUM = re.compile(r"-?\d[\d,]*\.?\d*")


def _gsm_answer(text: str) -> str | None:
    m = re.search(r"The answer is\s*\$?(-?[\d,]*\.?\d+)", text)
    if m is None:
        nums = _NUM.findall(text)
        if not nums:
            return None
        s = nums[-1]
    else:
        s = m.group(1)
    s = s.replace(",", "").rstrip(".")
    try:
        f = float(s)
        return str(int(f)) if f == int(f) else s
    except ValueError:
        return s


@torch.no_grad()
def eval_gsm8k(scorer: Scorer, tok, n: int, modes: list[str], shots: int = 8, max_new: int = 256) -> dict:
    """GSM8K 8-shot chain of thought in completion mode (no chat template). Shots are the first 8 train
    problems with their worked solutions ('<<...>>' calculator notes removed), ending 'The answer is N.'
    Greedy decoding from each mode's prefix cache until a blank line; exact match on the final number."""
    from .common import make_cache
    train = load_dataset("openai/gsm8k", "main", split="train")
    test = load_dataset("openai/gsm8k", "main", split="test")

    def sol(a: str) -> str:
        body, ans = a.split("####")
        return re.sub(r"<<.*?>>", "", body).strip().replace("\n", " ") + f" The answer is {ans.strip()}."

    head = "".join(f"Question: {d['question']}\nAnswer: {sol(d['answer'])}\n\n" for d in train.select(range(shots)))
    n_head = len(tok(head, add_special_tokens=False).input_ids)
    stop_ids = {tok.eos_token_id}
    hits = {m: 0 for m in modes}
    gen_len = {m: 0 for m in modes}
    samples = []
    total = 0
    for doc in tqdm(test.select(range(min(n, len(test)))), desc="gsm8k"):
        ids = tok(head + f"Question: {doc['question']}\nAnswer:", add_special_tokens=False).input_ids
        gold = doc["answer"].split("####")[1].strip().replace(",", "")
        row = {"gold": gold}
        for m in modes:
            # transfer_shared: the 8 shared examples are exact (cached once in a deployment), the question is mapped
            pm = f"transfer_p{n_head}" if m == "transfer_shared" else m
            model, kv = scorer.prefix(pm, torch.tensor([ids[:-1]], device=scorer.device), n_head, key=m)
            cache = make_cache(kv)
            nxt_in = [ids[-1]]
            out: list[int] = []
            for _ in range(max_new):
                logits = model(input_ids=torch.tensor([nxt_in], device=scorer.device), past_key_values=cache,
                               use_cache=True).logits[0, -1]
                t = int(logits.argmax())
                if t in stop_ids:
                    break
                out.append(t)
                nxt_in = [t]
                if "\n\n" in tok.decode(out[-3:]) or "Question:" in tok.decode(out[-4:]):
                    break
            text = tok.decode(out)
            pred = _gsm_answer(text.split("\n\n")[0].split("Question:")[0])
            hits[m] += int(pred == gold)
            gen_len[m] += len(out)
            row[m] = pred
            if total < 3:
                row[m + "_text"] = text
        samples.append(row)
        total += 1
    res = {m: {"acc": h / total, "acc_norm": h / total, "mean_new_tokens": gen_len[m] / total} for m, h in hits.items()}
    for m, f in scorer.exact_summary().items():
        if m in res:
            res[m]["exact_frac"] = f
    scorer.exact_frac.clear()
    res["n"], res["chance"] = total, 0.0
    res["shared_prefix_tokens"] = n_head
    res["samples"] = samples
    return add_retention(res)


def _norm_answer(s: str) -> list[str]:
    """SQuAD-style normalization: lowercase, drop punctuation and articles, split on whitespace."""
    import string
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return s.split()


def _f1(pred: str, gold: str) -> float:
    from collections import Counter
    p, g = _norm_answer(pred), _norm_answer(gold)
    common = sum((Counter(p) & Counter(g)).values())
    if not p or not g:
        return float(p == g)
    if common == 0:
        return 0.0
    prec, rec = common / len(p), common / len(g)
    return 2 * prec * rec / (prec + rec)


@torch.no_grad()
def eval_hotpot(scorer: Scorer, tok, n: int, modes: list[str], max_new: int = 24) -> dict:
    """HotpotQA (distractor, validation): 10 paragraphs (~1,500 tokens), of which 2 hold the facts the
    answer needs. The answer is in the context, so a model reading only the question cannot know it:
    this is the task that tests whether a mapped context carries information. Completion mode,
    greedy, one line. acc_norm (the main metric, used for retention) = the normalized gold answer is
    contained in the normalized prediction, as in long-context QA work ("Lost in the Middle");
    acc = exact match; f1 = token F1 (SQuAD normalization)."""
    from .common import make_cache
    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation").shuffle(seed=0)
    head = "Answer the question using the passages below. Answer with a few words only.\n\n"
    em = {m: 0.0 for m in modes}
    hit = {m: 0.0 for m in modes}
    f1 = {m: 0.0 for m in modes}
    samples = []
    total = 0
    for doc in tqdm(ds.select(range(min(n, len(ds)))), desc="hotpotqa"):
        passages = "\n\n".join(t + ": " + "".join(ss).strip()
                                for t, ss in zip(doc["context"]["title"], doc["context"]["sentences"]))
        pre = head + passages + "\n\n"
        ids = tok(pre + f"Question: {doc['question']}\nShort answer:", add_special_tokens=False).input_ids
        q_start = len(tok(pre, add_special_tokens=False).input_ids)
        row = {"gold": doc["answer"], "type": doc["type"]}
        for m in modes:
            model, kv = scorer.prefix(m, torch.tensor([ids[:-1]], device=scorer.device), q_start, key=m)
            cache = make_cache(kv)
            nxt_in = [ids[-1]]
            out: list[int] = []
            for _ in range(max_new):
                t = int(model(input_ids=torch.tensor([nxt_in], device=scorer.device), past_key_values=cache,
                              use_cache=True).logits[0, -1].argmax())
                if t == tok.eos_token_id or "\n" in tok.decode([t]):
                    break
                out.append(t)
                nxt_in = [t]
            pred = tok.decode(out).strip()
            em[m] += float(_norm_answer(pred) == _norm_answer(doc["answer"]))
            f1[m] += _f1(pred, doc["answer"])
            g = " ".join(_norm_answer(doc["answer"]))
            hit[m] += float(bool(g) and f" {g} " in f" {' '.join(_norm_answer(pred))} ")
            row[m] = pred
        samples.append(row)
        total += 1
    res = {m: {"acc": em[m] / total, "acc_norm": hit[m] / total, "f1": f1[m] / total} for m in modes}
    for m, f in scorer.exact_summary().items():
        if m in res:
            res[m]["exact_frac"] = f
    scorer.exact_frac.clear()
    res["n"], res["chance"] = total, 0.0
    res["samples"] = samples  # all predictions, so the scoring can be redone offline
    return add_retention(res)


def eval_mc(scorer: Scorer, tok, task: str, n: int, modes: list[str]) -> dict:
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    hits = {m: {"acc": 0, "acc_norm": 0} for m in modes}
    items = {m: [] for m in modes}  # per-question acc_norm hits, for paired bootstrap CIs offline
    total = 0
    for ctx, conts, label in tqdm(list(TASKS[task](n)), desc=task):
        ctx_ids = tok(ctx, add_special_tokens=False).input_ids
        cont_ids = [tok(c, add_special_tokens=False).input_ids for c in conts]
        lens = torch.tensor([len(c) for c in conts], dtype=torch.float)
        # the question starts after the last blank line (MMLU: after the 5-shot block); None if no block
        q_start = (len(tok(ctx[:ctx.rindex(chr(10) * 2) + 2], add_special_tokens=False).input_ids)
                   if chr(10) * 2 in ctx else None)
        for m in modes:
            pm = m
            if m == "transfer_shared":
                # the few-shot block is the same for every question (like a system prompt), so a real
                # deployment computes it once with the big model and caches it; only the rest is mapped
                pm = f"transfer_p{q_start}"
            s = scorer.mc_scores(pm, ctx_ids, cont_ids, pad, q_start, key=m)
            hits[m]["acc"] += int(s.argmax() == label)
            hits[m]["acc_norm"] += int((s / lens).argmax() == label)
            items[m].append(str(int((s / lens).argmax() == label)))
        total += 1
    res = {m: {k: v / total for k, v in h.items()} | {"items": "".join(items[m])} for m, h in hits.items()}
    for m, f in scorer.exact_summary().items():
        if m in res:
            res[m]["exact_frac"] = f
    scorer.exact_frac.clear()
    res["n"] = total
    res["chance"] = 1 / len(conts)
    return add_retention(res)


def add_retention(res: dict) -> dict:
    """Retention = transfer / target acc_norm; floor-normalized = (x − chance)/(target − chance)."""
    if "target" not in res:
        return res
    t, chance = res["target"]["acc_norm"], res.get("chance", 0.25)
    for m, v in res.items():
        if m != "target" and isinstance(v, dict) and "acc_norm" in v:
            v["retention"] = v["acc_norm"] / max(t, 1e-9)
            v["floor_norm_retention"] = (v["acc_norm"] - chance) / max(t - chance, 1e-9)
    return res


@torch.no_grad()
def eval_wikitext(scorer: Scorer, tok, n_chunks: int, modes: list[str], prefix: int = 512, cont: int = 512) -> dict:
    """Prefix-conditioned perplexity on WikiText-2. The prefix is cached (own or mapped) and the
    continuation is scored. For every transfer mode it also reports KL(target || transfer) and
    top-1 agreement per token, a direct fidelity measure of the mapped cache. 'no_prefix' (the
    target with no context) shows what the prefix is worth: a transfer is only useful below it."""
    text = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])
    ids = tok(text, add_special_tokens=False).input_ids
    L = prefix + cont
    starts = list(range(0, len(ids) - L, L))[:n_chunks]
    has_tgt = scorer.tgt is not None
    modes = list(dict.fromkeys((["target"] if has_tgt else []) + modes))
    nll = {m: 0.0 for m in modes + (["no_prefix"] if has_tgt else [])}
    xfer = [m for m in modes if m.startswith("transfer")]
    kl = {m: 0.0 for m in xfer}
    agree = {m: 0.0 for m in xfer}
    n_tok = 0
    for s in tqdm(starts, desc="wikitext"):
        chunk = ids[s:s + L]
        ctx, tgt_toks = chunk[:prefix], chunk[prefix:]
        feed = [[ctx[-1]] + tgt_toks[:-1]]
        labels = torch.tensor(tgt_toks, device=scorer.device)
        logp = {}
        for m in modes:
            model, kv = scorer.prefix(m, torch.tensor([ctx[:-1]], device=scorer.device))
            lg, _ = scorer.logits_after(model, kv, feed, 0)
            logp[m] = F.log_softmax(lg[0], -1)
        if has_tgt:
            lg, _ = scorer.logits_after(scorer.tgt, None, [tgt_toks[:-1]], 0)
            lp_np = F.log_softmax(lg[0], -1)
            # no_prefix: the first token has no context at all, so borrow the target's score for it
            nll["no_prefix"] += -lp_np.gather(-1, labels[1:, None]).sum().item() - logp["target"][0, labels[0]].item()
        for m in modes:
            nll[m] += -logp[m].gather(-1, labels[:, None]).sum().item()
        for m in xfer:
            kl[m] += F.kl_div(logp[m], logp["target"], log_target=True, reduction="sum").item()
            agree[m] += (logp[m].argmax(-1) == logp["target"].argmax(-1)).sum().item()
        n_tok += len(tgt_toks)
    res = {f"ppl_{m}": float(torch.tensor(v / n_tok).exp()) for m, v in nll.items()}
    for m in xfer:
        res[f"kl_{m}"] = kl[m] / n_tok
        res[f"top1_agree_{m}"] = agree[m] / n_tok
    res["n_tokens"] = n_tok
    return res
