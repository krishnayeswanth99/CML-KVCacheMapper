"""Quality evaluation of a mapped cache.

Every multiple-choice condition goes through the same path. A prefix cache for ctx[:-1] is built
(by the scorer itself, or mapped from the other model), then the scorer runs [ctx[-1]] + continuation.
For "target" that is numerically the same as a full forward pass, so the comparison is fair.

modes:
  target   – big model, its own prefill (upper bound)
  source   – small model, its own prefill
  transfer – big model scoring on top of the small model's cache mapped by the S→L mapper
"""
from __future__ import annotations

import re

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

    @torch.no_grad()
    def prefix(self, mode: str, ctx_ids: torch.Tensor):
        """Returns (scorer model, kv list for ctx_ids)."""
        if mode == "target":
            return self.tgt, cache_layers(prefill(self.tgt, ctx_ids)[0])
        if mode == "source":
            kv = cache_layers(prefill(self.src, ctx_ids)[0])
            if self.stash is not None:
                self.stash.put(ctx_ids, kv)
            return self.src, kv
        if mode.startswith("transfer"):
            # "transfer" or "transfer_p64": the target computes its own exact KV for the first p tokens
            p = int(mode.split("_p")[1]) if "_p" in mode else 0
            if self.src is not None:
                kv = cache_layers(prefill(self.src, ctx_ids)[0])
            else:
                kv = self.stash.get(ctx_ids, self.device)
            return self.tgt, map_with_exact_prefix(self.mapper, kv, self.src, self.tgt, ctx_ids, p)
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

    def mc_scores(self, mode, ctx: list[int], conts: list[list[int]], pad: int) -> torch.Tensor:
        """Sum log-prob of each continuation given ctx."""
        model, kv = self.prefix(mode, torch.tensor([ctx[:-1]], device=self.device))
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


TASKS = {"hellaswag": hellaswag_docs, "arc_challenge": arc_docs}


def eval_mc(scorer: Scorer, tok, task: str, n: int, modes: list[str]) -> dict:
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    hits = {m: {"acc": 0, "acc_norm": 0} for m in modes}
    total = 0
    for ctx, conts, label in tqdm(list(TASKS[task](n)), desc=task):
        ctx_ids = tok(ctx, add_special_tokens=False).input_ids
        cont_ids = [tok(c, add_special_tokens=False).input_ids for c in conts]
        lens = torch.tensor([len(c) for c in conts], dtype=torch.float)
        for m in modes:
            s = scorer.mc_scores(m, ctx_ids, cont_ids, pad)
            hits[m]["acc"] += int(s.argmax() == label)
            hits[m]["acc_norm"] += int((s / lens).argmax() == label)
        total += 1
    res = {m: {k: v / total for k, v in h.items()} for m, h in hits.items()}
    res["n"] = total
    res["chance"] = 1 / len(conts)
    return add_retention(res)


def add_retention(res: dict) -> dict:
    """Retention = transfer / target acc_norm; floor-normalized = (x − chance)/(target − chance)."""
    if "target" not in res:
        return res
    t, chance = res["target"]["acc_norm"], res.get("chance", 0.25)
    for m, v in res.items():
        if m.startswith("transfer") and isinstance(v, dict):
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
