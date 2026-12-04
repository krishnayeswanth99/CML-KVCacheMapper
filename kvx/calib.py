"""Calibration: run both models over FineWeb-Edu text and dump RoPE-stripped K and V
for every layer to fp16 memmaps on disk, laid out (layer, token, n_kv*head_dim)."""
from __future__ import annotations

import json
import math
import os

import numpy as np
import torch
from datasets import load_dataset
from tqdm import tqdm

from .common import cache_layers, kv_dims, prefill, rope_cos_sin, strip_rope


def fineweb_sequences(tok, n_seq: int, seq_len: int, skip_docs: int = 0) -> list[list[int]]:
    """Pack FineWeb-Edu documents (EOS-separated) into n_seq sequences of seq_len tokens.
    Cached under ~/.cache/kvx so repeated runs do not re-stream from the Hub."""
    cache_dir = os.path.expanduser("~/.cache/kvx")
    os.makedirs(cache_dir, exist_ok=True)
    key = f"fineweb_{tok.name_or_path.replace('/', '_')}_{n_seq}x{seq_len}_skip{skip_docs}.npy"
    path = os.path.join(cache_dir, key)
    if os.path.exists(path):
        return np.load(path).tolist()
    out = _stream_fineweb(tok, n_seq, seq_len, skip_docs)
    np.save(path, np.array(out, dtype=np.int32))
    return out


def _stream_fineweb(tok, n_seq, seq_len, skip_docs):
    ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    buf: list[int] = []
    out: list[list[int]] = []
    for i, ex in enumerate(ds):
        if i < skip_docs:
            continue
        buf.extend(tok(ex["text"], add_special_tokens=False).input_ids + [tok.eos_token_id])
        while len(buf) >= seq_len:
            out.append(buf[:seq_len])
            buf = buf[seq_len:]
            if len(out) == n_seq:
                return out
    return out


def _flat(x: torch.Tensor) -> torch.Tensor:  # (n_kv, T, d) -> (T, n_kv*d)
    return x.permute(1, 0, 2).reshape(x.shape[1], -1)


@torch.no_grad()
def collect(models: dict, seqs: list[list[int]], out_dir: str, stride: int = 4) -> dict:
    """models: {"src": model_or_loader, "tgt": model_or_loader}. A loader (zero-arg callable) is
    loaded, run over all sequences and then freed, so only one model is resident at a time
    (an 8 GB laptop thrashes with both). Writes {role}_{k,v}.npy, positions.npy and meta.json."""
    os.makedirs(out_dir, exist_ok=True)
    seq_len = len(seqs[0])
    per_seq = math.ceil(seq_len / stride)
    n_tok = per_seq * len(seqs)
    meta = {"n_tokens": n_tok, "stride": stride, "seq_len": seq_len, "n_seq": len(seqs), "roles": {}}
    positions = np.tile(np.arange(0, seq_len, stride, dtype=np.int32), len(seqs))
    np.save(os.path.join(out_dir, "positions.npy"), positions)

    for role, spec in models.items():
        m = spec if isinstance(spec, torch.nn.Module) else spec()
        device = m.device
        d = kv_dims(m)
        meta["roles"][role] = {"model": m.config._name_or_path, **d.__dict__}
        mms = {c: np.lib.format.open_memmap(os.path.join(out_dir, f"{role}_{c}.npy"), mode="w+",
                                            dtype=np.float16, shape=(d.n_layers, n_tok, d.feat)) for c in "kv"}
        pos_full = torch.arange(seq_len, device=device)[None]
        cos, sin = rope_cos_sin(m, pos_full)
        sel = torch.arange(0, seq_len, stride, device=device)
        for si, seq in enumerate(tqdm(seqs, desc=f"calib {role}")):
            cache, _ = prefill(m, torch.tensor([seq], device=device))
            off = si * per_seq
            for li, (k, v) in enumerate(cache_layers(cache)):
                k = strip_rope(k.float(), cos, sin)[0][:, sel]
                v = v.float()[0][:, sel]
                mms["k"][li, off:off + per_seq] = _flat(k).clamp(-6e4, 6e4).cpu().numpy()
                mms["v"][li, off:off + per_seq] = _flat(v).clamp(-6e4, 6e4).cpu().numpy()
            del cache
            if si % 16 == 15:  # bound dirty page-cache pages
                for mm in mms.values():
                    mm.flush()
        for mm in mms.values():
            mm.flush()
        del mms
        if m is not spec:
            del m
        _free(device)
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    return meta


def _free(device):
    import gc
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()
