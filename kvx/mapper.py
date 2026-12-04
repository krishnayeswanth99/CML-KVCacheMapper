"""Closed-form per-head ridge KV mapper (Heo et al., arXiv 2608.03893), small-model reimplementation.

For target layer l and cache type c in {K, V}:
    Ŷ_t^l = [X_s^{l1} ‖ … ‖ X_s^{lk}] W^l + b^l
X_s^{li}: RoPE-stripped source features of the k selected source layers (all KV heads flattened).
Every target head shares the same features, so one (k·F_s × F_t) solve gives all heads of a
layer at once. Column block h of W^l is exactly the paper's per-head W^{l,h}, with no sharing
across heads. Keys are mapped in position-free space and the target RoPE is re-applied afterwards.
"""
from __future__ import annotations

import json
import os

import numpy as np
import torch
from tqdm import tqdm

from .common import apply_rope, rope_cos_sin, std_rope_cos_sin, strip_rope


# ----------------------------------------------------------------------------- calibration data
class CalibData:
    def __init__(self, path: str, device: torch.device):
        self.path, self.device = path, device
        with open(os.path.join(path, "meta.json")) as f:
            self.meta = json.load(f)
        self.N = self.meta["n_tokens"]
        self.mm = {(r, c): np.load(os.path.join(path, f"{r}_{c}.npy"), mmap_mode="r")
                   for r in self.meta["roles"] for c in "kv"}
        self.positions = torch.from_numpy(np.load(os.path.join(path, "positions.npy")).astype(np.int64))

    def dims(self, role):
        return self.meta["roles"][role]

    def get(self, role, c, layer, rows: slice, rotated: bool = False) -> torch.Tensor:
        """(n, F) fp32 on device. rotated=True re-applies RoPE to keys (for the no-RoPE ablation)."""
        x = torch.from_numpy(np.ascontiguousarray(self.mm[role, c][layer, rows])).to(self.device).float()
        if rotated and c == "k":
            d = self.dims(role)
            cos, sin = std_rope_cos_sin(self.positions[rows].to(self.device), d["head_dim"], d["rope_theta"])
            x = x.view(x.shape[0], d["n_kv"], d["head_dim"])
            x = apply_rope(x, cos[:, None], sin[:, None]).reshape(x.shape[0], -1)
        return x


def _head_r2(sse: torch.Tensor, sst: torch.Tensor, n_kv: int) -> torch.Tensor:
    """Per-head R² (pooled over the head's d_h output dims)."""
    return 1 - sse.view(n_kv, -1).sum(1) / sst.view(n_kv, -1).sum(1).clamp_min(1e-12)


def _solve(xtx: torch.Tensor, xty: torch.Tensor, lam: float) -> torch.Tensor:
    """(XᵀX + λI)⁻¹ XᵀY in float64 on CPU (MPS has no float64 / linalg.solve)."""
    a = xtx.cpu().double()
    a.diagonal().add_(lam)
    return torch.linalg.solve(a, xty.cpu().double()).float()


# ----------------------------------------------------------------------------- layer selection
@torch.no_grad()
def single_source_r2(data: CalibData, src: str, tgt: str, c: str, n_tokens: int, lam: float,
                     rotated: bool = False) -> torch.Tensor:
    """Head-averaged R² of predicting each target layer from each single source layer, scored on
    a held-out 20% of the tokens. Returns (L_tgt, L_src). This is the paper's Sec. 2.3 probe and
    drives top-k selection. Held-out scoring keeps selection honest when tokens ≈ features, where
    in-sample R² → 1 for every layer."""
    n = min(n_tokens, data.N)
    n_fit = int(n * 0.8)
    fit, hold = slice(0, n_fit), slice(n_fit, n)
    ds, dt = data.dims(src), data.dims(tgt)
    dev = data.device

    def centered(role, l, scale=False):
        a, b = data.get(role, c, l, fit, rotated), data.get(role, c, l, hold, rotated)
        mu = a.mean(0)
        sd = a.std(0).clamp_min(1e-6) if scale else 1.0  # standardize inputs, see _fit_layer
        return ((a - mu) / sd).half(), ((b - mu) / sd).half()  # fp16 residency bounds memory

    Y = [centered(tgt, l) for l in range(dt["n_layers"])]
    sst = []
    for _, yh in Y:
        yh = yh.float()
        sst.append(((yh - yh.mean(0)) ** 2).sum(0))
    r2 = torch.zeros(dt["n_layers"], ds["n_layers"])
    for s in tqdm(range(ds["n_layers"]), desc=f"select {c}", leave=False):
        xf, xh = (t.float() for t in centered(src, s, scale=True))
        a = (xf.T @ xf).cpu().double()
        a.diagonal().add_(lam)
        a_inv = torch.linalg.inv(a).float().to(dev)
        for t in range(dt["n_layers"]):
            yf, yh = Y[t]
            w = a_inv @ (xf.T @ yf.float())
            sse = ((xh @ w - yh.float()) ** 2).sum(0)
            r2[t, s] = _head_r2(sse, sst[t], dt["n_kv"]).mean().item()
    return r2


def _rope_tables(model, dims: dict, positions: torch.Tensor):
    """RoPE cos/sin, shaped (B, 1, T, d). Taken from the model when it is loaded; otherwise rebuilt
    from the stored config (default RoPE, which tests/sanity.py checks against Qwen3's own tables).
    So a mapper can run without the other model resident, as in the low-memory eval and in a real
    cascade where the sender's model lives in another process."""
    if model is not None:
        return rope_cos_sin(model, positions)
    cos, sin = std_rope_cos_sin(positions.reshape(-1), dims["head_dim"], dims["rope_theta"])
    shape = (*positions.shape, dims["head_dim"])
    return cos.view(shape).unsqueeze(1), sin.view(shape).unsqueeze(1)


# ----------------------------------------------------------------------------- mapper
class KVMapper:
    def __init__(self, sel_k, sel_v, Wk, bk, Wv, bv, meta: dict):
        self.sel = {"k": sel_k, "v": sel_v}          # per target layer: list of source layers
        self.W = {"k": Wk, "v": Wv}                   # per target layer: (k·F_s, F_t)
        self.b = {"k": bk, "v": bv}                   # per target layer: (F_t,)
        self.meta = meta                              # dims, rope mode, fit stats

    # ---------------------------------------------------------------- fit
    @classmethod
    @torch.no_grad()
    def fit(cls, data: CalibData, src: str = "src", tgt: str = "tgt", k: int = 4, lam: float = 0.01,
            n_fit: int | None = None, holdout: float = 0.1, n_select: int = 16384,
            strip: bool = True, chunk: int = 8192) -> "KVMapper":
        rotated = not strip
        N = data.N if n_fit is None else min(n_fit, data.N)
        n_hold = int(N * holdout)
        fit_rows, hold_rows = slice(0, N - n_hold), slice(N - n_hold, N)
        ds, dt = data.dims(src), data.dims(tgt)
        meta = {"src": ds, "tgt": dt, "k": k, "lam": lam, "strip_rope": strip, "n_fit": N - n_hold,
                "n_holdout": n_hold, "r2_single": {}, "r2_holdout": {}}
        sel, W, b = {}, {}, {}
        for c in "kv":
            r2 = single_source_r2(data, src, tgt, c, min(n_select, N - n_hold), lam, rotated)
            meta["r2_single"][c] = r2.tolist()
            sel[c] = [sorted(torch.topk(r2[t], k).indices.tolist()) for t in range(dt["n_layers"])]
            W[c], b[c], meta["r2_holdout"][c] = [], [], []
            for t in tqdm(range(dt["n_layers"]), desc=f"fit {c}", leave=False):
                w, bias, r2h = cls._fit_layer(data, src, tgt, c, t, sel[c][t], lam, fit_rows, hold_rows,
                                              rotated, chunk)
                W[c].append(w)
                b[c].append(bias)
                meta["r2_holdout"][c].append(r2h)
        return cls(sel["k"], sel["v"], W["k"], b["k"], W["v"], b["v"], meta)

    @staticmethod
    def _fit_layer(data, src, tgt, c, t, layers, lam, fit_rows, hold_rows, rotated, chunk):
        def feats(rows):
            return torch.cat([data.get(src, c, l, rows, rotated) for l in layers], dim=1)

        def chunks(rows):
            for i in range(rows.start, rows.stop, chunk):
                yield slice(i, min(i + chunk, rows.stop))

        n = fit_rows.stop - fit_rows.start
        # pass 1: means and per-feature scales. Qwen3 V has "massive activation" channels and tokens:
        # the raw Gram spans ~1e6..1e-3, below fp32 accumulation precision. Standardizing the input
        # columns before the Gram fixes the conditioning. The scale is folded back into W afterwards,
        # so the mapper stays an affine map of raw source KV (λ then acts in standardized units).
        xs = xq = ys = 0
        for r in chunks(fit_rows):
            x = feats(r).cpu().double()
            xs, xq = xs + x.sum(0), xq + (x * x).sum(0)
            ys = ys + data.get(tgt, c, t, r, rotated).cpu().double().sum(0)
        xm, ym = xs / n, ys / n
        sd = (xq / n - xm * xm).clamp_min(1e-12).sqrt().clamp_min(1e-6)
        xm, ym, sd = (v.float().to(data.device) for v in (xm, ym, sd))
        # pass 2: Gram matrices
        F, Ft = xm.numel(), ym.numel()
        xtx = torch.zeros(F, F, device=data.device)
        xty = torch.zeros(F, Ft, device=data.device)
        for r in chunks(fit_rows):
            x = (feats(r) - xm) / sd
            y = data.get(tgt, c, t, r, rotated) - ym
            xtx += x.T @ x
            xty += x.T @ y
        w = (_solve(xtx, xty, lam).to(data.device) / sd[:, None])
        bias = ym - xm @ w
        # held-out R² (per head, then averaged)
        r2h = float("nan")
        if hold_rows.stop > hold_rows.start:
            sse = torch.zeros(Ft, device=data.device)
            s1 = torch.zeros(Ft, device=data.device)
            s2 = torch.zeros(Ft, device=data.device)
            for r in chunks(hold_rows):
                y = data.get(tgt, c, t, r, rotated)
                sse += ((feats(r) @ w + bias - y) ** 2).sum(0)
                s1 += y.sum(0)
                s2 += (y * y).sum(0)
            nh = hold_rows.stop - hold_rows.start
            sst = s2 - s1 * s1 / nh
            r2h = _head_r2(sse, sst, data.dims(tgt)["n_kv"]).mean().item()
        return w.cpu(), bias.cpu(), r2h

    # ---------------------------------------------------------------- io
    def save(self, path: str, dtype=torch.bfloat16):  # bf16: unscaled W can exceed fp16 range
        torch.save({"sel": self.sel, "meta": self.meta,
                    "W": {c: [w.to(dtype) for w in ws] for c, ws in self.W.items()},
                    "b": {c: [x.float() for x in bs] for c, bs in self.b.items()}}, path)

    @classmethod
    def load(cls, path: str, device, dtype=torch.bfloat16) -> "KVMapper":
        st = torch.load(path, map_location="cpu")
        m = cls(st["sel"]["k"], st["sel"]["v"], st["W"]["k"], st["b"]["k"], st["W"]["v"], st["b"]["v"], st["meta"])
        return m.to(device, dtype)

    def to(self, device, dtype=torch.bfloat16) -> "KVMapper":
        self.W = {c: [w.to(device, dtype) for w in ws] for c, ws in self.W.items()}
        self.b = {c: [x.to(device, dtype) for x in bs] for c, bs in self.b.items()}
        return self

    def n_params(self) -> int:
        return sum(w.numel() + b.numel() for c in "kv" for w, b in zip(self.W[c], self.b[c]))

    def summary(self) -> dict:
        r2 = self.meta["r2_holdout"]
        return {"k": self.meta["k"], "strip_rope": self.meta["strip_rope"], "n_fit": self.meta["n_fit"],
                "params_M": self.n_params() / 1e6,
                "holdout_r2_k": float(np.nanmean(r2["k"])), "holdout_r2_v": float(np.nanmean(r2["v"]))}

    # ---------------------------------------------------------------- apply
    @torch.no_grad()
    def map(self, src_kv, src_model, tgt_model, positions: torch.Tensor | None = None):
        """src_kv: list of (K, V) from the source cache, each (B, n_kv_s, T, d) with RoPE applied.
        Returns the list of (K, V) for every target layer, in the target's cache format."""
        B, _, T, _ = src_kv[0][0].shape
        dev = src_kv[0][0].device
        out_dtype = src_kv[0][0].dtype
        wdt = self.W["k"][0].dtype
        if positions is None:
            positions = torch.arange(T, device=dev)[None]
        strip = self.meta["strip_rope"]
        if strip:
            cos_s, sin_s = _rope_tables(src_model, self.meta["src"], positions)
            cos_t, sin_t = _rope_tables(tgt_model, self.meta["tgt"], positions)
        dt = self.meta["tgt"]

        def flat(x):  # (B, n_kv, T, d) -> (B, T, n_kv*d)
            return x.permute(0, 2, 1, 3).reshape(B, T, -1)

        cache = {}

        def src_feat(c, l):
            if (c, l) not in cache:
                x = src_kv[l][0 if c == "k" else 1]
                if c == "k" and strip:
                    x = strip_rope(x.float(), cos_s, sin_s)
                cache[c, l] = flat(x).to(wdt)
            return cache[c, l]

        out = []
        for t in range(dt["n_layers"]):
            kv = []
            for c in "kv":
                x = torch.cat([src_feat(c, l) for l in self.sel[c][t]], dim=-1)
                y = (x @ self.W[c][t] + self.b[c][t]).view(B, T, dt["n_kv"], dt["head_dim"]).permute(0, 2, 1, 3)
                if c == "k" and strip:
                    y = apply_rope(y.float(), cos_t, sin_t)
                kv.append(y.to(out_dtype).contiguous())
            out.append(tuple(kv))
        return out


@torch.no_grad()
def map_with_exact_prefix(mapper: KVMapper, src_kv, src_model, tgt_model, ids: torch.Tensor, p: int = 0):
    """Map the source cache, but let the target compute its own exact KV for the first p tokens.
    Under causal attention those KVs depend only on ids[:, :p], so a p-token prefill (cheap) fixes the
    attention sink and the early "massive activation" tokens, which a linear map extrapolates badly."""
    mapped = mapper.map(src_kv, src_model, tgt_model)
    p = min(p, ids.shape[1])
    if p <= 0:
        return mapped
    from .common import cache_layers, prefill
    exact = cache_layers(prefill(tgt_model, ids[:, :p])[0])
    return [(torch.cat([ek, mk[:, :, p:]], 2), torch.cat([ev, mv[:, :, p:]], 2))
            for (ek, ev), (mk, mv) in zip(exact, mapped)]
