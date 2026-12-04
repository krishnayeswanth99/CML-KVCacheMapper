"""STEP 4 — Learn the translation: big_kv = small_kv @ W + b, one W per big-model layer.

The model is linear regression, and we solve it in closed form (no training loop):
    W = (XᵀX + λI)⁻¹ XᵀY            X: small-model rows (tokens x 1024), Y: big-model rows
This is "ridge" regression; λ keeps the inverse stable.

Three ideas, in order:
  A. Which small layer should feed big layer t?  Try every one, score on held-out tokens (R²).
  B. Use the best k small layers together (concatenate their features -> k*1024 inputs).
  C. Standardize input columns first. Step 1 showed V has huge outlier channels (47 vs mean ~1);
     without this, XᵀX spans ~1e6..1e-3 and float precision falls apart. We fold the scaling back
     into W afterwards, so the final map still takes raw KV.

R² = 1 - (squared error) / (variance of the truth).  1 = perfect, 0 = no better than predicting the mean.

Run:  .venv/bin/python mini/step4_fit.py     (~ a few minutes, CPU)
"""
import json
import os

import numpy as np
import torch

DATA = os.path.join(os.path.dirname(__file__), "data")
meta = json.load(open(f"{DATA}/meta.json"))
arr = {(r, c): np.load(f"{DATA}/{r}_{c}.npy", mmap_mode="r") for r in ("small", "big") for c in "kv"}
L, N, F = arr["small", "k"].shape                    # 28 layers, 8192 tokens, 1024 features
# λ is in *standardized* units: each diagonal entry of XᵀX is ≈ n_tokens (7168). λ=0.01 is no regularization
# at all, and with k=2 (2048 inputs) on 7168 tokens the fit memorizes noise: held-out R² dropped BELOW k=1.
# A sweep (0.01, 1e2, 1e3, 3e3, 1e4, 3e4) peaked around 1e3–3e3 on every layer tried. More data -> smaller λ.
# (The main kvx code uses 0.01 because it fits on ~4x more tokens.)
LAM, HEADS = 1000.0, 8

# Hold out whole sequences (the last 4 of 32), so test tokens never share a document with training tokens.
n_hold = 4 * meta["rows_per_seq"]
FIT, HOLD = slice(0, N - n_hold), slice(N - n_hold, N)


def get(role, c, l, rows):
    return torch.from_numpy(np.asarray(arr[role, c][l, rows], dtype=np.float32))


# --------------------------------------------------------------------------- the two core functions
def fit(X, Y, lam=LAM):
    """Ridge with standardized inputs. Returns W (F_in, F_out), b (F_out) such that  Y ≈ X @ W + b."""
    mx, sx, my = X.mean(0), X.std(0).clamp_min(1e-6), Y.mean(0)
    Xs = ((X - mx) / sx).double()
    A = Xs.T @ Xs
    A.diagonal().add_(lam)                                      # + λI
    W = torch.linalg.solve(A, Xs.T @ (Y - my).double()).float()  # in standardized units
    W = W / sx[:, None]                                          # fold the scaling back in
    b = my - mx @ W
    return W, b


def r2(pred, Y):
    """R² per head (each head's 128 dims pooled), averaged over the 8 heads."""
    sse = ((pred - Y) ** 2).sum(0).view(HEADS, -1).sum(1)
    sst = ((Y - Y.mean(0)) ** 2).sum(0).view(HEADS, -1).sum(1)
    return (1 - sse / sst).mean().item()


# --------------------------------------------------------------------------- A. layer-selection probe
# For every (big layer t, small layer s) fit a 1-layer map and score it: a 28x28 R² table.
# Speed trick: for a fixed s, W = [(XᵀX+λI)⁻¹ Xᵀ] Y, and the bracket is shared by all 28 targets.
# Uses a 4096-row subset to stay quick; only the ranking matters here.
@torch.no_grad()
def probe(c, n_fit=3072):
    fr, hr = slice(0, n_fit), HOLD
    Ys = [(get("big", c, t, fr), get("big", c, t, hr)) for t in range(L)]
    table = torch.zeros(L, L)
    for s in range(L):
        X, Xh = get("small", c, s, fr), get("small", c, s, hr)
        mx, sx = X.mean(0), X.std(0).clamp_min(1e-6)
        Xs, Xhs = (X - mx) / sx, (Xh - mx) / sx
        A = (Xs.T @ Xs).double()
        A.diagonal().add_(LAM)
        P = torch.linalg.solve(A, Xs.T.double()).float()           # (F, n_fit)
        for t, (Y, Yh) in enumerate(Ys):
            my = Y.mean(0)
            table[t, s] = r2(Xhs @ (P @ (Y - my)) + my, Yh)
        print(f"\r  probe {c.upper()}: small layer {s + 1}/{L}", end="", flush=True)
    print()
    return table


tables = {c: probe(c) for c in "kv"}
for c, tab in tables.items():
    best = tab.argmax(1)
    print(f"\n{c.upper()}: big layer -> best small layer (R²)   vs   same-index layer (R²)")
    for t in range(0, L, 3):
        print(f"   big {t:2d} <- small {best[t]:2d}  ({tab[t, best[t]]:.2f})    same {t:2d} ({tab[t, t]:.2f})")
    print(f"   mean over all layers: best {tab.max(1).values.mean():.3f}   same-index {tab.diag().mean():.3f}")


# --------------------------------------------------------------------------- B. final fit with top-k layers
@torch.no_grad()
def fit_mapper(k):
    mapper = {"k": k, "sel": {}, "W": {}, "b": {}, "r2": {}}
    for c in "kv":
        sel = [sorted(tables[c][t].topk(k).indices.tolist()) for t in range(L)]
        Ws, bs, scores = [], [], []
        for t in range(L):
            X = torch.cat([get("small", c, s, FIT) for s in sel[t]], 1)      # (n, k*1024)
            Xh = torch.cat([get("small", c, s, HOLD) for s in sel[t]], 1)
            W, b = fit(X, get("big", c, t, FIT))
            scores.append(r2(Xh @ W + b, get("big", c, t, HOLD)))
            Ws.append(W.bfloat16()), bs.append(b)
            print(f"\r  fit k={k} {c.upper()}: layer {t + 1}/{L}", end="", flush=True)
        mapper["sel"][c], mapper["W"][c], mapper["b"][c], mapper["r2"][c] = sel, Ws, bs, scores
    print(f"  ->  held-out R²  K {np.mean(mapper['r2']['k']):.3f}   V {np.mean(mapper['r2']['v']):.3f}")
    return mapper


print(f"\nFinal fit on {FIT.stop} tokens, tested on {n_hold} held-out tokens:")
fit_mapper(1)
m2 = fit_mapper(2)
torch.save(m2, f"{DATA}/mapper_k2.pt")
print(f"saved mapper_k2.pt  ({sum(w.numel() for c in 'kv' for w in m2['W'][c]) / 1e6:.0f}M params)")

print("\nPer-layer held-out R² (k=2):")
print("  K:", " ".join(f"{x:.2f}" for x in m2["r2"]["k"]))
print("  V:", " ".join(f"{x:.2f}" for x in m2["r2"]["v"]))
