#!/usr/bin/env python3
"""Rung 2: tiny nets on PyBot's arithmetic. python3 arith.py OUT_DIR op f wd seed [--steps N] [--shuffle]
op in add|mul; a,b in [2,60]; labels = truth (verified against the bot by arith_check.py)."""
import sys, json, os, argparse
import numpy as np
ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("op"); ap.add_argument("f", type=float); ap.add_argument("wd", type=float); ap.add_argument("seed", type=int)
ap.add_argument("--steps", type=int, default=20000); ap.add_argument("--shuffle", action="store_true"); ap.add_argument("--hop2", action="store_true"); ap.add_argument("--snap-every", type=int, default=0); ap.add_argument("--hid", type=int, default=128)
a_ = ap.parse_args()
os.makedirs(a_.out, exist_ok=True)
N = 59; HID = a_.hid
LO = 0 if a_.op == "mod" else 2
pairs = [(a, b) for a in range(LO, LO + 59) for b in range(LO, LO + 59)]
ans = np.array([(a + b) % 59 if a_.op == "mod" else (a + b if a_.op == "add" else a * b) for a, b in pairs])
vals = sorted(set(ans.tolist())); cls = {v: i for i, v in enumerate(vals)}; y = np.array([cls[v] for v in ans]); C = len(vals)
X = np.zeros((len(pairs), 2 * N), np.float32)
for i, (a, b) in enumerate(pairs): X[i, a - LO] = 1; X[i, N + b - LO] = 1
rng = np.random.default_rng(a_.seed); perm = rng.permutation(len(pairs)); ntr = int(a_.f * len(pairs))
tr, te = perm[:ntr], perm[ntr:]
ytr = y[tr].copy()
if a_.shuffle: ytr = ytr[rng.permutation(len(ytr))]
P = {"W1": rng.normal(0, 0.3, (2 * N, HID)).astype(np.float32), "b1": np.zeros(HID, np.float32),
     "W2": rng.normal(0, 0.1, (HID, C)).astype(np.float32), "b2": np.zeros(C, np.float32)}
M = {k: np.zeros_like(v) for k, v in P.items()}; S = {k: np.zeros_like(v) for k, v in P.items()}
lr, b1, b2, eps = 1e-3, 0.9, 0.999, 1e-8
def fwd(x):
    h = np.maximum(x @ P["W1"] + P["b1"], 0); return h, h @ P["W2"] + P["b2"]
carry = np.array([(a % 10 + b % 10) >= 10 for a, b in pairs]); size = np.array([min(int(np.log2(max(v, 1))), 11) for v in ans])
cur = {"step": [], "tr": [], "te": []}; snaps = {}
bs = 512 if a_.op in ("add", "mod") else len(tr)
for t in range(a_.steps + 1):
    if t % 100 == 0:
        _, l1 = fwd(X[tr]); _, l2 = fwd(X[te])
        cur["step"].append(t); cur["tr"].append(float((l1.argmax(1) == ytr).mean())); cur["te"].append(float((l2.argmax(1) == y[te]).mean()))
    if (a_.snap_every and t % a_.snap_every == 0) or (not a_.snap_every and a_.hop2 is False and t % 1000 == 0 and a_.seed == 0): snaps.update({f"{t}_{k}": v.astype(np.float16) for k, v in P.items()})
    if t == a_.steps: break
    idx = rng.choice(len(tr), bs, replace=False) if bs < len(tr) else np.arange(len(tr))
    xb, yb = X[tr][idx], ytr[idx]
    h, l = fwd(xb); p = np.exp(l - l.max(1, keepdims=True)); p /= p.sum(1, keepdims=True); p[np.arange(len(yb)), yb] -= 1; p /= len(yb)
    G = {"W2": h.T @ p, "b2": p.sum(0)}; dh = (p @ P["W2"].T) * (h > 0); G["W1"] = xb.T @ dh; G["b1"] = dh.sum(0)
    for k in P:
        M[k] = b1 * M[k] + (1 - b1) * G[k]; S[k] = b2 * S[k] + (1 - b2) * G[k] ** 2
        P[k] -= lr * ((M[k] / (1 - b1 ** (t + 1))) / (np.sqrt(S[k] / (1 - b2 ** (t + 1))) + eps) + a_.wd * P[k])
_, lt = fwd(X[te]); pred = lt.argmax(1); ok = pred == y[te]
res = {"op": a_.op, "f": a_.f, "wd": a_.wd, "seed": a_.seed, "shuffle": a_.shuffle, "final_tr": cur["tr"][-1], "final_te": cur["te"][-1],
       "max_te": max(cur["te"]), "carry_te": float(ok[carry[te]].mean()), "nocarry_te": float(ok[~carry[te]].mean()),
       "size_te": {int(s): float(ok[size[te] == s].mean()) for s in sorted(set(size[te].tolist()))}, "curve": cur}
tag = f"{a_.op}_f{a_.f}_wd{a_.wd}_s{a_.seed}" + ("_shuf" if a_.shuffle else "") + (f"_h{a_.hid}" if a_.hid != 128 else "")
if a_.seed == 0 and a_.f == 0.5 and a_.wd > 0 and not a_.shuffle:
    # hop 2: student2 on student1's argmax over ALL pairs, scored vs truth on the pairs student1 never trained on
    _, la = fwd(X); y1 = la.argmax(1)
    P1 = {k: v.copy() for k, v in P.items()}
    rng2 = np.random.default_rng(100)
    P = {"W1": rng2.normal(0, 0.3, (2 * N, HID)).astype(np.float32), "b1": np.zeros(HID, np.float32), "W2": rng2.normal(0, 0.1, (HID, C)).astype(np.float32), "b2": np.zeros(C, np.float32)}
    M = {k: np.zeros_like(v) for k, v in P.items()}; S = {k: np.zeros_like(v) for k, v in P.items()}
    for t in range(min(a_.steps, 10000)):
        idx = rng2.choice(len(X), 512, replace=False) if a_.op in ("add", "mod") else np.arange(len(X))
        xb, yb = X[idx], y1[idx]; h, l = fwd(xb); p = np.exp(l - l.max(1, keepdims=True)); p /= p.sum(1, keepdims=True); p[np.arange(len(yb)), yb] -= 1; p /= len(yb)
        G = {"W2": h.T @ p, "b2": p.sum(0)}; dh = (p @ P["W2"].T) * (h > 0); G["W1"] = xb.T @ dh; G["b1"] = dh.sum(0)
        for k in P:
            M[k] = b1 * M[k] + (1 - b1) * G[k]; S[k] = b2 * S[k] + (1 - b2) * G[k] ** 2
            P[k] -= lr * ((M[k] / (1 - b1 ** (t + 1))) / (np.sqrt(S[k] / (1 - b2 ** (t + 1))) + eps) + a_.wd * P[k])
    _, l2 = fwd(X[te]); res["hop2_te_vs_truth"] = float((l2.argmax(1) == y[te]).mean()); res["hop1_te"] = float(ok.mean())
json.dump(res, open(f"{a_.out}/{tag}.json", "w"))
if snaps: np.savez_compressed(f"{a_.out}/{tag}_snaps.npz", **snaps)
print(tag, res["final_tr"], res["final_te"], res["max_te"])
