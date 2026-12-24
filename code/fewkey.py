#!/usr/bin/env python3
"""Rung 7: can a few-frequency modadd net be reached? python3 fewclock.py OUT mode seed [--lam L] [--steps N] [--kfreq 5] [--hid 128]
mode: rand (random init, same split/init draws as arith.py) | plant (hand-planted kfreq-clock net, readout ridge-fit on the TRAIN half, then trained on).
--lam: group-lasso frequency-count penalty lam * sum_{k=1..29} ||DFT_k(E_a, E_b)||_2 (norm over units and both embeddings), added to the CE gradient before AdamW.
Task: (a+b) mod 59, a,b in [0,58], f=.5, wd 1.0, AdamW lr 1e-3, batch 512 (arith.py's loop)."""
import sys, json, os, argparse
import numpy as np
N = 59
def dft_pen(E, lam):
    """E: (2N,H) = [E_a;E_b]. returns penalty value, gradient. Integer-bin DFT, bins 1..29, shared norm over units and both embeddings."""
    x = np.arange(N); k = np.arange(1, 30)[:, None]; F = np.exp(-2j * np.pi * k * x[None] / N)
    Ea, Eb = E[:N].astype(np.float64), E[N:].astype(np.float64); ca, cb = F @ Ea, F @ Eb
    nk = np.sqrt((np.abs(ca) ** 2).sum(1) + (np.abs(cb) ** 2).sum(1) + 1e-12)[:, None]
    g = np.concatenate([np.real(F.conj().T @ (ca / nk)), np.real(F.conj().T @ (cb / nk))], 0)
    return lam * float(nk.sum()), (lam * g).astype(np.float32)
def build(mode, seed, hid, kfreq, task_split=0.5, ridge=1e-2):
    pairs = [(a, b) for a in range(N) for b in range(N)]
    y = np.array([(a + b) % N for a, b in pairs]); X = np.zeros((len(pairs), 2 * N), np.float32)
    for i, (a, b) in enumerate(pairs): X[i, a] = 1; X[i, N + b] = 1
    rng = np.random.default_rng(seed); perm = rng.permutation(len(pairs)); ntr = int(task_split * len(pairs)); tr, te = perm[:ntr], perm[ntr:]
    P = {"W1": rng.normal(0, 0.3, (2 * N, hid)).astype(np.float32), "b1": np.zeros(hid, np.float32),
         "W2": rng.normal(0, 0.1, (hid, N)).astype(np.float32), "b2": np.zeros(N, np.float32)}
    if mode == "plant":
        prng = np.random.default_rng(1000 + seed); freqs = np.array([int(v) for v in os.environ["FREQS"].split(",")]); xs = np.arange(N); E = np.zeros((2 * N, hid), np.float32)
        for j in range(hid):
            k = freqs[j % kfreq]; ph = prng.uniform(0, 2 * np.pi); E[:N, j] = np.cos(2 * np.pi * k * xs / N + ph); E[N:, j] = np.cos(2 * np.pi * k * xs / N + ph)
        P["W1"] = E; P["b1"] = np.zeros(hid, np.float32)
        h = np.maximum(X @ E, 0); Y = np.eye(N)[y]; P["W2"] = np.linalg.solve(h[tr].T @ h[tr] + ridge * np.eye(hid), h[tr].T @ Y[tr]).astype(np.float32); P["b2"] = np.zeros(N, np.float32)
        P["_freqs"] = freqs
    return X, y, tr, te, P, rng
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("mode"); ap.add_argument("seed", type=int)
    ap.add_argument("--lam", type=float, default=0.0); ap.add_argument("--steps", type=int, default=40000); ap.add_argument("--kfreq", type=int, default=5)
    ap.add_argument("--hid", type=int, default=128); ap.add_argument("--snap-every", type=int, default=2500); ap.add_argument("--wd", type=float, default=1.0); ap.add_argument("--ridge", type=float, default=1e-2); ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--warmup", type=int, default=0)
    a_ = ap.parse_args(); os.makedirs(a_.out, exist_ok=True)
    X, y, tr, te, P, rng = build(a_.mode, a_.seed, a_.hid, a_.kfreq, ridge=a_.ridge); freqs = P.pop("_freqs", None)
    M = {k: np.zeros_like(v) for k, v in P.items()}; S = {k: np.zeros_like(v) for k, v in P.items()}; lr0, b1, b2, eps = a_.lr, 0.9, 0.999, 1e-8
    fwd = lambda x: (lambda h: (h, h @ P["W2"] + P["b2"]))(np.maximum(x @ P["W1"] + P["b1"], 0))
    cur = {"step": [], "tr": [], "te": []}; snaps = {}
    for t in range(a_.steps + 1):
        if t % 100 == 0:
            _, l1 = fwd(X[tr]); _, l2 = fwd(X[te]); cur["step"].append(t); cur["tr"].append(float((l1.argmax(1) == y[tr]).mean())); cur["te"].append(float((l2.argmax(1) == y[te]).mean()))
        if t % a_.snap_every == 0: snaps.update({f"{t}_{k}": v.astype(np.float16) for k, v in P.items()})
        if t == a_.steps: break
        idx = rng.choice(len(tr), 512, replace=False); xb, yb = X[tr][idx], y[tr][idx]
        h, l = fwd(xb); p = np.exp(l - l.max(1, keepdims=True)); p /= p.sum(1, keepdims=True); p[np.arange(len(yb)), yb] -= 1; p /= len(yb)
        G = {"W2": h.T @ p, "b2": p.sum(0)}; dh = (p @ P["W2"].T) * (h > 0); G["W1"] = xb.T @ dh; G["b1"] = dh.sum(0)
        if a_.lam > 0: G["W1"] = G["W1"] + dft_pen(P["W1"], a_.lam)[1]
        lr = lr0 * min(1.0, (t + 1) / a_.warmup) if a_.warmup else lr0
        for k in P:
            M[k] = b1 * M[k] + (1 - b1) * G[k]; S[k] = b2 * S[k] + (1 - b2) * G[k] ** 2
            P[k] -= lr * ((M[k] / (1 - b1 ** (t + 1))) / (np.sqrt(S[k] / (1 - b2 ** (t + 1))) + eps) + a_.wd * P[k])
    tag = os.environ.get("FKTAG", "") + f"{a_.mode}{a_.kfreq if a_.mode == 'plant' else ''}_lam{a_.lam:g}_s{a_.seed}" + (f"_h{a_.hid}" if a_.hid != 128 else "") + (f"_wd{a_.wd:g}" if a_.wd != 1.0 else "") + (f"_r{a_.ridge:g}" if a_.ridge != 1e-2 else "") + (f"_lr{a_.lr:g}" if a_.lr != 1e-3 else "") + (f"_wu{a_.warmup}" if a_.warmup else "")
    json.dump({"mode": a_.mode, "seed": a_.seed, "lam": a_.lam, "steps": a_.steps, "kfreq": a_.kfreq, "freqs": None if freqs is None else freqs.tolist(), "curve": cur, "final_te": cur["te"][-1], "final_tr": cur["tr"][-1]}, open(f"{a_.out}/{tag}.json", "w"))
    np.savez_compressed(f"{a_.out}/{tag}_snaps.npz", **snaps); print(tag, cur["tr"][-1], cur["te"][-1])
if __name__ == "__main__": main()
