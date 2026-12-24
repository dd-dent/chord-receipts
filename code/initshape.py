#!/usr/bin/env python3
"""Rung 9i: the shape of the init. Trainer with separable dice (split / W1 / W2 / batch order) and init surgery.
python3 initshape.py run OUT      -> all arms of PREREG_INITSHAPE.md (4 procs)
python3 initshape.py check        -> base seed 3 must reproduce fewclock's T50 (9300)
Loop = fewclock.py's (modadd 59, f=.5, hid 128, AdamW lr 1e-3 wd 1, batch 512). With no overrides the dice are fewclock's exactly."""
import sys, os, json, time
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
N = 59; H = 128; STEPS = 30000
XS = np.arange(N); EPS1 = 0.3 * np.sqrt(4 / N); EPS2 = 0.1 * np.sqrt(4 / N)   # rms amplitude of one bin in the white init
PAIRS = np.array([(a, b) for a in range(N) for b in range(N)]); Y = (PAIRS[:, 0] + PAIRS[:, 1]) % N
X = np.zeros((N * N, 2 * N), np.float32); X[np.arange(N * N), PAIRS[:, 0]] = 1; X[np.arange(N * N), N + PAIRS[:, 1]] = 1
DENSE = sorted(set([0, 25, 50, 100, 200, 400, 800] + list(range(0, STEPS + 1, 200)))); SPARSE = [0, 100, 400, 1600, 6400, STEPS]

def wave(k, ph): return np.cos(2 * np.pi * k * XS / N + ph)

def dice(spec):
    """spec: seed + optional S/E/R/O (fresh dice for split / W1 / W2 / batch order), half (resample E and R for that half of the units),
    nudge {arm, dose} and ablate {bins: per-unit bin or -1}. Returns tr, te, W1, W2, batch_rng, meta."""
    s = spec["seed"]; rng = np.random.default_rng(s); perm = rng.permutation(N * N)
    W1 = rng.normal(0, 0.3, (2 * N, H)).astype(np.float32); W2 = rng.normal(0, 0.1, (H, N)).astype(np.float32); meta = {}
    if spec.get("S") is not None: perm = np.random.default_rng(20000 + 100 * s + spec["S"]).permutation(N * N)
    W1n = lambda e: np.random.default_rng(30000 + 100 * s + e).normal(0, 0.3, (2 * N, H)).astype(np.float32)
    W2n = lambda r: np.random.default_rng(40000 + 100 * s + r).normal(0, 0.1, (H, N)).astype(np.float32)
    if spec.get("E") is not None: W1 = W1n(spec["E"])
    if spec.get("R") is not None: W2 = W2n(spec["R"])
    if spec.get("half") is not None:   # crowd arm: units in the mask get fresh E and R, the rest keep theirs
        m = np.random.default_rng(50000 + s).permutation(H) < H // 2; m = m if spec["half"] == 0 else ~m
        W1[:, m] = W1n(7)[:, m]; W2[m] = W2n(7)[m]; meta["resampled"] = np.where(m)[0].tolist()
    if spec.get("O") is not None: rng = np.random.default_rng(10000 + 100 * s + spec["O"])
    if spec.get("nudge"):
        g = np.random.default_rng(60000 + s); units = np.sort(g.permutation(H)[:H // 2]); ks = g.integers(3, 30, len(units)); pa = g.uniform(0, 2 * np.pi, len(units)); pb = g.uniform(0, 2 * np.pi, len(units))
        arm, d = spec["nudge"]["arm"], spec["nudge"]["dose"]
        for j, k, a, b in zip(units, ks, pa, pb):
            if arm in "EMX": W1[:N, j] += d * EPS1 * wave(k, a); W1[N:, j] += d * EPS1 * wave(k, b)
            if arm in "RMX": W2[j] += d * EPS2 * wave(k, a + b + (np.pi if arm == "X" else 0) + np.deg2rad(spec["nudge"].get("delta", 0)))
        meta.update(units=units.tolist(), targets=ks.tolist())
    if spec.get("noise"):   # addendum 2: white noise on the whole init, sd = r x that matrix's init sd
        g = np.random.default_rng(70000 + 100 * s + spec.get("nrep", 0)); r = spec["noise"]
        W1 += (r * 0.3 * g.standard_normal(W1.shape)).astype(np.float32); W2 += (r * 0.1 * g.standard_normal(W2.shape)).astype(np.float32)
    if spec.get("ablate"):
        bins = spec["ablate"]; done = []
        for j, k in enumerate(bins):
            if k < 0: continue
            D = np.stack([wave(k, 0), wave(k, np.pi / 2)], 1); Pj = D @ np.linalg.pinv(D)
            W1[:N, j] -= (Pj @ W1[:N, j]).astype(np.float32); W1[N:, j] -= (Pj @ W1[N:, j]).astype(np.float32); W2[j] -= (Pj @ W2[j]).astype(np.float32); done.append(j)
        meta["ablated"] = done
    ntr = N * N // 2; return perm[:ntr], perm[ntr:], W1, W2, rng, meta

def train(spec, out):
    tag = spec["tag"]; tr, te, W1, W2, rng, meta = dice(spec); t0 = time.time()
    P = {"W1": W1, "b1": np.zeros(H, np.float32), "W2": W2, "b2": np.zeros(N, np.float32)}
    M = {k: np.zeros_like(v) for k, v in P.items()}; S = {k: np.zeros_like(v) for k, v in P.items()}; lr, b1, b2, eps, wd = 1e-3, 0.9, 0.999, 1e-8, 1.0
    fwd = lambda x: (lambda h: (h, h @ P["W2"] + P["b2"]))(np.maximum(x @ P["W1"] + P["b1"], 0))
    Xtr, ytr, Xte, yte = X[tr], Y[tr], X[te], Y[te]; cur = {"step": [], "tr": [], "te": []}; snaps = {}; when = set(DENSE if spec.get("dense") else SPARSE); ev = 100 if spec.get("dense") else 1000
    for t in range(STEPS + 1):
        if t % ev == 0:
            _, l1 = fwd(Xtr); _, l2 = fwd(Xte); cur["step"].append(t); cur["tr"].append(float((l1.argmax(1) == ytr).mean())); cur["te"].append(float((l2.argmax(1) == yte).mean()))
        if t in when: snaps.update({f"{t}_{k}": v.copy() for k, v in P.items()})
        if t == STEPS: break
        idx = rng.choice(len(tr), 512, replace=False); xb, yb = Xtr[idx], ytr[idx]
        h, l = fwd(xb); p = np.exp(l - l.max(1, keepdims=True)); p /= p.sum(1, keepdims=True); p[np.arange(len(yb)), yb] -= 1; p /= len(yb)
        G = {"W2": h.T @ p, "b2": p.sum(0)}; dh = (p @ P["W2"].T) * (h > 0); G["W1"] = xb.T @ dh; G["b1"] = dh.sum(0)
        for k in P:
            M[k] = b1 * M[k] + (1 - b1) * G[k]; S[k] = b2 * S[k] + (1 - b2) * G[k] ** 2
            P[k] -= lr * ((M[k] / (1 - b1 ** (t + 1))) / (np.sqrt(S[k] / (1 - b2 ** (t + 1))) + eps) + wd * P[k])
    te_ = np.array(cur["te"]); T50 = int(np.array(cur["step"])[np.argmax(te_ >= .5)]) if (te_ >= .5).any() else None
    json.dump({"spec": spec, "meta": meta, "curve": cur, "final_te": cur["te"][-1], "T50": T50, "tr": tr.tolist(), "wall_s": time.time() - t0}, open(f"{out}/{tag}.json", "w"))
    np.savez_compressed(f"{out}/{tag}_snaps.npz", **snaps); return tag, cur["te"][-1], T50, round(time.time() - t0)

def arms_stage1():
    A = [{"tag": f"base_s{s}", "seed": s, "dense": True} for s in (3, 4, 5)] + [{"tag": f"fresh_s{s}", "seed": s, "dense": True} for s in (6, 7, 8)]
    for s in (3, 4, 5):
        for i in (0, 1):
            A += [{"tag": f"O{i}_s{s}", "seed": s, "O": i}, {"tag": f"S{i}_s{s}", "seed": s, "S": i}, {"tag": f"R{i}_s{s}", "seed": s, "R": i}, {"tag": f"E{i}_s{s}", "seed": s, "E": i}, {"tag": f"C{i}_s{s}", "seed": s, "half": i}]
        A.append({"tag": f"SRO_s{s}", "seed": s, "S": 5, "R": 5, "O": 5})
    for s in (3, 4):
        for arm in "EMXR":
            for d in (0.5, 1, 2, 4): A.append({"tag": f"N{arm}{d:g}_s{s}", "seed": s, "nudge": {"arm": arm, "dose": d}})
    return A

def solo(seed, out, steps=6400):
    """128 one-unit nets side by side: unit j sees only its own logits h_j * W2[j] + b2[j]. Same dice as the base run."""
    tr, te, W1, W2, rng, _ = dice({"seed": seed}); P = {"W1": W1, "b1": np.zeros(H, np.float32), "W2": W2, "b2": np.zeros((H, N), np.float32)}
    M = {k: np.zeros_like(v) for k, v in P.items()}; S = {k: np.zeros_like(v) for k, v in P.items()}; lr, b1, b2, eps, wd = 1e-3, 0.9, 0.999, 1e-8, 1.0; Xtr, ytr = X[tr], Y[tr]; snaps = {}
    for t in range(steps + 1):
        if t in (0, 100, 400, 800, 1600, 3200, 6400): snaps.update({f"{t}_{k}": v.copy() for k, v in P.items()})
        if t == steps: break
        idx = rng.choice(len(tr), 512, replace=False); xb, yb = Xtr[idx], ytr[idx]; h = np.maximum(xb @ P["W1"] + P["b1"], 0)
        l = h[:, :, None] * P["W2"][None] + P["b2"][None]; p = np.exp(l - l.max(2, keepdims=True)); p /= p.sum(2, keepdims=True); p[np.arange(len(yb)), :, yb] -= 1; p /= len(yb)
        dh = (p * P["W2"][None]).sum(2) * (h > 0); G = {"W2": (h[:, :, None] * p).sum(0), "b2": p.sum(0), "W1": xb.T @ dh, "b1": dh.sum(0)}
        for k in P:
            M[k] = b1 * M[k] + (1 - b1) * G[k]; S[k] = b2 * S[k] + (1 - b2) * G[k] ** 2
            P[k] -= lr * ((M[k] / (1 - b1 ** (t + 1))) / (np.sqrt(S[k] / (1 - b2 ** (t + 1))) + eps) + wd * P[k])
    np.savez_compressed(f"{out}/solo_s{seed}_snaps.npz", **snaps); return seed
def _solo(a): return solo(*a)
def _go(a): return train(*a)
def run(out, specs):
    from multiprocessing import Pool
    os.makedirs(out, exist_ok=True); specs = [s for s in specs if not os.path.exists(f"{out}/{s['tag']}.json")]
    with Pool(4) as p:
        for r in p.imap_unordered(_go, [(s, out) for s in specs]): print(*r, flush=True)

if __name__ == "__main__":
    if sys.argv[1] == "check":
        global_steps = STEPS; r = train({"tag": "check_s3", "seed": 3, "dense": True}, "/tmp"); print(r); assert r[2] == 9300, "T50 does not reproduce rung 8d"
    elif sys.argv[1] == "run": run(sys.argv[2], arms_stage1())
    elif sys.argv[1] == "phase":    # addendum: readout phase tuning curve at dose 2
        run(sys.argv[2], [{"tag": f"P{dl}_s{s}", "seed": s, "nudge": {"arm": "M", "dose": 2, "delta": dl}} for s in (3, 4) for dl in range(0, 360, 45)])
    elif sys.argv[1] == "solo":     # addendum: every unit trained alone (its own softmax), same init, split and batch order
        from multiprocessing import Pool
        with Pool(4) as p: print(p.map(_solo, [(s, sys.argv[2]) for s in (3, 4, 5, 6, 7, 8)]))
    elif sys.argv[1] == "noise":
        run(sys.argv[2], [{"tag": f"W{r:g}_s{s}", "seed": s, "noise": r} for s in (3, 4, 5) for r in (0.003, 0.01, 0.03, 0.1, 0.3, 1.0)])
    elif sys.argv[1] == "ablate":   # stage 2: needs the base runs' final bins (written by initshape_an.py)
        ab = json.load(open(sys.argv[3])); run(sys.argv[2], [{"tag": f"Z_s{s}", "seed": int(s), "ablate": bins} for s, bins in ab.items()])
