#!/usr/bin/env python3
"""Rung 9j: widen rung 9i. The same separable dice, whispers and ablation on three new conditions:
  m64  modadd 59, 64 hidden, f=.5      m256  modadd 59, 256 hidden, f=.5      add  plain a+b (a,b in 2..60, 117 classes), 128 hidden, f=.7
python3 initwide.py check            -> add seed 1 must reproduce rung 8c/8d's T50 (6900)
python3 initwide.py run OUT          -> stage 1 (all arms but the ablation), 4 procs
python3 initwide.py ablate OUT       -> stage 2 (needs stage 1's base runs)
python3 initwide.py score OUT        -> results_arith/initwide.json
Loop = initshape.py's (AdamW lr 1e-3 wd 1, batch 512, 30k steps). Definitions and bets: PREREG_INITWIDE.md."""
import sys, os, json, time
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
N = 59; STEPS = 30000; XS = np.arange(N)
CFG = {"m64": dict(op="mod", H=64, f=.5, seeds=(3, 4, 5)), "m256": dict(op="mod", H=256, f=.5, seeds=(3, 4, 5)), "add": dict(op="add", H=128, f=.7, seeds=(1, 2, 3))}
PAIRS = np.array([(a, b) for a in range(N) for b in range(N)])
X = np.zeros((N * N, 2 * N), np.float32); X[np.arange(N * N), PAIRS[:, 0]] = 1; X[np.arange(N * N), N + PAIRS[:, 1]] = 1
def labels(op): s = PAIRS[:, 0] + PAIRS[:, 1]; return (s % N, N) if op == "mod" else (s, 2 * N - 1)   # add: class index = (a-2)+(b-2), 117 classes
def wave(k, ph, n=N): return np.cos(2 * np.pi * k * np.arange(n) / N + ph)

def dice(spec):
    c = CFG[spec["cfg"]]; H = c["H"]; Y, C = labels(c["op"]); s = spec["seed"]; rng = np.random.default_rng(s); perm = rng.permutation(N * N)
    W1 = rng.normal(0, 0.3, (2 * N, H)).astype(np.float32); W2 = rng.normal(0, 0.1, (H, C)).astype(np.float32); meta = {}
    EPS1 = 0.3 * np.sqrt(4 / N); EPS2 = 0.1 * np.sqrt(4 / C)
    if spec.get("S") is not None: perm = np.random.default_rng(20000 + 100 * s + spec["S"]).permutation(N * N)
    W1n = lambda e: np.random.default_rng(30000 + 100 * s + e).normal(0, 0.3, (2 * N, H)).astype(np.float32)
    W2n = lambda r: np.random.default_rng(40000 + 100 * s + r).normal(0, 0.1, (H, C)).astype(np.float32)
    if spec.get("E") is not None: W1 = W1n(spec["E"])
    if spec.get("R") is not None: W2 = W2n(spec["R"])
    if spec.get("half") is not None:
        m = np.random.default_rng(50000 + s).permutation(H) < H // 2; m = m if spec["half"] == 0 else ~m
        W1[:, m] = W1n(7)[:, m]; W2[m] = W2n(7)[m]; meta["resampled"] = np.where(m)[0].tolist()
    if spec.get("O") is not None: rng = np.random.default_rng(10000 + 100 * s + spec["O"])
    if spec.get("nudge"):
        g = np.random.default_rng(60000 + s); units = np.sort(g.permutation(H)[:H // 2]); ks = g.integers(3, 30, len(units)); pa = g.uniform(0, 2 * np.pi, len(units)); pb = g.uniform(0, 2 * np.pi, len(units))
        arm, d = spec["nudge"]["arm"], spec["nudge"]["dose"]
        for j, k, a, b in zip(units, ks, pa, pb):
            if arm in "EMX": W1[:N, j] += d * EPS1 * wave(k, a); W1[N:, j] += d * EPS1 * wave(k, b)
            if arm in "MX": W2[j] += d * EPS2 * wave(k, a + b + (np.pi if arm == "X" else 0), C)
        meta.update(units=units.tolist(), targets=ks.tolist())
    if spec.get("ablate"):
        done = []
        for j, k in enumerate(spec["ablate"]):
            if k < 0: continue
            D = np.stack([wave(k, 0), wave(k, np.pi / 2)], 1); Pj = D @ np.linalg.pinv(D); Dc = np.stack([wave(k, 0, C), wave(k, np.pi / 2, C)], 1); Pc = Dc @ np.linalg.pinv(Dc)
            W1[:N, j] -= (Pj @ W1[:N, j]).astype(np.float32); W1[N:, j] -= (Pj @ W1[N:, j]).astype(np.float32); W2[j] -= (Pc @ W2[j]).astype(np.float32); done.append(j)
        meta["ablated"] = done
    ntr = int(c["f"] * N * N); return perm[:ntr], perm[ntr:], W1, W2, rng, meta, Y, C, H

def train(spec, out):
    tag = spec["tag"]; tr, te, W1, W2, rng, meta, Y, C, H = dice(spec); t0 = time.time()
    P = {"W1": W1, "b1": np.zeros(H, np.float32), "W2": W2, "b2": np.zeros(C, np.float32)}; W0 = {k: v.copy() for k, v in P.items()}
    M = {k: np.zeros_like(v) for k, v in P.items()}; S = {k: np.zeros_like(v) for k, v in P.items()}; lr, b1, b2, eps, wd = 1e-3, 0.9, 0.999, 1e-8, 1.0
    fwd = lambda x: (lambda h: (h, h @ P["W2"] + P["b2"]))(np.maximum(x @ P["W1"] + P["b1"], 0))
    Xtr, ytr, Xte, yte = X[tr], Y[tr], X[te], Y[te]; cur = {"step": [], "te": []}; ev = 100 if spec.get("dense") else 1000
    for t in range(STEPS + 1):
        if t % ev == 0: _, l2 = fwd(Xte); cur["step"].append(t); cur["te"].append(float((l2.argmax(1) == yte).mean()))
        if t == STEPS: break
        idx = rng.choice(len(tr), 512, replace=False); xb, yb = Xtr[idx], ytr[idx]
        h, l = fwd(xb); p = np.exp(l - l.max(1, keepdims=True)); p /= p.sum(1, keepdims=True); p[np.arange(len(yb)), yb] -= 1; p /= len(yb)
        G = {"W2": h.T @ p, "b2": p.sum(0)}; dh = (p @ P["W2"].T) * (h > 0); G["W1"] = xb.T @ dh; G["b1"] = dh.sum(0)
        for k in P:
            M[k] = b1 * M[k] + (1 - b1) * G[k]; S[k] = b2 * S[k] + (1 - b2) * G[k] ** 2
            P[k] -= lr * ((M[k] / (1 - b1 ** (t + 1))) / (np.sqrt(S[k] / (1 - b2 ** (t + 1))) + eps) + wd * P[k])
    te_ = np.array(cur["te"]); T50 = int(np.array(cur["step"])[np.argmax(te_ >= .5)]) if (te_ >= .5).any() else None
    json.dump({"spec": spec, "meta": meta, "curve": cur, "final_te": cur["te"][-1], "T50": T50, "wall_s": time.time() - t0}, open(f"{out}/{tag}.json", "w"))
    np.savez_compressed(f"{out}/{tag}_snaps.npz", **{f"0_{k}": v for k, v in W0.items()}, **{f"{STEPS}_{k}": v for k, v in P.items()}); return tag, cur["te"][-1], T50, round(time.time() - t0)

def arms():
    A = []
    for cf, c in CFG.items():
        for i, s in enumerate(c["seeds"]):
            t = lambda n: f"{cf}_{n}_s{s}"; A.append({"tag": t("base"), "cfg": cf, "seed": s})
            for r in (0, 1): A += [{"tag": t(f"O{r}"), "cfg": cf, "seed": s, "O": r}, {"tag": t(f"S{r}"), "cfg": cf, "seed": s, "S": r}, {"tag": t(f"R{r}"), "cfg": cf, "seed": s, "R": r}, {"tag": t(f"C{r}"), "cfg": cf, "seed": s, "half": r}]
            A += [{"tag": t("E0"), "cfg": cf, "seed": s, "E": 0}, {"tag": t("SRO"), "cfg": cf, "seed": s, "S": 5, "R": 5, "O": 5}]
            if i < 2: A += [{"tag": t(f"N{a}2"), "cfg": cf, "seed": s, "nudge": {"arm": a, "dose": 2}} for a in "MXE"]
    return A

# ---- scoring
def lens(W1):
    import birthtrace2 as B2
    W = W1.astype(np.float64); ba, Ga, Sa = B2.colstats(W[:N]); bb, Gb, Sb = B2.colstats(W[N:]); return ba, (Ga >= .8) & (Sa >= .5) & (Gb >= .8) & (Sb >= .5) & (ba == bb)
_fin = {}
def fin(D, tag):
    if tag not in _fin:
        j = json.load(open(f"{D}/{tag}.json")); z = np.load(f"{D}/{tag}_snaps.npz"); W1, b1, W2 = z[f"{STEPS}_W1"], z[f"{STEPS}_b1"], z[f"{STEPS}_W2"]
        ba, L = lens(W1); imp = np.maximum(X @ W1 + b1, 0).mean(0) * np.abs(W2).sum(1); _fin[tag] = (ba, L & (imp >= .05 * imp.max()), j)
    return _fin[tag]
def retention(D, base, arm, mask=None):
    b0, l0, j0 = fin(D, base); b1, l1, j1 = fin(D, arm); m = l0 & l1 if mask is None else l0 & l1 & mask; n = int(m.sum()); rng = np.random.default_rng(0)
    if n < 5: return {"ret": None, "n": n, "te": j1["final_te"]}
    return {"ret": float((b0[m] == b1[m]).mean()), "null": float(np.mean([(b0[m] == rng.permutation(b1[m])).mean() for _ in range(200)])), "n": n, "te": j1["final_te"]}
def score(D):
    out = {}
    for cf, c in CFG.items():
        H = c["H"]; o = out[cf] = {"base": {}, "arms": {}, "whisper": {}, "ablate": {}}
        for i, s in enumerate(c["seeds"]):
            base = f"{cf}_base_s{s}"; ba, L, j = fin(D, base); o["base"][s] = {"final_te": j["final_te"], "T50": j["T50"], "locked_active": int(L.sum()), "bins_used": int(len(set(ba[L].tolist()))), "wall_s": j["wall_s"]}
            for a in ("O0", "O1", "S0", "S1", "R0", "R1", "E0", "SRO"): o["arms"].setdefault(a[0] if a != "SRO" else "SRO", {}).setdefault(s, []).append(retention(D, base, f"{cf}_{a}_s{s}"))
            for r in (0, 1):
                jj = json.load(open(f"{D}/{cf}_C{r}_s{s}.json")); m = np.zeros(H, bool); m[jj["meta"]["resampled"]] = True
                o["arms"].setdefault("C_kept", {}).setdefault(s, []).append(retention(D, base, f"{cf}_C{r}_s{s}", ~m)); o["arms"].setdefault("C_new", {}).setdefault(s, []).append(retention(D, base, f"{cf}_C{r}_s{s}", m))
            if i < 2:
                for a in "MXE":
                    tag = f"{cf}_N{a}2_s{s}"; b1, l1, j1 = fin(D, tag); u = np.array(j1["meta"]["units"]); k = np.array(j1["meta"]["targets"]); ok = l1[u]
                    o["whisper"].setdefault(a, {})[s] = {"captured_of_locked": float((b1[u][ok] == k[ok]).mean()) if ok.any() else None, "captured_of_all": float(((b1[u] == k) & ok).mean()), "n_locked": int(ok.sum()), "te": j1["final_te"]}
            if os.path.exists(f"{D}/{cf}_Z_s{s}.json"):
                jz = json.load(open(f"{D}/{cf}_Z_s{s}.json")); m = np.zeros(H, bool); m[jz["meta"]["ablated"]] = True
                o["ablate"][s] = {"ablated": retention(D, base, f"{cf}_Z_s{s}", m), "untouched": retention(D, base, f"{cf}_Z_s{s}", ~m)}
    json.dump(out, open("results_arith/initwide.json", "w"), indent=1); return out

def _go(a): return train(*a)
def run(out, specs):
    from multiprocessing import Pool
    os.makedirs(out, exist_ok=True); specs = [s for s in specs if not os.path.exists(f"{out}/{s['tag']}.json")]
    with Pool(4) as p:
        for r in p.imap_unordered(_go, [(s, out) for s in specs]): print(*r, flush=True)

if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "check": r = train({"tag": "widecheck_add_s1", "cfg": "add", "seed": 1, "dense": True}, "/tmp"); print(r); assert r[2] == 6900, "add seed 1 T50 does not reproduce rung 8d"
    elif cmd == "run": run(sys.argv[2], arms())
    elif cmd == "ablate":   # for half the units that are locked and active in the base run (every other one, by index), project the fated bin out of a-col, b-col and readout row
        D = sys.argv[2]; specs = []
        for cf, c in CFG.items():
            for s in c["seeds"]:
                ba, L, _ = fin(D, f"{cf}_base_s{s}"); idx = np.where(L)[0][::2]; bins = np.full(c["H"], -1); bins[idx] = ba[idx]; specs.append({"tag": f"{cf}_Z_s{s}", "cfg": cf, "seed": s, "ablate": bins.tolist()})
        run(D, specs)
    elif cmd == "score":
        o = score(sys.argv[2]); mean = lambda L: (lambda v: round(float(np.mean(v)), 3) if v else None)([x["ret"] for x in L if x["ret"] is not None])
        for cf in o:
            print(cf, {s: (round(b["final_te"], 3), b["T50"], b["locked_active"], b["bins_used"]) for s, b in o[cf]["base"].items()})
            for a, d in o[cf]["arms"].items(): print("  ", a, {s: [None if x["ret"] is None else round(x["ret"], 2) for x in v] for s, v in d.items()}, "mean", mean([x for v in d.values() for x in v]))
            for a, d in o[cf]["whisper"].items(): print("   whisper", a, {s: (None if v["captured_of_locked"] is None else round(v["captured_of_locked"], 2), round(v["captured_of_all"], 2), v["n_locked"]) for s, v in d.items()})
            for s, d in o[cf]["ablate"].items(): print("   Z", s, "ablated", d["ablated"]["ret"], d["ablated"]["n"], "untouched", d["untouched"]["ret"], d["untouched"]["n"])
