"""Rung 8f: phase coherence per bin and k/2k mass coupling at the final (80k) snapshot. See PREREG_BIRTH5.md."""
import json, numpy as np
import unitlens as U, birthtrace as B, birthtrace2 as B2, birthtrace3 as T
N = 59; x = np.arange(N)
def phase(col, b):
    D = np.stack([np.ones(N), np.cos(2 * np.pi * b * x / N), np.sin(2 * np.pi * b * x / N)], 1); c = np.linalg.lstsq(D, col, rcond=None)[0]; return np.arctan2(-c[2], c[1])
def rayleigh(ph):
    n = len(ph); R = abs(np.exp(1j * ph).mean()); Z = n * R * R; p = np.exp(np.sqrt(1 + 4 * n + 4 * (n * n - (n * R) ** 2)) - (1 + 2 * n)); return R, min(1.0, p)
def run(g, tag, kind):
    z = np.load(T.D0 + tag + "_snaps.npz"); last = max(int(k.split("_")[0]) for k in z.files); P = {k: z[f"{last}_{k}"].astype(np.float32) for k in ("W1", "b1", "W2", "b2")}
    W = P["W1"].astype(float); ba, Ga, Sa = B2.colstats(W[:N]); bb, Gb, Sb = B2.colstats(W[N:]); L = (Ga >= .8) & (Sa >= .5) & (Gb >= .8) & (Sb >= .5) & (ba == bb)
    task = U.Task(2, N, False) if kind == "add" else U.Task(0, N, True); imp = U.importance(P, task); act = imp >= .05 * imp.max(); idx = np.where(L & act)[0]
    ph = {j: phase(W[:N, j], ba[j]) for j in idx}; bins = {}
    for j in idx: bins.setdefault(int(ba[j]), []).append(j)
    rows = []
    for k, js in bins.items():
        if len(js) >= 4: R, p = rayleigh(np.array([ph[j] for j in js])); rows.append((k, len(js), R, p))
    mass = {k: float(sum(imp[j] for j in js)) for k, js in bins.items()}
    def fold(v): v = v % N; return min(v, N - v) if kind == "mod" else v
    ks = [k for k in range(1, 15)]; m1 = np.array([mass.get(k, 0.0) for k in ks]); m2 = np.array([mass.get(fold(2 * k), 0.0) for k in ks])
    nR = np.array([ (len(bins[k]) * np.mean([0]) if False else 0) for k in ks])
    coh = {k: (len(bins[k]) * rayleigh(np.array([ph[j] for j in bins[k]]))[0]) if k in bins and len(bins[k]) >= 2 else 0.0 for k in ks}; cv = np.array([coh[k] for k in ks]); hi = cv >= np.median(cv)
    r = {"kind": kind, "n_locked_active": int(len(idx)), "bins_ge4": len(rows), "frac_sig": float(np.mean([p < .05 for k, n, R, p in rows])) if rows else None,
         "median_R": float(np.median([R for k, n, R, p in rows])) if rows else None, "median_n": float(np.median([n for k, n, R, p in rows])) if rows else None,
         "spearman_k_2k": B.spearman(m1, m2), "spearman_k_2k_coherent": B.spearman(m1[hi], m2[hi]) if hi.sum() > 3 else None, "spearman_k_2k_incoherent": B.spearman(m1[~hi], m2[~hi]) if (~hi).sum() > 3 else None}
    return r
if __name__ == "__main__":
    out = {}
    for g, (tag, kind) in T.RUNS.items(): out[g] = run(g, tag, kind); print(g, out[g])
    json.dump(out, open("results_arith/birth5.json", "w"), indent=1)
