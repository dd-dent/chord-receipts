"""Rung 8f post hoc (not prereg'd): are phases within a bin MORE SPREAD than random? Observed mean R vs uniform-phase null with the same bin sizes."""
import json, numpy as np, unitlens as U, birthtrace2 as B2, birthtrace3 as T, birthtrace5 as F
N = 59; rng = np.random.default_rng(0); out = {}
for g, (tag, kind) in T.RUNS.items():
    z = np.load(T.D0 + tag + "_snaps.npz"); last = max(int(k.split("_")[0]) for k in z.files); P = {k: z[f"{last}_{k}"].astype(np.float32) for k in ("W1", "b1", "W2", "b2")}
    W = P["W1"].astype(float); ba, Ga, Sa = B2.colstats(W[:N]); bb, Gb, Sb = B2.colstats(W[N:]); L = (Ga >= .8) & (Sa >= .5) & (Gb >= .8) & (Sb >= .5) & (ba == bb)
    task = U.Task(2, N, False) if kind == "add" else U.Task(0, N, True); imp = U.importance(P, task); idx = np.where(L & (imp >= .05 * imp.max()))[0]; bins = {}
    for j in idx: bins.setdefault(int(ba[j]), []).append(F.phase(W[:N, j], ba[j]))
    sizes = [len(v) for v in bins.values() if len(v) >= 4]; obs = np.mean([F.rayleigh(np.array(v))[0] for v in bins.values() if len(v) >= 4])
    nulls = [np.mean([abs(np.exp(1j * rng.uniform(0, 2 * np.pi, n)).mean()) for n in sizes]) for _ in range(2000)]
    # gap statistic: min circular gap spread (evenness): mean of max gap between sorted phases
    def maxgap(v): s_ = np.sort(np.array(v) % (2 * np.pi)); d = np.diff(np.concatenate([s_, [s_[0] + 2 * np.pi]])); return d.max() * len(v) / (2 * np.pi)
    og = np.mean([maxgap(v) for v in bins.values() if len(v) >= 4]); ng = [np.mean([maxgap(rng.uniform(0, 2 * np.pi, n)) for n in sizes]) for _ in range(500)]
    out[g] = {"mean_R_obs": float(obs), "mean_R_null": float(np.mean(nulls)), "p_lower": float(np.mean(np.array(nulls) <= obs)), "maxgap_obs": float(og), "maxgap_null": float(np.mean(ng)), "p_gap_lower": float(np.mean(np.array(ng) <= og)), "n_bins": len(sizes)}
    print(g, out[g])
json.dump(out, open("results_arith/birth5_phase_null.json", "w"), indent=1)
