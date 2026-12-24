"""Rung 8d exploratory (post hoc, not prereg'd): permutation null for init alignment -> birth. Shuffle which unit's final bin each init column is scored against."""
import json, numpy as np, unitlens as U, birthtrace as B, birthtrace2 as B2, birthtrace3 as T
N = 59; out = {}
for g, (tag, kind) in T.RUNS.items():
    z = np.load(T.D0 + tag + "_snaps.npz"); st = np.array(sorted({int(k.split("_")[0]) for k in z.files})); H = 128
    Ls = []; BA = []; 
    GA = np.zeros((len(st), H)); SA = GA.copy(); GB = GA.copy(); SB = GA.copy(); BAm = np.zeros((len(st), H), int); BBm = BAm.copy()
    for i, s in enumerate(st):
        W = z[f"{s}_W1"].astype(float); BAm[i], GA[i], SA[i] = B2.colstats(W[:N]); BBm[i], GB[i], SB[i] = B2.colstats(W[N:])
    L = (GA >= .8) & (SA >= .5) & (GB >= .8) & (SB >= .5) & (BAm == BBm); fin = BAm[-1]
    task = U.Task(2, N, False) if kind == "add" else U.Task(0, N, True)
    P = {k: z[f"{st[-1]}_{k}"].astype(np.float32) for k in ("W1", "b1", "W2", "b2")}; imp = U.importance(P, task); act = np.where(imp >= .05 * imp.max())[0]
    bi = B2.stable_from((L & (BAm == fin[None]))[:, act]); m = bi >= 0; born = act[m]; bs = st[bi[m]]
    W0 = z["0_W1"].astype(float); rng = np.random.default_rng(0)
    def stat(finb):
        al = np.array([(T.r2_at(W0[:N, j], finb[j]) + T.r2_at(W0[N:, j], finb[j])) / 2 for j in born]); return B.spearman(bs, -al), float(al.mean())
    real = stat(fin); nulls = []
    for _ in range(200):
        pf = fin.copy(); pf[born] = rng.permutation(fin[born]); nulls.append(stat(pf))
    ns = np.array([a for a, b in nulls]); nm = np.array([b for a, b in nulls])
    # importance confound: does importance-at-end predict birth? (rung 8b: no) and align vs importance
    out[g] = {"spearman_real": real[0], "null_mean": float(ns.mean()), "null_sd": float(ns.std()), "null_max": float(ns.max()), "align_real": real[1], "align_null_mean": float(nm.mean()), "spearman_align_vs_imp": B.spearman(np.array([(T.r2_at(W0[:N, j], fin[j]) + T.r2_at(W0[N:, j], fin[j])) / 2 for j in born]), imp[born]), "spearman_birth_negimp": B.spearman(bs, -imp[born])}
    print(g, out[g])
json.dump(out, open("results_arith/birth3_null.json", "w"), indent=1)
