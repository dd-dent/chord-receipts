"""Rung 9i addendum 3: the chord assembling over steps. python3 initshape_steps.py D [fig.png]"""
import sys, json, numpy as np, initshape as I, initshape_an as A, birthtrace as B, birthtrace2 as B2
N, H = I.N, I.H; FT = A.FT; D = sys.argv[1]; runs6 = [f"base_s{s}" for s in (3, 4, 5)] + [f"fresh_s{s}" for s in (6, 7, 8)]
def trace(tag):
    ba, LA, j, z = A.fin(tag); st = np.array(sorted({int(k.split("_")[0]) for k in z.files})); idx = np.where(LA)[0]; T = len(st); n = len(idx)
    Sa = np.zeros((T, 27, n)); Sb = Sa.copy(); Sc = Sa.copy(); CD = Sa.copy(); AB0 = None; L = np.zeros((T, n), bool)
    for i, s in enumerate(st):
        W1 = z[f"{s}_W1"].astype(np.float64); W2 = z[f"{s}_W2"].astype(np.float64); a, b, c = FT @ W1[:N][:, idx], FT @ W1[N:][:, idx], FT @ W2[idx].T
        for S, x in ((Sa, a), (Sb, b), (Sc, c)): p = np.abs(x) ** 2; S[i] = p / p.sum(0)
        CD[i] = np.cos(np.angle(a * b * np.conj(c)));
        if i == 0: AB0 = (np.abs(a) * np.abs(b)).argmax(0)
        bb, ll = A.lens(z[f"{s}_W1"]); L[i] = ll[idx] & (bb[idx] == ba[idx])
    return st, idx, ba[idx] - 3, Sa, Sb, Sc, CD, AB0, L
def first(ok, st): i = B2.stable_from(ok); return np.where(i >= 0, st[np.clip(i, 0, None)], -1)
out = {}; pool = {"pl_before_loud": [], "ab_gap": []}; keep = {}
for tag in runs6:
    st, idx, f, Sa, Sb, Sc, CD, AB0, L = trace(tag); n = len(idx); ar = np.arange(n); keep[tag] = (st, f, Sa, Sb, Sc, CD, L)
    ev = {"A": first(Sa.argmax(1) == f[None], st), "B": first(Sb.argmax(1) == f[None], st), "C": first(Sc.argmax(1) == f[None], st), "phase": first(CD[:, f, ar] >= .9, st), "loud": first(Sa[:, f, ar] >= .5, st), "birth": first(L, st)}
    lead = Sa.argmax(1); iA = B2.stable_from(lead == f[None]); nlead = np.array([len(set(lead[:max(iA[u], 0) + 1, u].tolist()) - {f[u]}) for u in range(n)])
    kept = AB0 == f; cd0 = CD[0, AB0, ar]; ok = (ev["phase"] >= 0) & (ev["loud"] >= 0); okab = (ev["A"] >= 0) & (ev["B"] >= 0)
    pool["pl_before_loud"] += (ev["phase"][ok] < ev["loud"][ok]).tolist() ; pool["ab_gap"] += (np.abs(ev["A"][okab] - ev["B"][okab]) <= 400).tolist()
    tie = float((ev["phase"][ok] == ev["loud"][ok]).mean())
    out[tag] = {"n": n, "median": {k: float(np.median(v[v >= 0])) for k, v in ev.items()}, "never": {k: int((v < 0).sum()) for k, v in ev.items()},
                "C_before_A_units": float((ev["C"] < ev["A"])[(ev["C"] >= 0) & (ev["A"] >= 0)].mean()), "A_before_C_units": float((ev["A"] < ev["C"])[(ev["C"] >= 0) & (ev["A"] >= 0)].mean()),
                "phase_before_loud": float((ev["phase"][ok] < ev["loud"][ok]).mean()), "phase_eq_loud": tie, "init_leader_kept": float(kept.mean()), "cos0_kept": float(cd0[kept].mean()), "cos0_dropped": float(cd0[~kept].mean()),
                "nlead_median": float(np.median(nlead)), "nlead_mean": float(nlead.mean()), "nlead_hist": np.bincount(np.minimum(nlead, 8), minlength=9).tolist(), "spearman_birth_nlead": B.spearman(ev["birth"][ev["birth"] >= 0], nlead[ev["birth"] >= 0]),
                "spearman_birth_Acalled": B.spearman(ev["birth"][(ev["birth"] >= 0) & (ev["A"] >= 0)], ev["A"][(ev["birth"] >= 0) & (ev["A"] >= 0)]),
                "cos_at_fated": {int(s): float(CD[list(st).index(s), f, ar].mean()) for s in (0, 100, 400, 800, 1600, 3200, 6400, 12800)}, "share_at_fated": {int(s): [float(S[list(st).index(s), f, ar].mean()) for S in (Sa, Sb, Sc)] for s in (0, 100, 400, 800, 1600, 3200, 6400, 12800)}}
    print(tag, {k: v for k, v in out[tag].items() if k not in ("cos_at_fated", "share_at_fated")}); print("   cos", out[tag]["cos_at_fated"]); print("   share a,b,c", {k: [round(x, 2) for x in v] for k, v in out[tag]["share_at_fated"].items()})
out["pooled"] = {"phase_before_loud": float(np.mean(pool["pl_before_loud"])), "ab_within_400": float(np.mean(pool["ab_gap"]))}; print(out["pooled"])
json.dump(out, open("results_arith/initshape_steps.json", "w"), indent=1)
np.savez_compressed("/tmp/pb/init/steps_keep.npz", **{f"{t}_{n_}": v for t, tup in keep.items() for n_, v in zip(("st", "f", "Sa", "Sb", "Sc", "CD", "L"), tup)})
