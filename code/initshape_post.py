#!/usr/bin/env python3
"""Rung 9i addendum + post hoc reads. python3 initshape_post.py D. Imports initshape_an (same lens, same definitions)."""
import sys, os, json, numpy as np
import initshape as I, initshape_an as A, birthtrace2 as B2, birthtrace3 as T3, birthtrace5 as F5
N, H, D = I.N, I.H, sys.argv[1]; out = {}
runs6 = [f"base_s{s}" for s in (3, 4, 5)] + [f"fresh_s{s}" for s in (6, 7, 8)]
# 1 sign of the triple phase at the fated bin; 4 init-phase spread of eventual bin-mates (pooled z)
out["T_sign"] = {}; zs = []
for tag in runs6:
    ba, LA, j, z = A.fin(tag); idx = np.where(LA)[0]; pr = A.predictors(A.P_at(z, 0), j["tr"]); Tf = pr["T"][ba[idx] - 3, idx]; cosd = Tf / (pr["ABC"][ba[idx] - 3, idx] + 1e-12)
    out["T_sign"][tag] = {"frac_matched": float((Tf > 0).mean()), "mean_cos": float(cosd.mean()), "n": int(len(idx)), "top1_AB_given_Tpos": float(((np.where(pr["T"] > 0, pr["AB"], -1)[:, idx]).argmax(0) == ba[idx] - 3).mean())}
    W0 = z["0_W1"].astype(np.float64); b0 = {}
    for u in idx: b0.setdefault(int(ba[u]), []).append(F5.phase(W0[:N, u], ba[u]))
    vs = [np.array(v) for v in b0.values() if len(v) >= 4]; obs = np.mean([abs(np.exp(1j * v).mean()) for v in vs]); r = np.random.default_rng(3)
    nl = np.array([np.mean([abs(np.exp(1j * r.uniform(0, 2 * np.pi, len(v))).mean()) for v in vs]) for _ in range(2000)]); zs.append((obs - nl.mean()) / nl.std())
out["init_phase_spread_z"] = {"per_run": [float(v) for v in zs], "stouffer": float(np.sum(zs) / np.sqrt(len(zs)))}
print("T_sign", out["T_sign"]); print("init spread z", out["init_phase_spread_z"])
# 2 where do ablated units go
out["ablated_go"] = {}
for s in (3, 4, 5):
    ba, LA, j, z = A.fin(f"Z_s{s}"); ab = np.array(j["meta"]["ablated"]); idx = ab[LA[ab]]; pr = A.predictors(A.P_at(z, 0), j["tr"]); un = np.setdiff1d(np.where(LA)[0], ab)
    out["ablated_go"][s] = {k: {"ablated": float((pr[k][:, idx].argmax(0) == ba[idx] - 3).mean()), "untouched": float((pr[k][:, un].argmax(0) == ba[un] - 3).mean())} for k in ("AB", "ABC", "T")} | {"n": int(len(idx))}
print("ablated_go", out["ablated_go"])
# 3 loudest-bin race model for the whispers
out["race"] = {}
for s in (3, 4):
    b0, l0, _, _ = A.fin(f"base_s{s}")
    for arm in "EMXR":
        for d in (0.5, 1, 2, 4):
            tag = f"N{arm}{d:g}_s{s}"; b1, l1, j, z = A.fin(tag); un = np.array(j["meta"]["units"]); tg = np.array(j["meta"]["targets"]); keep = l1[un] & ~(l0[un] & (b0[un] == tg)); pr = A.predictors(A.P_at(z, 0), j["tr"])
            out["race"][tag] = {"obs": float((b1[un][keep] == tg[keep]).mean())} | {k: float((pr[k][:, un[keep]].argmax(0) == tg[keep] - 3).mean()) for k in ("AB", "ABC", "T")}
tb = [(t, round(v["obs"], 2), round(v["AB"], 2), round(v["ABC"], 2), round(v["T"], 2)) for t, v in out["race"].items()]; print("race (obs, AB, ABC, T argmax = target):"); [print("  ", r) for r in tb]
ob = np.array([v["obs"] for v in out["race"].values()]); out["race_corr"] = {k: float(np.corrcoef(ob, [v[k] for v in out["race"].values()])[0, 1]) for k in ("AB", "ABC", "T")}; out["race_mae"] = {k: float(np.mean(np.abs(ob - np.array([v[k] for v in out["race"].values()])))) for k in ("AB", "ABC", "T")}; print(out["race_corr"], out["race_mae"])
# 7 does a decisive init survive a batch-order re-roll?
out["decisive"] = {}
for s in (3, 4, 5):
    b0, l0, j, z = A.fin(f"base_s{s}"); pr = A.predictors(A.P_at(z, 0), j["tr"]); Ts = np.sort(pr["ABC"], 0); marg = Ts[-1] / (Ts[-2] + 1e-12); aucs = []
    for i in (0, 1):
        b1, l1, _, _ = A.fin(f"O{i}_s{s}"); m = l0 & l1; same = b0[m] == b1[m]; aucs.append(T3.auc(marg[m][same], marg[m][~same]))
    out["decisive"][s] = aucs
print("decisive AUC (ABC top1/top2 margin, kept vs changed under O)", out["decisive"])
# 5 solitary confinement
out["solo"] = {}
for tag in runs6:
    s = tag.split("_s")[1]; f = f"{D}/solo_s{s}_snaps.npz"
    if not os.path.exists(f): continue
    z = np.load(f); ba, LA, j, zb = A.fin(tag); idx = np.where(LA)[0]; r = {"n": int(len(idx))}
    for t in (0, 100, 400, 800, 1600, 3200, 6400):
        sb, sl = A.lens(z[f"{t}_W1"]); cb, _ = A.lens(zb[f"{t}_W1"]) if f"{t}_W1" in zb.files else (None, None)
        r[t] = {"solo_eq_fated": float((sb[idx] == ba[idx]).mean()), "solo_locked": float(sl[idx].mean()), "w1_rms": float(np.sqrt((z[f"{t}_W1"] ** 2).mean())), "crowd_eq_fated": None if cb is None else float((cb[idx] == ba[idx]).mean()), "solo_eq_crowd_now": None if cb is None else float((cb[idx] == sb[idx]).mean())}
    out["solo"][tag] = r; print("solo", tag, {t: (round(v["solo_eq_fated"], 3), round(v["solo_locked"], 2), round(v["w1_rms"], 3), v["crowd_eq_fated"] and round(v["crowd_eq_fated"], 3)) for t, v in r.items() if t != "n"})
# 6 phase tuning
out["phase"] = {}
for s in (3, 4):
    b0, l0, _, _ = A.fin(f"base_s{s}"); cap = []
    for dl in range(0, 360, 45):
        tag = f"P{dl}_s{s}"
        if not os.path.exists(f"{D}/{tag}.json"): break
        b1, l1, j, _ = A.fin(tag); un = np.array(j["meta"]["units"]); tg = np.array(j["meta"]["targets"]); keep = l1[un] & ~(l0[un] & (b0[un] == tg)); cap.append(float((b1[un][keep] == tg[keep]).mean()))
    if len(cap) == 8:
        dl = np.deg2rad(np.arange(0, 360, 45)); Dm = np.stack([np.ones(8), np.cos(dl)], 1); c = np.linalg.lstsq(Dm, np.array(cap), rcond=None)[0]; res = np.array(cap) - Dm @ c
        Dm2 = np.stack([np.ones(8), np.cos(dl), np.sin(dl)], 1); c2 = np.linalg.lstsq(Dm2, np.array(cap), rcond=None)[0]
        out["phase"][s] = {"capture": cap, "fit_a_b": c.tolist(), "R2": float(1 - (res ** 2).sum() / ((np.array(cap) - np.mean(cap)) ** 2).sum()), "peak_deg_free_fit": float(np.rad2deg(np.arctan2(c2[2], c2[1])) % 360)}; print("phase", s, out["phase"][s])
json.dump(out, open("results_arith/initshape_post.json", "w"), indent=1)
