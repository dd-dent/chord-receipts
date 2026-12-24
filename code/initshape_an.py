#!/usr/bin/env python3
"""Rung 9i analysis. python3 initshape_an.py D [stage]. stage 'ablist' writes the stage-2 ablation list; default scores everything present. Definitions: PREREG_INITSHAPE.md."""
import sys, os, json, numpy as np
import unitlens as U, birthtrace as B, birthtrace2 as B2, birthtrace5 as F5, initshape as I
N, H = I.N, I.H; KS = np.arange(3, 30); FT = np.exp(-2j * np.pi * KS[:, None] * np.arange(N)[None] / N); TASK = U.Task(0, N, True); D = sys.argv[1]
def load(tag): return json.load(open(f"{D}/{tag}.json")), np.load(f"{D}/{tag}_snaps.npz")
def P_at(z, t): return {k: z[f"{t}_{k}"] for k in ("W1", "b1", "W2", "b2")}
def lens(W1):
    W = W1.astype(np.float64); ba, Ga, Sa = B2.colstats(W[:N]); bb, Gb, Sb = B2.colstats(W[N:]); return ba, (Ga >= .8) & (Sa >= .5) & (Gb >= .8) & (Sb >= .5) & (ba == bb)
_fin = {}
def fin(tag):
    if tag not in _fin:
        j, z = load(tag); P = P_at(z, I.STEPS); ba, L = lens(P["W1"]); imp = U.importance(P, TASK); _fin[tag] = (ba, L & (imp >= .05 * imp.max()), j, z)
    return _fin[tag]
def retention(base, arm, mask=None, rng=np.random.default_rng(0)):
    b0, l0, _, _ = fin(base); b1, l1, _, _ = fin(arm); m = l0 & l1 & (np.ones(H, bool) if mask is None else mask); n = int(m.sum())
    if n < 5: return {"ret": None, "null": None, "n": n}
    return {"ret": float((b0[m] == b1[m]).mean()), "null": float(np.mean([(b0[m] == rng.permutation(b1[m])).mean() for _ in range(200)])), "n": n}
def predictors(P0, tr):
    W1, W2 = P0["W1"].astype(np.float64), P0["W2"].astype(np.float64); a, b, c = FT @ W1[:N], FT @ W1[N:], FT @ W2.T
    def grad(idx):
        x = I.X[idx].astype(np.float64); h = np.maximum(x @ W1, 0); l = h @ W2; p = np.exp(l - l.max(1, keepdims=True)); p /= p.sum(1, keepdims=True); p[np.arange(len(idx)), I.Y[idx]] -= 1; p /= len(idx)
        g = x.T @ ((p @ W2.T) * (h > 0)); return FT @ g[:N], FT @ g[N:]
    ga, gb = grad(np.array(tr)); fa, fb = grad(np.arange(N * N))
    return {"A": np.abs(a) ** 2, "AB": np.abs(a) * np.abs(b), "ABC": np.abs(a) * np.abs(b) * np.abs(c), "T": np.real(a * b * np.conj(c)), "G": np.abs(ga) * np.abs(gb), "Gfull": np.abs(fa) * np.abs(fb),
            "GROW": np.real(np.conj(a) * -ga) + np.real(np.conj(b) * -gb), "C": np.abs(c) ** 2}
def leg2(tag):
    ba, LA, j, z = fin(tag); idx = np.where(LA)[0]; pr = predictors(P_at(z, 0), j["tr"]); out = {"n": int(len(idx)), "T50": j["T50"], "final_te": j["final_te"]}; fi = ba[idx] - 3
    for k, S in pr.items():
        top = S[:, idx].argmax(0); rank = (S[:, idx] > S[fi, idx][None]).sum(0) + 1; out[k] = {"top1": float((top == fi).mean()), "mean_rank": float(rank.mean())}
    rng = np.random.default_rng(1); out["null_top1"] = float(np.mean([(pr["A"][:, idx].argmax(0) == rng.permutation(fi)).mean() for _ in range(200)]))
    # when is it called
    st = np.array(sorted({int(k.split("_")[0]) for k in z.files})); BA = np.zeros((len(st), H), int); Lt = np.zeros((len(st), H), bool)
    for i, s in enumerate(st): BA[i], Lt[i] = lens(z[f"{s}_W1"])
    out["called"] = {int(s): float((BA[list(st).index(s), idx] == ba[idx]).mean()) for s in (0, 25, 50, 100, 200, 400, 800, 1600, 3200, 6400, 12800, 20000)}
    ok = Lt & (BA == ba[None]); bi = B2.stable_from(ok[:, idx]); birth = st[bi]; out["birth_pct"] = {p: int(np.percentile(birth, p)) for p in (10, 50, 90)}
    feat = {k: S[fi, idx] for k, S in pr.items()}; Ts = np.sort(pr["T"][:, idx], 0); feat["Tmargin"] = Ts[-1] - Ts[-2]; feat["Tmax"] = Ts[-1]
    out["birth_spearman"] = {k: B.spearman(birth, -v) for k, v in feat.items()}
    # phases
    W0, WT = z["0_W1"].astype(np.float64), z[f"{I.STEPS}_W1"].astype(np.float64); d = np.array([F5.phase(WT[:N, u], ba[u]) - F5.phase(W0[:N, u], ba[u]) for u in idx]); out["phase_memory_cos"] = float(np.cos(d).mean())
    bins = {}
    for u in idx: bins.setdefault(int(ba[u]), []).append(F5.phase(WT[:N, u], ba[u]))
    vs = [np.array(v) for v in bins.values() if len(v) >= 4]; obs = float(np.mean([abs(np.exp(1j * v).mean()) for v in vs])); r2 = np.random.default_rng(2)
    nulls = np.array([np.mean([abs(np.exp(1j * r2.uniform(0, 2 * np.pi, len(v))).mean()) for v in vs]) for _ in range(2000)])
    out["evenness"] = {"R_obs": obs, "R_null": float(nulls.mean()), "null_p01": float(np.percentile(nulls, 1)), "p_lower": float((nulls <= obs).mean()), "n_bins": len(vs)}
    # the same R with the eventual bin-mates' INIT phases (is the spread picked from the init, or made?)
    b0 = {}
    for u in idx: b0.setdefault(int(ba[u]), []).append(F5.phase(W0[:N, u], ba[u]))
    out["evenness"]["R_init_phases"] = float(np.mean([abs(np.exp(1j * np.array(v)).mean()) for v in b0.values() if len(v) >= 4]))
    return out
def half(s): return np.sort(np.random.default_rng(60000 + s).permutation(H)[:H // 2])
def main():
    if len(sys.argv) > 2 and sys.argv[2] == "ablist":
        ab = {}
        for s in (3, 4, 5):
            ba, LA, _, _ = fin(f"base_s{s}"); bins = [-1] * H
            for u in half(s):
                if LA[u]: bins[u] = int(ba[u])
            ab[str(s)] = bins
        json.dump(ab, open(f"{D}/ablate.json", "w")); return
    R = {"leg1": {}, "leg2": {}, "leg3": {}, "Z": {}}
    for s in (3, 4, 5):
        base = f"base_s{s}"; r = {}
        for arm in ("O", "S", "R", "E"): r[arm] = [retention(base, f"{arm}{i}_s{s}") for i in (0, 1)]
        r["SRO"] = [retention(base, f"SRO_s{s}")]; r["C_kept"] = []; r["C_resampled"] = []
        for i in (0, 1):
            j, _ = load(f"C{i}_s{s}"); m = np.zeros(H, bool); m[j["meta"]["resampled"]] = True; r["C_kept"].append(retention(base, f"C{i}_s{s}", ~m)); r["C_resampled"].append(retention(base, f"C{i}_s{s}", m))
        r["te"] = {t: fin(t)[2]["final_te"] for t in [base] + [f"{a}{i}_s{s}" for a in "OSREC" for i in (0, 1)]}
        R["leg1"][s] = r; print("leg1", s, {k: [(x["ret"] and round(x["ret"], 3), x["null"] and round(x["null"], 3), x["n"]) for x in v] for k, v in r.items() if k != "te"})
    for tag in [f"base_s{s}" for s in (3, 4, 5)] + [f"fresh_s{s}" for s in (6, 7, 8)]:
        R["leg2"][tag] = leg2(tag); o = R["leg2"][tag]; print("leg2", tag, {k: (round(v["top1"], 3), round(v["mean_rank"], 1)) for k, v in o.items() if isinstance(v, dict) and "top1" in v}, "null", round(o["null_top1"], 3)); print("   called", o["called"], "birth", o["birth_pct"]); print("   birth_spearman", {k: round(v, 2) for k, v in o["birth_spearman"].items()}, "phase_mem", round(o["phase_memory_cos"], 3), "even", o["evenness"])
    for s in (3, 4):
        b0, l0, _, _ = fin(f"base_s{s}"); R["leg3"][s] = {}
        for arm in "EMXR":
            for d in (0.5, 1, 2, 4):
                tag = f"N{arm}{d:g}_s{s}"
                if not os.path.exists(f"{D}/{tag}.json"): continue
                b1, l1, j, _ = fin(tag); un = np.array(j["meta"]["units"]); tg = np.array(j["meta"]["targets"]); keep = l1[un] & ~(l0[un] & (b0[un] == tg)); other = np.setdiff1d(np.arange(H), un)
                R["leg3"][s][f"{arm}{d:g}"] = {"capture": float((b1[un][keep] == tg[keep]).mean()), "n": int(keep.sum()), "locked_frac_nudged": float(l1[un].mean()), "kept_base_bin": retention(f"base_s{s}", tag, np.isin(np.arange(H), un))["ret"],
                                              "untouched_ret": retention(f"base_s{s}", tag, np.isin(np.arange(H), other))["ret"], "te": j["final_te"], "T50": j["T50"]}
        print("leg3", s, {k: (round(v["capture"], 3), v["n"], round(v["untouched_ret"] or 0, 2), v["T50"]) for k, v in R["leg3"][s].items()})
    for s in (3, 4, 5):
        if not os.path.exists(f"{D}/Z_s{s}.json"): continue
        m = np.isin(np.arange(H), half(s)); R["Z"][s] = {"ablated": retention(f"base_s{s}", f"Z_s{s}", m), "untouched": retention(f"base_s{s}", f"Z_s{s}", ~m), "te": fin(f"Z_s{s}")[2]["final_te"]}; print("Z", s, R["Z"][s])
    json.dump(R, open("results_arith/initshape.json", "w"), indent=1)
if __name__ == "__main__": main()
