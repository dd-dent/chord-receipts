"""Rung 8b: per-unit birth trace of half-clocks. python3 birthtrace.py SNAP_DIR [OUT_JSON]. See PREREG_BIRTH.md for the definitions."""
import sys, json, numpy as np
import unitlens as U
N = 59; D0 = "/tmp/pb/birth/"
RUNS = {"G3": "rand_lam0_s3", "G4": "rand_lam0_s4", "G5": "rand_lam0_s5", "wd0": "rand_lam0_s3_wd0"}
x = np.arange(N); RAMP = np.stack([np.ones(N), x - x.mean()], 1); PR = RAMP @ np.linalg.pinv(RAMP)
GRID = np.arange(1, N * 8 // 2) / (N * 8); GRID = GRID[GRID * N >= 2.5]
DS = [np.stack([np.ones(N), np.cos(2 * np.pi * f * x), np.sin(2 * np.pi * f * x), x - x.mean()], 1) for f in GRID]; PD = [d @ np.linalg.pinv(d) for d in DS]
def colfit(E):
    """E (N,H) -> bin (H,), locked (H,) bool, G, S. vectorised over units."""
    Er = E - PR @ E; sse_r = (Er ** 2).sum(0) + 1e-12; tot = ((E - E.mean(0)) ** 2).sum(0) + 1e-12
    best = np.full(E.shape[1], np.inf); fb = np.zeros(E.shape[1])
    for f, P in zip(GRID, PD):
        r = ((E - P @ E) ** 2).sum(0); m = r < best; best[m] = r[m]; fb[m] = f
    G = 1 - best / sse_r; S = (sse_r - best) / tot
    return np.round(fb * N).astype(int), (G >= .8) & (S >= .5), G, S
def unit_state(P):
    ba, la, _, _ = colfit(P["W1"][:N].astype(np.float64)); bb, lb, _, _ = colfit(P["W1"][N:].astype(np.float64))
    return ba, bb, la, lb
def load(tag):
    z = np.load(D0 + tag + "_snaps.npz"); st = np.array(sorted({int(k.split("_")[0]) for k in z.files}))
    return st, z, json.load(open(D0 + tag + ".json"))
def rankdata(a): o = np.argsort(a, kind="stable"); r = np.empty(len(a)); r[o] = np.arange(len(a)); return r
def spearman(a, b): a, b = rankdata(a), rankdata(b); return float(np.corrcoef(a, b)[0, 1])
def main(out="results_arith/birth.json"):
    U.selftest(False); task = U.Task(0, N, True); res = {}
    for g, tag in RUNS.items():
        st, z, cj = load(tag); H = z[f"{st[0]}_W1"].shape[1]
        BA = np.zeros((len(st), H), int); BB = BA.copy(); LA = np.zeros((len(st), H), bool); LB = LA.copy()
        for i, s in enumerate(st):
            P = {k: z[f"{s}_{k}"].astype(np.float32) for k in ("W1", "b1", "W2", "b2")}
            BA[i], BB[i], LA[i], LB[i] = unit_state(P)
        Pl = {k: z[f"{st[-1]}_{k}"].astype(np.float32) for k in ("W1", "b1", "W2", "b2")}; imp = U.importance(Pl, task); act = imp >= .05 * imp.max()
        L = LA & LB & (BA == BB); BIN = BA
        te = np.array(cj["curve"]["te"]); cs = np.array(cj["curve"]["step"]); T50 = int(cs[np.argmax(te >= .5)]) if (te >= .5).any() else None
        idx = np.where(act)[0]; fin_bin = BIN[-1]
        # birth: locked at all later snapshots with the final bin
        ok = L & (BIN == fin_bin[None]); birth = np.full(H, -1)
        for j in idx:
            if not ok[-1, j]: continue
            i = len(st) - 1
            while i > 0 and ok[i - 1, j]: i -= 1
            birth[j] = st[i]
        born = idx[birth[idx] >= 0]; bs = birth[born]
        Lc = L[:, idx].sum(1); Kt = np.array([len(set(BIN[i, idx][L[i, idx]].tolist())) for i in range(len(st))])
        # flips: units locked at some snapshot; first-lock bin vs final bin (only among those locked at the end)
        flips = 0; ever = 0; examples = []
        for j in idx:
            if not L[:, j].any() or not L[-1, j]: continue
            ever += 1; i0 = int(np.argmax(L[:, j])); 
            if BIN[i0, j] != fin_bin[j]: flips += 1; examples.append((int(j), int(st[i0]), int(BIN[i0, j]), int(fin_bin[j])))
        # a/b lock gap: first snapshot each column is individually locked-at-final-bin from there on
        gaps = []
        for j in born:
            def first(Lc_, B_):
                okc = Lc_[:, j] & (B_[:, j] == fin_bin[j]); i = len(st) - 1
                if not okc[-1]: return None
                while i > 0 and okc[i - 1]: i -= 1
                return st[i]
            fa_, fb_ = first(LA, BA), first(LB, BB)
            if fa_ is not None and fb_ is not None: gaps.append(abs(int(fa_) - int(fb_)))
        r = {"T50": T50, "final_te": cj["final_te"], "n_active": int(act.sum()), "n_born": int(len(born)), "locked_final": int(Lc[-1]), "locked_frac_final": float(Lc[-1] / act.sum()),
             "locked_frac_step0": float(Lc[0] / act.sum()), "K_final": int(Kt[-1]),
             "birth_pct": {p: int(np.percentile(bs, p)) for p in (10, 25, 50, 75, 90)} if len(bs) else None,
             "flip_rate": float(flips / max(ever, 1)), "flip_n": [flips, ever], "flip_examples": examples[:8],
             "spearman_birth_negimp": spearman(bs, -imp[born]) if len(bs) > 3 else None,
             "ab_gap_le500": float(np.mean(np.array(gaps) <= 500)) if gaps else None, "ab_gap_median": float(np.median(gaps)) if gaps else None}
        kf = Kt[-1]; r["K_reach90_step"] = int(st[np.argmax(Kt >= .9 * kf)]) if kf > 0 else None
        sel = np.arange(0, len(st), 10)  # every 500 steps
        r["trace_500"] = {"step": st[sel].tolist(), "locked": Lc[sel].tolist(), "K": Kt[sel].tolist()}
        r["birth_hist_1k"] = np.histogram(bs, bins=np.arange(0, 14001, 1000))[0].tolist() if len(bs) else None
        res[g] = r; print(g, {k: v for k, v in r.items() if k not in ("trace_500", "flip_examples")}); print("   trace", r["trace_500"])
    json.dump(res, open(out, "w"), indent=1); return res
if __name__ == "__main__": main(*sys.argv[1:])
