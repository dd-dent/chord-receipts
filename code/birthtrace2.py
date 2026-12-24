"""Rung 8c: birth trace v2 (threshold sweep, a-vs-b lead, ADD + modadd, 30k). python3 birthtrace2.py [OUT]. Definitions: PREREG_BIRTH2.md (instrument = birthtrace.colfit's, thresholds now parameters)."""
import sys, json, numpy as np
import unitlens as U
import birthtrace as B
N = 59; D0 = "/tmp/pb/birth2/"
RUNS = {"M3": ("rand_lam0_s3", "mod"), "M4": ("rand_lam0_s4", "mod"), "M5": ("rand_lam0_s5", "mod"),
        "A7s1": ("add_f0.7_wd1.0_s1", "add"), "A7s2": ("add_f0.7_wd1.0_s2", "add"), "A7s3": ("add_f0.7_wd1.0_s3", "add"), "A5s1": ("add_f0.5_wd1.0_s1", "add"), "A7wd0": ("add_f0.7_wd0.0_s1", "add")}
THR = {"loose": (.7, .4), "base": (.8, .5), "strict": (.9, .6)}
def colstats(E):
    Er = E - B.PR @ E; sse_r = (Er ** 2).sum(0) + 1e-12; tot = ((E - E.mean(0)) ** 2).sum(0) + 1e-12
    best = np.full(E.shape[1], np.inf); fb = np.zeros(E.shape[1])
    for f, P in zip(B.GRID, B.PD):
        r = ((E - P @ E) ** 2).sum(0); m = r < best; best[m] = r[m]; fb[m] = f
    return np.round(fb * N).astype(int), 1 - best / sse_r, (sse_r - best) / tot
def stable_from(ok):
    """ok (T,H) bool -> first index from which ok stays True to the end, -1 if never"""
    T, H = ok.shape; out = np.full(H, -1)
    for j in range(H):
        if not ok[-1, j]: continue
        i = T - 1
        while i > 0 and ok[i - 1, j]: i -= 1
        out[j] = i
    return out
def run(g, tag, kind):
    z = np.load(D0 + tag + "_snaps.npz"); st = np.array(sorted({int(k.split("_")[0]) for k in z.files})); cj = json.load(open(D0 + tag + ".json"))
    H = z[f"{st[0]}_W1"].shape[1]; T = len(st); BA = np.zeros((T, H), int); BB = BA.copy(); GA = np.zeros((T, H)); SA = GA.copy(); GB = GA.copy(); SB = GA.copy()
    for i, s in enumerate(st):
        W1 = z[f"{s}_W1"].astype(np.float64); BA[i], GA[i], SA[i] = colstats(W1[:N]); BB[i], GB[i], SB[i] = colstats(W1[N:])
    task = U.Task(2, N, False) if kind == "add" else U.Task(0, N, True)
    Pl = {k: z[f"{st[-1]}_{k}"].astype(np.float32) for k in ("W1", "b1", "W2", "b2")}; imp = U.importance(Pl, task); act = np.where(imp >= .05 * imp.max())[0]
    if "curve" in cj: cur = cj["curve"]
    te = np.array(cur["te"]); cs = np.array(cur["step"]); T50 = int(cs[np.argmax(te >= .5)]) if (te >= .5).any() else None
    r = {"kind": kind, "T50": T50, "final_te": cj.get("final_te"), "te_at": {int(s): float(te[np.searchsorted(cs, s)]) for s in (10000, 20000, 30000) if np.searchsorted(cs, s) < len(te)}, "n_active": int(len(act))}
    for name, (gt, stt) in THR.items():
        LA = (GA >= gt) & (SA >= stt); LB = (GB >= gt) & (SB >= stt); L = LA & LB & (BA == BB)
        fin = BA[-1]; okU = L & (BA == fin[None]); bi = stable_from(okU[:, act]); born = act[bi >= 0]; bs = st[bi[bi >= 0]]
        Kt = np.array([len(set(BA[i, act][L[i, act]].tolist())) for i in range(T)]); Lc = L[:, act].sum(1)
        rr = {"locked_frac_final": float(Lc[-1] / len(act)), "n_born": int(len(born)), "K_final": int(Kt[-1]),
              "birth_pct": {p: int(np.percentile(bs, p)) for p in (10, 50, 90)} if len(bs) else None,
              "span_10_90": int(np.percentile(bs, 90) - np.percentile(bs, 10)) if len(bs) else None,
              "K_reach90": int(st[np.argmax(Kt >= .9 * Kt[-1])]) if Kt[-1] > 0 else None}
        flips = ever = 0
        for j in act:
            if L[-1, j]: ever += 1; i0 = int(np.argmax(L[:, j])); flips += int(BA[i0, j] != fin[j])
        rr["flip_rate"] = flips / max(ever, 1); rr["flip_n"] = [flips, ever]
        # a-vs-b lead among born units
        oa = stable_from(((LA & (BA == fin[None]))[:, born])); ob = stable_from(((LB & (BB == fin[None]))[:, born])); m = (oa >= 0) & (ob >= 0)
        gap = (st[ob[m]] - st[oa[m]]) if m.any() else np.array([])
        rr["ab"] = {"n": int(m.sum()), "a_first": int((gap > 0).sum()), "b_first": int((gap < 0).sum()), "tied": int((gap == 0).sum()), "median_gap_b_minus_a": float(np.median(gap)) if len(gap) else None}
        if name == "base": rr["trace_2k"] = {"step": st[::20].tolist(), "locked": Lc[::20].tolist(), "K": Kt[::20].tolist()}
        r[name] = rr
    return r
def wd0_check(out):
    """modadd wd0 s3 (rung 8b run): exact-zero held-out accuracy explained?"""
    z = np.load("/tmp/pb/birth/rand_lam0_s3_wd0_snaps.npz"); last = max(int(k.split("_")[0]) for k in z.files); P = {k: z[f"{last}_{k}"].astype(np.float32) for k in ("W1", "b1", "W2", "b2")}
    pairs = [(a, b) for a in range(N) for b in range(N)]; y = np.array([(a + b) % N for a, b in pairs]); rng = np.random.default_rng(3); perm = rng.permutation(len(pairs)); tr, te = perm[:len(pairs) // 2], perm[len(pairs) // 2:]
    task = U.Task(0, N, True); pred = U.predict(P, task)
    seenA = {a: set() for a in range(N)}; seenB = {b: set() for b in range(N)}
    for i in tr: a, b = pairs[i]; seenA[a].add(int(y[i])); seenB[b].add(int(y[i]))
    trueA = np.mean([y[i] in seenA[pairs[i][0]] for i in te]); trueB = np.mean([y[i] in seenB[pairs[i][1]] for i in te])
    predA = np.mean([pred[i] in seenA[pairs[i][0]] for i in te]); predB = np.mean([pred[i] in seenB[pairs[i][1]] for i in te]); both = np.mean([(pred[i] in seenA[pairs[i][0]]) and (pred[i] in seenB[pairs[i][1]]) for i in te])
    out["wd0_check"] = {"step": last, "heldout_acc": float((pred[te] == y[te]).mean()), "train_acc": float((pred[tr] == y[tr]).mean()), "true_class_seen_with_a": float(trueA), "true_class_seen_with_b": float(trueB), "pred_in_seenA": float(predA), "pred_in_seenB": float(predB), "pred_in_both": float(both)}
    print("wd0_check", out["wd0_check"])
def main(outf="results_arith/birth2.json"):
    U.selftest(False); out = {}
    for g, (tag, kind) in RUNS.items():
        try: out[g] = run(g, tag, kind)
        except FileNotFoundError as e: print("missing", g, e); continue
        r = out[g]; print(g, {k: r[k] for k in ("kind", "T50", "final_te", "te_at")}); [print("  ", n, {k: v for k, v in r[n].items() if k != "trace_2k"}) for n in THR]
    wd0_check(out); json.dump(out, open(outf, "w"), indent=1)
if __name__ == "__main__": main(*sys.argv[1:])
