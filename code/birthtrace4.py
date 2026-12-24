"""Rung 8e: band order + harmonic ladders on rung 8d snapshots. python3 birthtrace4.py. See PREREG_BIRTH4.md."""
import json, numpy as np
import unitlens as U, birthtrace as B, birthtrace2 as B2, birthtrace3 as T
N = 59; rng = np.random.default_rng(0)
BANDS = {"low": (1, 9), "mid": (10, 19), "high": (20, 29)}
def band(k): return "low" if k <= 9 else ("mid" if k <= 19 else "high")
def fold(x, kind): 
    if kind == "mod": x = x % N; return min(x, N - x)
    return x if x <= 29 else None
def ladder_score(S, kind):
    S = set(S); best = 0
    for b in S: best = max(best, sum(1 for j in (1, 2, 3, 4) if fold(j * b, kind) in S))
    return best
def run(g, tag, kind):
    z = np.load(T.D0 + tag + "_snaps.npz"); st = np.array(sorted({int(k.split("_")[0]) for k in z.files})); H = 128; Tn = len(st)
    BA = np.zeros((Tn, H), int); GA = np.zeros((Tn, H)); SA = GA.copy(); GB = GA.copy(); SB = GA.copy(); BB = BA.copy()
    for i, s in enumerate(st):
        W = z[f"{s}_W1"].astype(float); BA[i], GA[i], SA[i] = B2.colstats(W[:N]); BB[i], GB[i], SB[i] = B2.colstats(W[N:])
    task = U.Task(2, N, False) if kind == "add" else U.Task(0, N, True)
    Pl = {k: z[f"{st[-1]}_{k}"].astype(np.float32) for k in ("W1", "b1", "W2", "b2")}; imp = U.importance(Pl, task); act = np.where(imp >= .05 * imp.max())[0]
    L = (GA >= .8) & (SA >= .5) & (GB >= .8) & (SB >= .5) & (BA == BB); fin = BA[-1]
    bi = B2.stable_from((L & (BA == fin[None]))[:, act]); m = bi >= 0; born = act[m]; bs = st[bi[m]]; bins = fin[born]
    r = {"kind": kind, "n_born": int(len(born))}
    r["spearman_birth_bin"] = B.spearman(bs, bins)
    r["band_median_birth"] = {b: (int(np.median(bs[[band(k) == b for k in bins]])) if any(band(k) == b for k in bins) else None) for b in BANDS}
    r["band_n"] = {b: int(sum(band(k) == b for k in bins)) for b in BANDS}
    order = sorted([b for b in BANDS if r["band_median_birth"][b] is not None], key=lambda b: r["band_median_birth"][b]); r["band_order"] = order
    # init alignment inside bands
    W0 = z["0_W1"].astype(float); align = np.array([(T.r2_at(W0[:N, j], fin[j]) + T.r2_at(W0[N:, j], fin[j])) / 2 for j in range(H)])
    r["_band_pairs"] = {b: (bs[[band(k) == b for k in bins]].tolist(), (-align[born])[[band(k) == b for k in bins]].tolist()) for b in BANDS}
    r["spearman_align_by_band"] = {b: (B.spearman(np.array(v[0]), np.array(v[1])) if len(v[0]) > 5 else None) for b, v in r["_band_pairs"].items()}
    # ladders
    lockedfin = np.array([L[-1, j] for j in range(H)]); mass = {}
    for j in act:
        if lockedfin[j]: mass[int(fin[j])] = mass.get(int(fin[j]), 0.0) + float(imp[j])
    ranked = sorted(mass, key=lambda k: -mass[k]); top5 = ranked[:5]; top8 = ranked[:8]
    obs = ladder_score(top5, kind); null = np.array([ladder_score(rng.choice(np.arange(1, 30), 5, replace=False), kind) for _ in range(5000)])
    r["top5_bins"] = top5; r["ladder_score"] = int(obs); r["ladder_p"] = float((null >= obs).mean()); r["ladder_null_mean"] = float(null.mean())
    med = {k: float(np.median(bs[bins == k])) for k in set(bins.tolist())}; pairs = []
    for b in top8:
        f2 = fold(2 * b, kind)
        if f2 is not None and f2 in top8 and f2 != b and b in med and f2 in med: pairs.append((b, f2, med[b] < med[f2]))
    r["ladder_pairs"] = pairs; r["bin_median_birth_top8"] = {k: med.get(k) for k in top8}
    r["trace_bins_per_band_first_cross"] = {}
    return r
def main():
    U.selftest(False); out = {}
    for g, (tag, kind) in T.RUNS.items():
        out[g] = run(g, tag, kind); r = out[g]; print(g, {k: v for k, v in r.items() if k not in ("_band_pairs",)})
    pooled = {b: ([], []) for b in BANDS}
    for r in out.values():
        for b, v in r["_band_pairs"].items(): pooled[b][0].extend(v[0]); pooled[b][1].extend(v[1])
    # pooled within-band spearman: rank within run would be better; use per-run mean of within-band spearmans too
    out["pooled_align_by_band"] = {b: B.spearman(np.array(v[0]), np.array(v[1])) for b, v in pooled.items()}
    out["pairs_base_first"] = [int(sum(1 for g in T.RUNS for p in out[g]["ladder_pairs"] if p[2])), int(sum(len(out[g]["ladder_pairs"]) for g in T.RUNS))]
    for r in out.values():
        if isinstance(r, dict): r.pop("_band_pairs", None)
    print("pooled align by band", out["pooled_align_by_band"], "pairs base first", out["pairs_base_first"])
    json.dump(out, open("results_arith/birth4.json", "w"), indent=1, default=str)
if __name__ == "__main__": main()
