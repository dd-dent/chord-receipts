"""Rung 8g analysis. python3 fewkey_analyze.py. See PREREG_FEWKEY.md."""
import glob, json, re, numpy as np
import unitlens as U, birthtrace2 as B2, birthtrace5 as F
N = 59; D = "/tmp/pb/fewkey/"; SETS = {"LAD": [4, 8, 12, 16, 20], "NON": [5, 11, 13, 19, 25]}
fold = lambda v: min(v % N, N - v % N)
out = {}
def harmset(pl):
    return sorted({fold(j * b) for b in pl for j in (2, 3, 4)} - set(pl))
for jf in sorted(glob.glob(D + "*_lam0_*.json")):
    tag = jf.split("/")[-1][:-5]; m = re.match(r"(LAD|NON)_([LH])_.*_s(\d)_", tag); st_, arm, seed = m.group(1), m.group(2), int(m.group(3)); pl = SETS[st_]
    cj = json.load(open(jf)); z = np.load(jf[:-5] + "_snaps.npz"); steps = sorted({int(k.split("_")[0]) for k in z.files}); task = U.Task(0, N, True); rows = []
    for s in steps:
        P = {k: z[f"{s}_{k}"].astype(np.float32) for k in ("W1", "b1", "W2", "b2")}; W = P["W1"].astype(float)
        ba, Ga, Sa = B2.colstats(W[:N]); bb, Gb, Sb = B2.colstats(W[N:]); L = (Ga >= .8) & (Sa >= .5) & (Gb >= .8) & (Sb >= .5) & (ba == bb)
        counts = {}; 
        for j in np.where(L)[0]: counts[int(ba[j])] = counts.get(int(ba[j]), 0) + 1
        Rs = [F.rayleigh(np.array([F.phase(W[:N, j], ba[j]) for j in np.where(L & (ba == k))[0]]))[0] for k, c in counts.items() if c >= 4]
        te = cj["curve"]["te"][cj["curve"]["step"].index(s)] if s in cj["curve"]["step"] else None
        rows.append({"step": s, "locked": int(L.sum()), "counts": counts, "R": float(np.mean(Rs)) if Rs else None, "te": te})
    e = rows[-1]; new = [k for k, c in e["counts"].items() if c >= 2 and k not in pl]; H = harmset(pl); nonpl = [k for k in range(1, 30) if k not in pl]
    chance = len([k for k in nonpl if k in H]) / len(nonpl); share = float(np.mean([k in H for k in new])) if new else None
    out[tag] = {"set": st_, "arm": arm, "seed": seed, "final_te": cj["final_te"], "min_te_logged": min(r["te"] for r in rows if r["te"] is not None), "locked_end": e["locked"], "planted_counts_end": {k: e["counts"].get(k, 0) for k in pl},
                "all_planted_ge3": all(e["counts"].get(k, 0) >= 3 for k in pl), "new_bins": sorted(new), "harm_share": share, "harm_chance": chance, "R_start": rows[0]["R"], "R_end": e["R"], "R_traj": [(r["step"], r["R"]) for r in rows[::10]], "n_new": len(new)}
    print(tag, {k: v for k, v in out[tag].items() if k != "R_traj"})
json.dump(out, open("results_arith/fewkey.json", "w"), indent=1, default=str)
