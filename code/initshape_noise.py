"""Rung 9i addendum 2: white init noise dose. python3 initshape_noise.py D"""
import sys, json, numpy as np, initshape as I, initshape_an as A
out = {}; R = json.load(open("results_arith/initshape.json"))
def binset(tag):
    ba, LA, _, _ = A.fin(tag); k, c = np.unique(ba[LA], return_counts=True); return set(k[c >= 3].tolist())
for s in (3, 4, 5):
    _, _, W1, W2, _, _ = I.dice({"seed": s})
    def terr(W):   # ternary at a mean-|w| clip, one scale per matrix: w -> clip(round(w/a),-1,1)*a
        a = np.abs(W).mean(); return float(np.sqrt(((np.clip(np.round(W / a), -1, 1) * a - W) ** 2).mean()) / W.std())
    def ierr(W): st = np.abs(W).max() / 127; return float(np.sqrt(((np.round(W / st) * st - W) ** 2).mean()) / W.std())
    fl = float(np.mean([x["ret"] for x in R["leg1"][str(s)]["O"]])); row = {"floor_O": fl, "ref_r": {"int8": ierr(W1), "ternary": terr(W1)}, "dose": {}}; b = binset(f"base_s{s}")
    for r in (0.003, 0.01, 0.03, 0.1, 0.3, 1.0):
        t = f"W{r:g}_s{s}"; x = A.retention(f"base_s{s}", t); q = binset(t); row["dose"][r] = {"ret": x["ret"], "null": x["null"], "n": x["n"], "set_jaccard": len(b & q) / len(b | q), "set_sizes": [len(b), len(q)]}
    oq = [binset(f"O{i}_s{s}") for i in (0, 1)]; row["set_jaccard_O"] = [len(b & q) / len(b | q) for q in oq]
    out[s] = row; print(s, "floor", round(fl, 2), row["ref_r"], "setJ_O", [round(v, 2) for v in row["set_jaccard_O"]]); print("  ", {r: (round(v["ret"], 2), round(v["null"], 2), round(v["set_jaccard"], 2)) for r, v in row["dose"].items()})
json.dump(out, open("results_arith/initshape_noise.json", "w"), indent=1)
