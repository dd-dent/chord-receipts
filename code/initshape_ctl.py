#!/usr/bin/env python3
"""Rung 9i addendum 4: erase a random NON-fated bin from the units leg Z ablated. python3 initshape_ctl.py D"""
import sys, json, numpy as np
import initshape as I
D = sys.argv[1]; ab = json.load(open(f"{D}/ablate.json")); specs = []; ctl = {}
for s, bins in ab.items():
    g = np.random.default_rng(80000 + int(s)); out = []
    for k in bins: out.append(-1 if k < 0 else int(g.choice([b for b in range(3, 30) if b != k])))
    ctl[s] = out; specs.append({"tag": f"ZC_s{s}", "seed": int(s), "ablate": out})
json.dump(ctl, open(f"{D}/ablate_ctl.json", "w")); I.run(D, specs)
sys.argv = [sys.argv[0], D]; import initshape_an as A
res = {}
for s in ab:
    m = np.zeros(I.H, bool); m[json.load(open(f"{D}/ZC_s{s}.json"))["meta"]["ablated"]] = True
    res[s] = {"control_erased": A.retention(f"base_s{s}", f"ZC_s{s}", m), "untouched": A.retention(f"base_s{s}", f"ZC_s{s}", ~m), "fated_erased": A.retention(f"base_s{s}", f"Z_s{s}", m), "te": A.fin(f"ZC_s{s}")[2]["final_te"]}
    print(s, {k: (round(v["ret"], 3), v["n"]) if isinstance(v, dict) else round(v, 3) for k, v in res[s].items()})
json.dump(res, open("results_arith/initshape_ctl.json", "w"), indent=1)
