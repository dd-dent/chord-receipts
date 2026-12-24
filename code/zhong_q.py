"""Rung 9i addendum 5: Zhong et al. (arXiv 2306.17844) Def 4.2 distance irrelevance on trained weights."""
import json, sys
import numpy as np
N = 59
def q_of(P, t):
    W1, b1, W2, b2 = (P[f"{t}_{k}"] for k in ("W1", "b1", "W2", "b2"))
    a, b = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    h = np.maximum(W1[a.ravel()] + W1[N + b.ravel()] + b1, 0)
    lg = h @ W2 + b2
    L = lg[np.arange(N * N), (a.ravel() + b.ravel()) % N].reshape(N, N)
    acc = float((lg.argmax(1) == (a.ravel() + b.ravel()) % N).mean())
    num = np.mean([np.std(L[np.arange(N), (np.arange(N) + d) % N]) for d in range(N)])
    fve = lambda key: float(np.var([L[key == d].mean() for d in range(N)]) / L.var())  # post hoc, not in the prereg
    return round(float(num / L.std()), 4), round(acc, 4), round(fve((a - b) % N), 4), round(fve((a + b) % N), 4)
out = {}
for tag, d in [("m128", "/tmp/pb/init/base_s{}"), ("m256", "/tmp/pb/wide/m256_base_s{}")]:
    for s in (3, 4, 5):
        P = np.load(d.format(s) + "_snaps.npz")
        r, r0 = q_of(P, 30000), q_of(P, 0)
        out[f"{tag}_s{s}"] = {"q30000": r[0], "acc_all_pairs": r[1], "q0": r0[0], "posthoc_fve_by_a_minus_b": r[2], "posthoc_fve_by_a_plus_b": r[3], "posthoc_fve_by_a_minus_b_step0": r0[2]}
json.dump(out, open(sys.argv[1], "w"), indent=1); print(json.dumps(out, indent=1))
