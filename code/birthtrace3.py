"""Rung 8d: 80k birth trace + init closeness. python3 birthtrace3.py [OUT]. Definitions: PREREG_BIRTH3.md."""
import sys, json, numpy as np
import unitlens as U, birthtrace as B, birthtrace2 as B2
N = 59; D0 = "/tmp/pb/birth3/"
RUNS = {"M3": ("rand_lam0_s3", "mod"), "M4": ("rand_lam0_s4", "mod"), "M5": ("rand_lam0_s5", "mod"), "A1": ("add_f0.7_wd1.0_s1", "add"), "A2": ("add_f0.7_wd1.0_s2", "add"), "A3": ("add_f0.7_wd1.0_s3", "add")}
x = np.arange(N)
def r2_at(col, b):
    D = np.stack([np.ones(N), np.cos(2 * np.pi * b * x / N), np.sin(2 * np.pi * b * x / N)], 1); res = col - D @ np.linalg.lstsq(D, col, rcond=None)[0]; return 1 - (res ** 2).sum() / (((col - col.mean()) ** 2).sum() + 1e-12)
def auc(pos, neg):
    if len(pos) == 0 or len(neg) == 0: return None
    r = B.rankdata(np.concatenate([pos, neg])); return float((r[:len(pos)].sum() - len(pos) * (len(pos) - 1) / 2) / (len(pos) * len(neg)) ) / 1.0 if False else float(((r[:len(pos)] + 1).sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))
def run(g, tag, kind):
    z = np.load(D0 + tag + "_snaps.npz"); st = np.array(sorted({int(k.split("_")[0]) for k in z.files})); cj = json.load(open(D0 + tag + ".json")); T = len(st)
    H = 128; BA = np.zeros((T, H), int); BB = BA.copy(); GA = np.zeros((T, H)); SA = GA.copy(); GB = GA.copy(); SB = GA.copy()
    for i, s in enumerate(st):
        W1 = z[f"{s}_W1"].astype(np.float64); BA[i], GA[i], SA[i] = B2.colstats(W1[:N]); BB[i], GB[i], SB[i] = B2.colstats(W1[N:])
    task = U.Task(2, N, False) if kind == "add" else U.Task(0, N, True)
    Pl = {k: z[f"{st[-1]}_{k}"].astype(np.float32) for k in ("W1", "b1", "W2", "b2")}; imp = U.importance(Pl, task); act = np.where(imp >= .05 * imp.max())[0]
    cur = cj["curve"]; te = np.array(cur["te"]); cs = np.array(cur["step"]); T50 = int(cs[np.argmax(te >= .5)]) if (te >= .5).any() else None
    LA = (GA >= .8) & (SA >= .5); LB = (GB >= .8) & (SB >= .5); L = LA & LB & (BA == BB); fin = BA[-1]
    r = {"kind": kind, "T50": T50, "final_te": cj["final_te"], "n_active": int(len(act)), "locked_at": {}}
    for s in (20000, 30000, 40000, 60000, 80000):
        i = int(np.argmin(np.abs(st - s))); r["locked_at"][s] = float(L[i, act].sum() / len(act))
    ok = L & (BA == fin[None]); bi = B2.stable_from(ok[:, act]); born_m = bi >= 0; born = act[born_m]; bs = st[bi[born_m]]
    r["n_born"] = int(len(born)); r["birth_pct"] = {p: int(np.percentile(bs, p)) for p in (10, 50, 90, 100)}
    flips = ever = 0
    for j in act:
        if L[-1, j]: ever += 1; i0 = int(np.argmax(L[:, j])); flips += int(BA[i0, j] != fin[j])
    r["flip_rate"] = flips / max(ever, 1); i30 = int(np.argmin(np.abs(st - 30000)))
    lost = [j for j in act if L[i30, j] and not L[-1, j]]; r["lost_30k_to_80k"] = len(lost); r["lost_frac"] = len(lost) / len(act)
    # init closeness
    W0 = z["0_W1"].astype(np.float64); alignA = np.array([r2_at(W0[:N, j], fin[j]) for j in range(H)]); alignB = np.array([r2_at(W0[N:, j], fin[j]) for j in range(H)]); align = (alignA + alignB) / 2
    bestbin = np.array([int(3 + np.argmax([r2_at(W0[:N, j], b) for b in range(3, 30)])) for j in range(H)])
    locked_end = np.array([L[-1, j] for j in act]); unl = act[~locked_end]; lk = act[locked_end]
    r["init_align"] = {"mean_all": float(align[act].mean()), "chance_ref": 2 / 58, "spearman_birth_neg_align": B.spearman(bs, -align[born]) if len(born) > 3 else None,
                       "auc_locked_vs_never": auc(align[lk], align[unl]), "n_locked": int(len(lk)), "n_never": int(len(unl)),
                       "bestbin_eq_final": float(np.mean(bestbin[born] == fin[born])) if len(born) else None, "n_born": int(len(born))}
    r["trace"] = {"step": st[::10].tolist(), "locked": L[::10][:, act].sum(1).tolist()}
    return r
def main(outf="results_arith/birth3.json"):
    U.selftest(False); out = {}
    for g, (tag, kind) in RUNS.items():
        out[g] = run(g, tag, kind); r = out[g]; print(g, {k: v for k, v in r.items() if k != "trace"})
    json.dump(out, open(outf, "w"), indent=1)
if __name__ == "__main__": main(*sys.argv[1:])
