"""Rung 9i addendum 3 figure + post hoc: phase at non-fated bins. python3 initshape_steps_fig.py OUT.png"""
import sys, json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
Z = np.load("/tmp/pb/init/steps_keep.npz"); runs = sorted({k.rsplit("_", 1)[0] for k in Z.files}); C = ["#257de0", "#f47230", "#00b894", "#f2a600"]; ink, sub = "#191919", "#666666"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": ink, "xtick.color": sub, "ytick.color": sub, "axes.spines.top": False, "axes.spines.right": False})
post = {}; agg = {"cf": [], "co": [], "sh": [], "runner": []}
for t in runs:
    st, f, Sa, CD = Z[f"{t}_st"], Z[f"{t}_f"], Z[f"{t}_Sa"], Z[f"{t}_CD"]; n = len(f); ar = np.arange(n); m = np.ones((27, n), bool); m[f, ar] = False
    cf = CD[:, f, ar].mean(1); co = np.array([CD[i][m].mean() for i in range(len(st))]); sh = Sa[:, f, ar].mean(1)
    S2 = Sa.copy(); S2[:, f, ar] = -1; runner = S2.max(1).mean(1)   # loudest rival's share
    for k, v in zip(("cf", "co", "sh", "runner"), (cf, co, sh, runner)): agg[k].append(v)
    post[t] = {"cos_other_bins": {int(s): float(co[list(st).index(s)]) for s in (0, 100, 400, 800, 1600, 3200, 6400)}}
st = Z[f"{runs[0]}_st"]; A = {k: np.mean(v, 0) for k, v in agg.items()}; json.dump(post, open("results_arith/initshape_steps_post.json", "w"), indent=1); print({s: round(float(A["co"][list(st).index(s)]), 2) for s in (0, 100, 400, 800, 1600, 3200, 6400, 12800)})
fig, ax = plt.subplots(2, 2, figsize=(11, 7.6)); fig.patch.set_facecolor("white"); x = np.maximum(st, 12)
# two example units from base_s3: one that keeps its init leader, one that drops two candidates
t = "base_s3"; f, Sa = Z[f"{t}_f"], Z[f"{t}_Sa"]; lead = Sa.argmax(1); nsw = np.array([len(set(lead[:, u].tolist())) for u in range(len(f))]); u0 = int(np.where(nsw == 1)[0][0]); u1 = int(np.where(nsw == 3)[0][0])
for a, u, ttl in ((ax[0, 0], u0, "A unit whose loudest init bin wins"), (ax[0, 1], u1, "A unit that drops two candidates first")):
    sel = st <= 12800; a.pcolormesh(np.arange(len(st[sel]) + 1), np.arange(2.5, 30.5), Sa[sel][:, :, u].T, cmap="Blues", vmin=0, vmax=.8); tk = [list(st).index(s) for s in (0, 1600, 6400, 12800)]; a.set_xticks(np.array(tk) + .5); a.set_xticklabels(["0", "1600", "6400", "12.8k"])
    a.set_ylabel("frequency bin"); a.set_xlabel("training step (snapshot index, early steps stretched)"); a.set_title(ttl + f" (bin {f[u] + 3})", loc="left", fontsize=11, color=ink)
# aggregate: phase first, then loudness
a = ax[1, 0]; a.plot(x, A["cf"], color=C[0], lw=2); a.plot(x, A["co"], color=C[1], lw=2); a.set_xscale("log"); a.set_xlim(12, 30000); a.set_ylim(-.1, 1.02); a.axhline(0, color=sub, lw=.8, ls=":")
a.text(150, .78, "fated bin", color=ink, fontsize=9, ha="right"); a.text(6000, .42, "every other bin", color=ink, fontsize=9); a.set_xlabel("training step (step 0 drawn at 12)"); a.set_ylabel("chord phase match, cos(a + b - readout)"); a.set_title("Step 1 of the search: the phase turns (by ~400)", loc="left", fontsize=11, color=ink)
a = ax[1, 1]; a.plot(x, A["sh"], color=C[0], lw=2); a.plot(x, A["runner"], color=C[1], lw=2); a.set_xscale("log"); a.set_xlim(12, 30000); a.set_ylim(0, 1); a.text(3300, .55, "fated bin", color=ink, fontsize=9, ha="right"); a.text(1500, .05, "loudest rival", color=ink, fontsize=9)
for s, lab in ((400, "phase\nlocked"), (1000, "leader\ncalled"), (5500, "half the\npower"), (8500, "lens\nlock")): a.axvline(s, color=sub, lw=.8, ls=":"); a.text(s * (1.15 if s == 8500 else .93 if s == 5500 else 1), .99 - (.6 if s == 8500 else 0), lab, fontsize=7.5, color=sub, ha="center" if s < 5000 else ("right" if s == 5500 else "left"), va="top")
a.set_xlabel("training step"); a.set_ylabel("share of the a-column's power"); a.set_title("Steps 2 and 3: pick a leader (~1k), then grow (~5k)", loc="left", fontsize=11, color=ink)
fig.suptitle("modadd 59: the chord assembling over training steps (rung 9i addendum 3; six runs, ~100 locked units each; medians marked)", x=.01, ha="left", fontsize=10, color=sub); fig.tight_layout(rect=(0, 0, 1, .97)); fig.savefig(sys.argv[1], dpi=200)
