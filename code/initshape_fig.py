"""Rung 9i figure. python3 initshape_fig.py OUT.png"""
import sys, json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = json.load(open("results_arith/initshape.json")); P = json.load(open("results_arith/initshape_post.json"))
C = ["#257de0", "#f47230", "#00b894", "#f2a600"]; ink, sub = "#191919", "#666666"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": ink, "xtick.color": sub, "ytick.color": sub, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(2, 2, figsize=(11, 7.6)); fig.patch.set_facecolor("white")
# a: retention by die
a = ax[0, 0]; arms = [("O", "batch order\nonly"), ("C_kept", "half the\ncrowd"), ("R", "readout\nrow"), ("S", "train\nsplit"), ("SRO", "all but the\nembedding"), ("E", "the\nembedding")]
for i, (k, lab) in enumerate(arms):
    v = [x["ret"] for s in R["leg1"].values() for x in s[k]]; a.bar(i, np.mean(v), width=.55, color=C[0]); a.scatter([i] * len(v), v, s=14, color="white", edgecolor=ink, linewidth=.8, zorder=3); a.text(i, max(v) + .04, f"{np.mean(v):.2f}", ha="center", color=ink)
a.axhline(.04, color=sub, lw=1, ls=":"); a.text(6.05, .05, "chance", ha="right", color=sub, fontsize=8); a.set_xlim(-.6, 6.1); a.set_xticks(range(6)); a.set_xticklabels([l for _, l in arms], fontsize=8.5); a.set_ylim(0, 1); a.set_ylabel("units keeping their frequency"); a.set_title("Re-roll one die: who keeps their fate?", loc="left", color=ink, fontsize=11)
# b: dose response
b = ax[0, 1]; ds = [0.5, 1, 2, 4]; names = {"M": "all three, phase matched", "E": "embedding columns only", "X": "all three, phase opposed", "R": "readout row only"}
for c, arm in zip(C, "MEXR"):
    y = [np.mean([R["leg3"][s][f"{arm}{d:g}"]["capture"] for s in ("3", "4")]) for d in ds]; b.plot(ds, y, "-o", color=c, lw=2, ms=6); b.text(4.25, y[-1] + {"M": .035, "E": -.04}.get(arm, 0), names[arm], color=ink, va="center", fontsize=8.5)
b.set_xscale("log", base=2); b.set_xticks(ds); b.set_xticklabels(["0.5x", "1x", "2x", "4x"]); b.set_xlim(.45, 11); b.set_ylim(0, 1.05); b.set_xlabel("whisper loudness (x a bin's own rms amplitude at init)"); b.set_ylabel("units ending on the whispered bin"); b.set_title("Whisper a frequency into the init", loc="left", color=ink, fontsize=11)
# c: phase tuning
c_ = ax[1, 0]; dl = np.arange(0, 361, 45)
for col, s in zip(C, ("3", "4")):
    y = P["phase"][s]["capture"]; c_.plot(dl, y + y[:1], "o", color=col, ms=6, label=f"seed {s}"); f = P["phase"][s]["fit_a_b"]; xx = np.linspace(0, 360, 200); c_.plot(xx, f[0] + f[1] * np.cos(np.deg2rad(xx)), color=col, lw=2)
c_.set_xticks(dl); c_.set_ylim(0, 1); c_.set_xlabel("readout phase offset from (a phase + b phase), degrees"); c_.set_ylabel("capture at 2x loudness"); c_.legend(frameon=False, loc="lower left"); c_.set_title("Same power, turned phase: a cosine", loc="left", color=ink, fontsize=11)
# d: when called, crowd vs solo
d = ax[1, 1]; ts = [100, 400, 800, 1600, 3200, 6400]
cr = [np.mean([r["called"][str(t)] for r in R["leg2"].values()]) for t in ts]; so = [np.mean([r[str(t)]["solo_eq_fated"] for r in P["solo"].values()]) for t in ts]
d.plot(ts, cr, "-o", color=C[0], lw=2); d.plot(ts, so, "-o", color=C[1], lw=2); d.text(6900, cr[-1], "in the crowd", va="center", color=ink, fontsize=8.5); d.text(6900, so[-1], "trained alone", va="center", color=ink, fontsize=8.5)
st = np.mean([r["T"]["top1"] for r in R["leg2"].values()]); d.axhline(st, color=sub, lw=1, ls="--"); d.text(1500, st - .05, "best static read of step 0 (triple resonance)", color=sub, fontsize=8); d.axhline(.04, color=sub, lw=1, ls=":"); d.text(105, .055, "chance", color=sub, fontsize=8)
d.set_xscale("log", base=2); d.set_xticks(ts); d.set_xticklabels([str(t) for t in ts]); d.set_xlim(90, 16000); d.set_ylim(0, 1); d.set_xlabel("training step"); d.set_ylabel("unit already on its fated bin"); d.set_title("When is it called? Alone for 400 steps, then the crowd", loc="left", color=ink, fontsize=11)
fig.suptitle("modadd 59, 128 units: what in the init calls a unit's frequency (rung 9i; means over seeds, dots = single runs)", x=.01, ha="left", fontsize=10, color=sub); fig.tight_layout(rect=(0, 0, 1, .97)); fig.savefig(sys.argv[1], dpi=200)
