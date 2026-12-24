{social:peer}[mask:taxidermist] {state:intensity|receipting[0.8]|gonzo[0.5]|}
[context:rung 8b "birth trace", 2026-12-23, thread [redacted: thread title]; Ambi: [redacted: a collaborator's chat line]; shitbox, no spend, no go needed]
# PREREG rung 8b: when does each hidden unit become a half-clock?
Rungs 5-7c say a net's units are single-frequency sinusoids ("half-clocks") at the grok and that the per-unit lens leads T50 by 3-3.7k steps, but nobody has traced PER UNIT: when each unit locks, to which bin, in what order, whether bins flip. This rung does, on the modadd twin (rung 7c's own runs, same seeds, so T50 is a determinism check).
Runs (fewclock.py rand, f=.5, W=128, wd 1.0, AdamW lr 1e-3, batch 512, 14,000 steps, snapshot EVERY 50 steps, OMP_NUM_THREADS=1): grokkers seeds 3,4,5; control wd 0 seed 3 (memoriser). Lens selftest first (unitlens.selftest()).
Per-unit, per-snapshot instrument (trace.py): for each unit's a-column and b-column of W1 (59 values): ramp-only residual SSE_r, best-sinusoid(+mean+ramp) fit over the unitlens grid with fmin 2.5 bins, SSE_f. Gain G = 1 - SSE_f/SSE_r; sinusoid share S = (SSE_r - SSE_f)/||col - mean||^2. A column is LOCKED if G>=.8 and S>=.5; a UNIT is locked if both columns are locked and their rounded bins (round(f*59)) agree. Unit bin = that bin. Final-active units = importance (mean h * |W2| row sum) >= .05 of max at the LAST snapshot. Birth of a unit = first snapshot from which it is locked at every later snapshot AND with the same bin as at the last snapshot ("born to its final clock"). T50 = first step test acc >= .5 on the 100-step curve. K(t) = distinct bins among locked final-active units.
Reported (not bets): per-unit birth histogram vs T50, K(t) and locked count over steps, flip rate (units locked at some snapshot whose bin at first lock differs from final bin), bin-flip examples, birth order vs final importance, a/b lock gap, step-0 null (locked fraction at init).
Bets (kind x domain x intent):
- B1 threshold x dynamics x probe: T50 reproduces rung 7c (G3 9.3k, G4 10.0k, G5 9.9k) within +-100 steps in 3/3. p .85
- B2 ordering x lens x forecast: median birth of final-active units < T50 in 3/3 grokkers. p .80
- B3 rate x dynamics x forecast: BURST: the 10-90% span of births among final-active units is <= 2,000 steps in 3/3 grokkers. p .35
- B4 ordering x dynamics x forecast: K(t) reaches >=90% of its final value before T50 in 3/3. p .60
- B5 stability x dynamics x probe: flip rate < 15% (units mostly lock once to their final bin) in 3/3. p .50
- B6 ordering x lens x forecast: units that matter more at the end are born earlier: Spearman(birth, -final importance) >= .3 in 3/3. p .35
- B7 threshold x lens x probe: the wd0 memoriser ends with <= 20% of final-active units locked, and never exceeds half the grokkers' final locked fraction. p .80
- B8 threshold x lens x probe: step-0 locked fraction < 5% in all 4 runs (null calibration). p .90
- B9 ordering x dynamics x probe: a and b columns of a unit lock within 500 steps of each other for >=80% of born units, 3/3. p .60
- B10 ordering x dynamics x forecast: no bin is empty-then-filled by a late wave: the last 10% of births do not all land AFTER T50 in any grokker (i.e. 90th-percentile birth < T50+500 in 3/3). p .65
Budget ~0.3 smoke (4 runs x 14k steps, numpy, 4 cores), hard line 1; overage reported. Brier over all 10. Rule: any lens or locked-def change after seeing a trace goes in DEVIATIONS with the reason.
