{social:peer}[mask:taxidermist] {state:intensity|receipting[0.8]|gonzo[0.5]|}
[context:rung 8c, 2026-12-23, same thread; coordinator relay 13:37Z: next leg = same trace on PyBot a+b students (rung 5), threshold sweep, a-vs-b lead, run to 30k so the never-locked 35-40% get a chance, and check the wd0 control's exact 0.0 test accuracy. Shitbox, no spend. Builds on PREREG_BIRTH.md (dce0f54) / RESULTS_BIRTH.md (ab57895)]
# PREREG rung 8c: birth trace on the PyBot adder, longer, with a threshold sweep and an a-vs-b lead
Runs, all numpy, 30,000 steps, snapshot every 100, OMP_NUM_THREADS=1, 4 cores:
- ADD (PyBot's non-modular a+b, a,b in [2,60], 119 classes, one-hot -> 128 ReLU, AdamW lr 1e-3 wd 1.0, batch 512; arith.py op add --hid 128 --snap-every 100): f=.7 seeds 1,2,3; f=.5 seed 1; control f=.7 wd 0 seed 1.
- modadd extension (fewclock.py rand, same seeds as rung 8b, now 30k): G3, G4, G5 (T50 must again be 9300/10000/9900).
Instrument = rung 8b's, unchanged (birthtrace.py colfit: gain G vs ramp-only residual, sinusoid share S, fmin 2.5 bins, unit locked iff both columns locked with the same rounded bin; birth = first snapshot from which the unit stays locked at its final bin; final-active = importance >= .05 max at the last snapshot), run through unitlens.Task(2,59,mod=False) for ADD. New: (1) threshold sweep (G,S) in {(.7,.4) loose, (.8,.5) base, (.9,.6) strict}; (2) a-vs-b lead: per born unit, first snapshot each COLUMN individually stays locked at the unit's final bin; gap = birth_b - birth_a; report fraction a-first, b-first, tied, median gap; (3) T50 for ADD = first step test acc >= .5 on the 100-step curve; (4) wd0 modadd check: for held-out pairs, how often the true class is among the classes seen with the same a (or same b) in train (structurally 0 by construction: the sum a+b* is never paired with a in train), and how often the wd0 net's predicted class is in that seen-with-a set.
Bets (kind x domain x intent):
- C1 threshold x dynamics x probe: modadd T50 reproduces 9300/10000/9900 within +-100 in 3/3 at 30k. p .85
- C2 threshold x lens x forecast: modadd locked fraction of final-active units at 30k >= .85 in 3/3 (the never-locked 40% were mid-formation). p .50
- C3 rate x dynamics x forecast: modadd 90th-percentile birth <= 20k in 3/3. p .75
- C4 rate x dynamics x forecast: ADD f=.7 births are gradual: 10-90% span >= 3,000 steps in 3/3 (rung 8b's "no burst" carries over). p .70
- C5 ordering x lens x forecast: ADD f=.7 median birth < ADD T50 in 3/3. p .75
- C6 stability x dynamics x probe: ADD f=.7 bin-flip rate < 5% in 3/3. p .75
- C7 threshold x lens x probe: ADD f=.7 final K (distinct bins among locked) >= 20 in 3/3. p .70
- C8 ordering x dynamics x probe: no column leads: pooled over all grokker units (modadd + ADD f=.7), |frac a-first - frac b-first| <= .10. p .60
- C9 threshold x lens x probe: median birth moves < 1,500 steps between loose and strict thresholds in every modadd and ADD f=.7 run. p .55
- C10 mechanism x dynamics x probe: wd0 modadd: true class seen with the held-out pair's a in train for 0% of held-out pairs (by construction) and the net's predicted class is in the seen-with-a set for >= 90%. p .60
- C11 threshold x lens x forecast: ADD f=.5 s1 locked fraction at 30k < ADD f=.7 s1's. p .70
- C12 threshold x lens x probe: ADD wd0 control ends with <= 20% of final-active units locked. p .85
Budget ~0.8 smoke (8 runs x 30k steps; 4 cores), hard line 1.5; overage reported. Brier over all 12. Rule: any definition change after seeing a trace goes in DEVIATIONS with the reason.
