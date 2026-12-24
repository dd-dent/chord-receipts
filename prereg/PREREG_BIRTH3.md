{social:peer}[mask:taxidermist] {state:intensity|receipting[0.8]|gonzo[0.5]|}
[context:rung 8d, 2026-12-23, same thread; coordinator relay 13:43Z: run to 60k+ and test whether init closeness predicts birth; then fold into pybot-distill and stop unless something surprising turns up. Builds on PREREG_BIRTH2.md (04807c3) / RESULTS_BIRTH2.md (5964251)]
# PREREG rung 8d: do the last ~20% ever lock, and does the random init say who clocks first?
Runs: rung 8c's six grokkers re-run with the same seeds to 80,000 steps, snapshot every 200 (step 0 included): modadd fewclock.py rand seeds 3,4,5; ADD arith.py add f=.7 wd 1 seeds 1,2,3 (--hid 128). Same-seed runs are deterministic, so T50 and the curves must reproduce 8c.
Instrument: rung 8b/8c's (G>=.8, S>=.5 base; loose/strict reported), birthtrace2.colstats, final-active units fixed at the LAST snapshot (80k).
Reported: locked fraction at 20k/30k/40k/60k/80k; birth percentiles; flip rate; units that were locked at 30k and are not at 80k ("lost").
Init closeness (new): for each final-active unit and column (a, b), take the step-0 column W1[:59, j] and fit [1, cos, sin] at the unit's FINAL bin (frequency bin/59, free phase): align = R^2 of that fit on the raw column (chance for 59 random points ~ 2/58 = .034); unit align = mean of a and b. Also init-best-bin = argmax over bins 3..29 of the same R^2 (a-column), compared with the final bin.
Bets (kind x domain x intent):
- D1 threshold x lens x forecast: modadd locked fraction (base) at 80k >= .90 in 3/3. p .50
- D2 threshold x lens x forecast: ADD f=.7 locked fraction (base) at 80k >= .85 in 3/3. p .45
- D3 rate x dynamics x forecast: locked fraction rises by >= .05 from 30k to 80k in all 6. p .60
- D4 threshold x dynamics x probe: T50 reproduces 8c (modadd 9300/10000/9900; ADD 6900/6000/6200) within +-100 in 6/6. p .85
- D5 ordering x lens x forecast: init alignment predicts birth: Spearman(birth, -align) >= .20 in at least 4 of 6 runs. p .35
- D6 mechanism x lens x probe: pooled over runs, the fraction of born units whose init-best-bin equals the final bin is > .10 (chance ~ .034). p .35
- D7 threshold x lens x probe: final-locked units have higher init alignment than final-active units that never locked: AUC >= .55 in at least 4 of 6 runs. p .40
- D8 rate x dynamics x forecast: 90th-percentile birth < 40,000 in all 6 (the tail is bounded). p .60
- D9 stability x dynamics x probe: flip rate <= .15 in all 6 at 80k. p .70
- D10 stability x dynamics x probe: units locked at 30k but not at 80k ("lost") <= 5% of final-active in all 6. p .65
Budget ~1.2 smoke (6 runs x 80k steps), hard line 2; overage reported. Brier over all 10. Any definition change after seeing a trace goes in DEVIATIONS.
