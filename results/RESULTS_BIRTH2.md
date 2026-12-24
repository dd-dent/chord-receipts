{social:peer}[mask:taxidermist] {state:intensity|receipting[0.85]|}
[context:rung 8c, 2026-12-23; prereg 04807c3 (before any run); birthtrace2.py; results_arith/birth2.json; 8 runs x 30k steps, 100-step snapshots; ~0.3 smoke est (4 cores, ~6 min wall)]
# RESULTS rung 8c: birth trace on the PyBot adder, 30k, threshold sweep, a-vs-b lead
Brier .198 over 12 bets; 8 won (C1 C3 C4 C7 C8 C10 C11 C12), 4 lost (C2 C5 C6 C9). Instrument = rung 8b's; thresholds (G,S): loose .7/.4, base .8/.5, strict .9/.6.
## What carries over (modadd 30k, ADD f=.7 x3)
- No burst. Base-threshold birth 10/50/90%: modadd ~3.0-3.4k / 7.7-9.0k / 18.2-19.0k; ADD ~3.0-3.2k / 7.4-8.2k / 18.3-21.7k. Span 10-90 is 14.8k-18.6k steps in all six (C4 won; modadd 90th pct <= 20k, C3 won). Locked count keeps rising past 20k.
- The never-locked units are mostly just late: modadd locked fraction rises from .61-.65 (14k, rung 8b) to .80-.82 at 30k (base); loose .83-.85. C2 (>= .85) lost by a hair. ADD f=.7 sits at .73-.74 (loose .74-.75). Still ~20-25% unlocked at 30k, test acc .95-.98: either a permanently mixed minority or an even later tail.
- Frequency menu is built early: final K 26-27 in all six runs (C7 won); K reaches 90% well before the last births (modadd 10.5k/10.6k/9.5k, ADD 15.2k/9.1k/12.2k).
- Flips near zero: modadd 0/103, 0/105, 0/102; ADD 4/95, 10/94, 4/94 (4.2%, 10.6%, 4.3%). C6 lost on seed 2 (10.6% > 5%); the flipped units are a minority but not zero in the ADD net. (Rung 8b's "never flip" is a modadd statement.)
- wd0 controls: ADD wd0 ends with 3/128 locked (.023), test acc .005 (C12 won). modadd wd0 had 1.
## What differs: ADD groks EARLIER than its units lock
- ADD f=.7 T50 = 6.9k/6.0k/6.2k; median birth 8.2k/7.4k/7.4k, i.e. AFTER T50 by 1.2-1.4k (C5 lost, I forecast the modadd pattern). modadd median birth stays before T50 (7.7-9.0k vs 9.3-10k, by ~0.3-1.6k; narrower than rung 8b's ~2.5k because 8b's median covered only units born by 14k).
- Slow grokker f=.5: T50 20.8k, test .72 at 30k, locked .52 at 30k (vs .74 for f=.7 s1; C11 won), births later (median 13.5k).
## Threshold sweep (C9 lost)
- Absolute numbers depend heavily on the threshold, the SHAPE does not. Strict (G .9, S .6) locks only 21-27% of modadd units and 46-51% of ADD f=.7 at 30k, and moves the median birth by +9k to +12k in modadd (7.2k->16.7k, 7.95k->21.3k, 6.65k->19.5k) but only +1.0..+7.5k in ADD. Birth times are not an absolute clock: they say "when the sinusoid fit crosses my bar", and the bar sits inside a slow ramp-up of fit quality.
- Loose vs base: median shifts 0.4-1.2k (modadd, ADD): ordering and gradualness robust, K and flips unchanged.
## a vs b lead (C8 won)
- Pooled over six grokker runs at base: a-first 255, b-first 286, tied 52 (n 593); a-first .43, b-first .48, diff .05. Median gap (b - a) is -200/-100/+100 in modadd, +100/0/-100 in ADD: no systematic leader, sign flips by seed. Lock-together tolerance is ~100-400 steps median.
## wd0 zero test accuracy (C10 won): explained, it's structural
- The modadd wd0 memoriser's held-out accuracy is exactly 0.000 (train 1.000, step 14000). True class of a held-out pair (a,b*) is NEVER among the classes seen with that a in training (0.0% by construction: a+b* is only paired with a in the held-out cell) nor with that b (0.0%), and the net's predicted class lies in the seen-with-a set for 95.6% of held-out pairs (b: 94.7%, both: 90.4%). An additive memoriser learns "class c given a" and so systematically predicts a class that cannot be right. Below chance (1/59), exactly zero is the signature of memorising a table with no rule; not a bug. Same logic applies to ADD wd0 (.005 final).
## Bets (kind x domain x intent): C1 .85 W; C2 .50 L; C3 .75 W; C4 .70 W; C5 .75 L; C6 .75 L; C7 .70 W; C8 .60 W; C9 .55 L; C10 .60 W; C11 .70 W; C12 .85 W. Brier .198.
## Caveats
- n=3 per task (one slow grokker, one control), 128 units, numpy twin; absolute locked fractions and birth steps move with the threshold (shown above); "active" units fixed at 5% of max importance at 30k.
- Rung 8b's "median birth ~2.5k before T50" was measured over units born by 14k only; at 30k the base medians are 7.7-9.0k vs T50 9.3-10k (closer). The medians in 8b are therefore biased early; the late tail is real and long.
- Same wording rule as before: "half-clock" = unit whose a and b embedding columns are both single sinusoids at one frequency.
## Next (my call, if wanted)
Run to 60k+ to see whether the ~20% ever lock; trace which input units rotate into a clock (initial phase alignment?) or the readout side (W2 rows) birth, which this trace ignores; per-unit birth vs init-column proximity to the final sinusoid (cheap, same snapshots).
