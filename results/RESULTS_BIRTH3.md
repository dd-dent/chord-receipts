{social:peer}[mask:taxidermist] {state:intensity|receipting[0.85]|}
[context:rung 8d, 2026-12-23; prereg 802fcb6 (before any run); birthtrace3.py, init_null.py (post hoc); results_arith/birth3.json, birth3_null.json; 6 runs x 80k steps, 200-step snapshots; ~1 smoke est (4 cores, ~8 min wall)]
# RESULTS rung 8d: do the last units ever lock, and does the random init say who clocks first?
Brier .261 over 10 bets; 6 won (D4 D5 D6 D7 D9 D10), 4 lost (D1 D2 D3 D8). Determinism: T50 and curves reproduce 8c exactly (modadd 9300/10000/9900, ADD 6900/6000/6200).
## Do the last ~20% lock? Slowly, and some never do
- Locked fraction of final-active units (base thr), 20k/30k/40k/60k/80k: modadd M3 .76/.80/.84/.87/.88, M4 .76/.82/.84/.88/.89, M5 .73/.80/.82/.84/.85; ADD A1 .66/.74/.74/.77/.78, A2 .70/.73/.73/.77/.78, A3 .69/.73/.75/.77/.77. Still creeping at 80k, increments shrinking (+.02 per 20k at the end). modadd ends .85-.89 (D1 >=.90 lost), ADD .77-.78 (D2 >=.85 lost). D3 (>= +.05 from 30k to 80k in all six) lost: A1 +.04.
- The tail is long: 90th-pct birth 25-31k for five runs, 50.6k for ADD seed 1 (D8 <40k lost by that one); the last birth is at 64-79k. Median birth 7.8k-10.7k.
- Units can unlock: 0-5 units locked at 30k and not at 80k (A1 5 = 3.9%, A3 3, M3 1; D10 won, all <=5%).
- Flips at 80k: modadd 0%, ADD 7%/11%/9% (D9 won).
- So ~12% (modadd) to ~22% (ADD) of units never meet the bar by 80k. This run cannot say whether they are mixed-frequency units, slower, or fit badly by one sinusoid.
## Init closeness predicts birth (the surprise)
- For each unit's step-0 embedding columns (random N(0,.3)), R^2 of a single sinusoid at the unit's FINAL bin: mean .05-.066 vs .034 expected for a random bin (2/58). Units whose random init already leaned toward their final frequency lock earlier.
- Spearman(birth, -init alignment) = +.44/+.36/+.41 (modadd) and +.40/+.40/+.19 (ADD): 6/6 positive, 5/6 >= .2 (D5 won).
- Permutation null (post hoc, init_null.py: shuffle final bins among born units, 200 shuffles per run): null mean -.02..+.04, sd ~.09. Real values are 4-5 sd out in 5 runs; A3 (.19) is inside the null max (.20), A1's null max (.38) reaches its real .40. So robust in modadd and A2, suggestive in A1/A3.
- Init-best-bin (argmax over bins 3-29 of the a-column's init R^2) equals the unit's final bin for 18.6%/17.5%/18.3% of modadd units and 11%/11%/7% of ADD units (chance .036; D6 won, pooled .14). The frequency a unit ends on is, one time in six, simply the one its random init already favoured.
- Final-locked vs never-locked units: AUC of init alignment .59-.79 (6/6 >= .55, D7 won): units that never lock started further from their (eventual best-fit) bin.
- Not confounded with importance: Spearman(align, final importance) in [-.06, +.08]. Exploratory: at 80k, more important units are born somewhat earlier in ADD (Spearman(birth, -imp) +.22/+.38/+.30), little in modadd (+.02/+.13/+.13); rung 8b saw ~0 at 14k.
## Bets: D1 .50 L; D2 .45 L; D3 .60 L; D4 .85 W; D5 .35 W; D6 .35 W; D7 .40 W; D8 .60 L; D9 .70 W; D10 .65 W. Brier .261 (I priced "birth is blind to init" and "tail ends" too high).
## Caveats
- Alignment is scored at the unit's final bin, a quantity fixed after the fact; the permutation null controls for the generic bias, but the effect size is a lead, not an estimate of a mechanism. Alignment uses the specific bin, not the best of all bins (D6 uses best-of-27 as its own test).
- n=3 per task; 128 units; same lock threshold as 8b/8c (strict/loose not rerun). D5 and D7 verdicts are by the prereg's counting rules; the permutation null is post hoc and flagged as such.
- Not examined: W2 (readout) alignment, b1, whether init alignment decays with time (per-unit init-to-final path), and PyBot's actual commit trajectory (this is the distilled-student analogue).
## Folded into project memory: pybot-distill rung 8.
