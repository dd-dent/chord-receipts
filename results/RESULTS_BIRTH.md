{social:peer}[mask:taxidermist] {state:intensity|receipting[0.85]|}
[context:rung 8b, 2026-12-23; prereg dce0f54 (before any run); birthtrace.py; results_arith/birth.json; 4 runs x 14k steps, 50-step snapshots; ~0.3 smoke est, numpy, 4 cores, ~2 min wall]
# RESULTS rung 8b: when does each unit become a half-clock?
Brier .145 over 10 bets; 6 won (B1 B2 B4 B5 B7 B8), 4 lost (B3 B6 B9 B10). Instrument calibrated first: planted clock net 93% locked, dead net 0%, random init 0%.
## Grokkers G3/G4/G5 (modadd f=.5 W128 wd1; T50 9300/10000/9900 = rung 7c exactly, B1 won; test acc still creeping .76-.81 at 14k)
- NOT a burst. Units lock one by one from ~2-3k steps (first few at 2.0k) to ~11k+: birth percentiles 10/50/90 = 2.8k/6.95k/11.3k (G3), 3.3k/7.35k/11.3k (G4), 2.9k/6.6k/11.3k (G5). 10-90 span ~8.5k steps (B3 lost). Births per 1k steps fairly flat, ~4-11 units per 1k from 3k to 10k, thinning after 11k.
- Median birth is before T50 by 2.3-2.7k (B2 won). The locked count tracks test accuracy (corr .96-.97 over snapshots): the grok is the units locking, not a separate event.
- 90th-percentile birth is ~1.4k AFTER T50 (B10 lost): a late tail keeps joining after test acc passes .5.
- Locked units at 14k: 83/79/78 of 128 active (.65/.62/.61), K = 25/26/26 distinct bins. K reaches 90% of its final value at 8.2k/9.15k/9.3k, before T50 each time (B4 won): the frequency MENU fills before the grok; after that new units mostly pile onto bins already used.
- Never flip: 0 of 83/79/78 locked units changed bin between first lock and the end (B5 won; includes both columns agreeing, 0 units with both locked but different bins). A unit picks its frequency once.
- Order does not follow importance: Spearman(birth, -final importance) = +.05/-.16/-.01 (B6 lost). Locked units are only slightly more important (median 6.4-6.6 vs 5.2-5.6 for unlocked).
- a and b columns lock together-ish, not tightly: median gap 350-450 steps, but only 61%/61%/53% of units within 500 steps (B9 lost, bar 80%). Which column leads: not examined.
- The ~40% never-locked units are weak sinusoids, not different clocks: median gain G .41-.44 and sinusoid share .38-.43 (bars .8 / .5); only 2-8 have one column locked. They may be mid-formation (the grok is unfinished at 14k) or genuinely mixed; this run cannot tell.
## Control wd 0 (memoriser, it has not generalised: final test acc 0.0): at most 1 locked unit (step 14000), 0 at step 0; B7 won, B8 won (step-0 locked fraction 0 in all four runs).
## Bets (kind x domain x intent): B1 .85 W; B2 .80 W; B3 .35 L; B4 .60 W; B5 .50 W; B6 .35 L; B7 .80 W; B8 .90 W; B9 .60 L; B10 .65 L. Brier .145.
## Caveats
- n=3 grokkers + 1 control; one width (128), one task (mod 59 add), numpy twin; it is the same family as rungs 5-7, not PyBot's exact adder (non-modular a+b, f .5/.7 in rungs 2-5). Run on modadd because rung 7c's seeds and T50 were already there.
- "Locked" is a strict threshold (G>=.8, S>=.5, both columns, same bin); birth times shift if the threshold moves. Not swept.
- Final accuracy is only .76-.81 at 14k, so the late tail may be growth that stops later; final counts are lower bounds.
- Test accuracy printed .0 for wd0 at 14k: memoriser; consistent with rung 7c's wd0 never crossing.
## Next (my call, if wanted)
Same trace on the PyBot a+b (non-modular) students from rung 5 (f=.7 groks at ~15k, hop-2 too) to see whether births look the same; sweep G/S thresholds; trace which column (a or b) leads.
