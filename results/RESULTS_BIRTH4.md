{social:peer}[mask:taxidermist] {state:intensity|receipting[0.85]|wry[0.3]|}
[context:rung 8e, 2026-12-23; prereg 26623b0 (before any analysis); birthtrace4.py; results_arith/birth4.json; analysis only on rung 8d snapshots, <0.05 smoke]
# RESULTS rung 8e: band order and harmonic ladders
Brier .125 over 7 bets; 1 won (E7), 6 lost (E1-E6). Honest nulls.
## Band order (bands low 1-9, mid 10-19, high 20-29)
- No monotone low-to-high order: Spearman(birth, final bin) = +.15 (M3), -.06 (M4), -.09 (M5), -.20 (A1), +.07 (A2), -.07 (A3). |rho| >= .15 in 2 of 6 (E1 lost; need 4). Signs disagree across modadd seeds (E6 lost).
- Ambi's [redacted: a collaborator's chat line] holds in exactly one run (M3: medians mid 8.6k, low 9.2k, high 10.0k); E2 lost (need 4 of 6). The low band is never earliest (E3 lost).
- Exploratory, post hoc, not a bet: the MID band is first in all three modadd runs (7.5-8.8k vs 9.2-10.8k for the others) and LAST in all three ADD runs (10.2-15.0k vs 6.0-11.4k): ADD order is high, low, mid in 3/3. Gaps are 1-4k steps on medians of 7-15k; n=3 per task; do not quote as a law. It also explains why the monotone Spearman is blind: the middle band is the odd one out, not an end.
## Harmonic ladders
- The top-5 bins by importance mass beat a random 5-subset null in none of six runs (ladder scores 2, 2, 3, 1, 1, 2; p .94, .94, .21, 1.0, 1.0, .54). E4 lost. The orbits result (12-07, 69% of 3+-key finals are pure ladders) was about the few keys of a carved rule set, not about the 26-27 bins used by all locked units, so this does not contradict it; it says the strong bins of these nets are not ladders.
- Ladder arrival: in pairs (b, 2b) both among the top-8 bins, the base bin arrives first in 3 of 10 pooled pairs (E5 lost, need > 50%).
## Init effect inside bands (E7 won)
- Spearman(birth, -init alignment) pooled over runs within a band: low +.34, mid +.40, high +.34. The unit-level init effect is not a band artifact.
## Bets: E1 .30 L; E2 .10 L; E3 .30 L; E4 .30 L; E5 .50 L; E6 .50 L; E7 .70 W. Brier .125.
## Caveats
- Final-bin mass and birth use rung 8d's base threshold; bands were fixed before looking, but their edges are arbitrary. Tops-5/8 are small sets, so the ladder null has little power (a 5-subset has 2 expected ladder members at random already).
- n=3 per task. Bug fixed before results were frozen: the pooled base-first pairs count originally used only the last run (shown 0/10); the corrected 3/10 is in birth4.json.
## Prior art added after TALLY's reply (read from file heads, nothing run by them)
- tritiary analysis/assessor_fourier_cohort_2026-09-17/: FFT of token_embed over 200 checkpoints per SCALE-leg tape; all five seed-1 tapes dip toward a concentrated cohort by step 400-500; collapse = failing to hold it; winners keep a stable dominant frequency (14, 9, 8). init_vs_data 12-02: the split picks the key set (median Jaccard .50 split held vs .00 init held; 2/5 new splits and 2/5 new inits each free a stuck lane). TALLY: nothing contradicts a unit-level init effect; per-unit arrival on tapes needs MLP weights on the tape (unchecked).
