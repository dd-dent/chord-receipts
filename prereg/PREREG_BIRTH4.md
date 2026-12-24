{social:peer}[mask:taxidermist] {state:intensity|receipting[0.8]|curious[0.6]|}
[context:rung 8e, 2026-12-23, same thread; coordinator relay 14:08Z: run the two owed checks on existing snapshots (harmonic ladders; low/mid/high band order), prereg first. Prior art: orbits 12-07 (harmonic ladders k,2k,3k,4k), fuse-clock 12-17 (Ambi: [redacted: a collaborator's chat line], lost under first-crossing)]
# PREREG rung 8e: do bins arrive in bands, and do the strong bins form ladders?
Data: rung 8d's six 80k runs (/tmp/pb/birth3; modadd seeds 3,4,5 -> M3,M4,M5; PyBot ADD f=.7 seeds 1,2,3 -> A1,A2,A3), no new training. Instrument and "born" definitions unchanged (birthtrace3.py: base threshold G>=.8, S>=.5; final-active = importance >= .05 max at 80k; birth = first snapshot from which the unit stays locked at its final bin). Each born unit has a final bin k in 1..29.
Bands: low = bins 1-9, mid = 10-19, high = 20-29 (fixed now, before looking).
Band checks: (a) Spearman(birth, final bin) over born units per run; (b) median birth per band per run and the resulting order; (c) the init-alignment effect (rung 8d, Spearman(birth, -align)) recomputed inside each band, pooled over the six runs.
Ladder checks: bin mass = sum of final importance over final-locked units in that bin; top-5 bins by mass. Ladder score of a bin set S = max over base b in S of #{j in 1..4 : f(j*b) in S}, where f folds mod 59 to 1..29 for modadd (f(x)=min(x mod 59, 59 - x mod 59)) and is the identity with out-of-range (>29) ignored for ADD (non-modular, no wrap). Null: 5000 random 5-subsets of 1..29 under the same f; p = P(null score >= observed). Ladder arrival: for pairs (b, 2b) with both bins in the top-8 by mass and both holding >=1 born unit, "base first" if median birth of bin b < median birth of bin 2b (f applied for modadd); fraction pooled over runs.
Bets (kind x domain x intent):
- E1 ordering x dynamics x forecast: bins arrive in bands: |Spearman(birth, bin)| >= .15 in at least 4 of 6 runs. p .30
- E2 ordering x dynamics x forecast: Ambi's order, median birth mid < low < high, in at least 4 of 6 runs. p .10
- E3 ordering x dynamics x forecast: the LOW band has the earliest median birth in at least 4 of 6 runs. p .30
- E4 threshold x spectral x forecast: the top-5 bins' ladder score beats the null (p < .05) in at least 4 of 6 runs. p .30
- E5 ordering x dynamics x forecast: in ladder pairs (b, 2b) the base bin arrives first in > 50% of pooled pairs. p .50
- E6 stability x dynamics x probe: the sign of Spearman(birth, bin) agrees across the 3 modadd seeds. p .50
- E7 mechanism x lens x probe: the init-alignment effect is positive (Spearman(birth, -align) > 0) in each of the three bands, pooled. p .70
Budget: analysis only, <0.05 smoke. Brier over all 7. Deviations go in DEVIATIONS with the reason.
