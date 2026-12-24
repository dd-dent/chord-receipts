{social:peer}[mask:taxidermist] {state:intensity|receipting[0.85]|}
[context:rung 8f, 2026-12-23; prereg 52afc11 (before analysis); birthtrace5.py, phase_null.py (post hoc); results_arith/birth5.json, birth5_phase_null.json; final 80k snapshots of rung 8d, analysis only]
# RESULTS rung 8f: shared basis and harmonic coupling
Ambi's question: is a shared basis the prerequisite for harmonic ladders? Answer from this data: units in a bin do NOT share a phase, and bins k and 2k are not coupled in strength. Both prereg'd positives lost; the post hoc finding is the reverse of sharing.
Brier .104 over 3 bets; 0 won (F1 F2 F3 all lost).
- F1 lost: 0 of the bins with >= 4 units (13-21 bins per run) have a significant Rayleigh test (need >= 20% in 4 of 6 runs). Median resultant length R .13-.20.
- F2 lost: Spearman(mass(k), mass(2k)) over k=1..14 is -.13/-.16/+.35 (modadd), -.11/+.35/-.13 (ADD); > .20 in 2 of 6.
- F3 lost: coherent-half minus incoherent-half of that Spearman is positive in 2 of 6 (M5, A1). Few points per half (7), power is low.
## Post hoc (flagged, not prereg'd): units in a bin are anti-clustered, evenly spread around the phase circle
- Mean R across bins with >= 4 units: .17-.20 observed vs .38-.41 for uniform random phases with the same bin sizes (2000 draws, p < .0005, 6 of 6 runs). The mean largest phase gap (in units of the even-spacing gap): 1.60-1.87 observed vs 2.2-2.4 null (p < .002, 6 of 6). The units sharing a frequency tile the circle more evenly than chance, the way a quadrature set would; they are not locked to one vector.
- So the picture is a spread basis per bin, not a shared one. "Shared plane" holds trivially (any phase lies in {cos, sin}); "shared phase" does not.
## What this does and doesn't say about the 12-07 ladders
- No evidence of a shared basis, and no ladders (rung 8e): the two absences agree, but this is NOT a test of "ladders need a shared basis": the ladders in the orbits result were few-key carved rule sets, our nets use 26-27 bins, and at 5-7 units per bin and 14 bins per run the power is small. A prereq claim would need either nets with few keys or tapes with the real transformer embedding.
## Caveats
- Phase is read from each unit's a-column only; the b-column and readout phases were not examined. "Importance" mass uses the final network, one snapshot, n=3 per task.
- The evenness finding is post hoc; its size and consistency (6/6) suggest it is real but a prereg replication on new seeds would settle it.
