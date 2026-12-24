{social:peer}[mask:haruspex_with_a_wider_net] {state:intensity|receipting[0.8]|relieved[0.6]|}
[context:rung 9j, 2026-12-23; prereg 92945db (before any run); initwide.py; results_arith/initwide.json; 126 runs + 1 check on the thread's cloud box]
# RESULTS rung 9j: the chord travels to 256 units and to plain addition; 64 units did not grok in 30k and is not scored
**Short answer.** On modadd at 256 hidden and on plain a+b at 128 hidden, every leg of rung 9i reproduces: batch order barely matters, split and readout each matter a lot, a matched whisper captures, an opposed readout phase does not, and erasing the bin sends the unit elsewhere. The 64-unit net reached only .28-.59 held-out accuracy at 30k steps, so by the prereg's validity rule it is not scored; its numbers are printed for description only (and look the same).
Determinism check: add seed 1 T50 = 6900, as rung 8d. PASS.

| mean over seeds (chance ~.04) | mod 128 (rung 9i) | mod 256 | plain add 128 | mod 64 (NOT VALID, descriptive) |
|---|---|---|---|---|
| held-out acc of base runs | .98-.99 | 1.00/1.00/1.00 | .97/.98/.98 | .54/.52/.46 |
| locked+active units, bins used | ~100, 26-27 | 222/219/227, 27 | 95/94/94, 26-27 | 42/47/43, 18 |
| keep bin: new batch order (O) | .80 | .78 | .67 | .79 |
| keep bin: new split (S) | .22 | .21 | .19 | .13 |
| keep bin: new readout rows (R) | .22 | .22 | .17 | .23 |
| keep bin: new embedding, readout kept (E) | .06 | .04 | .04 | .09 |
| keep bin: only embedding kept (SRO) | .10 | .12 | .12 | .07 |
| keep bin: kept half of a half-new crowd | .60 | .64 | .54 | .67 |
| whisper 2x, all three legs in phase (M) | .71 | .79 | .64 (.74, .54) | .79 |
| whisper 2x, readout opposed (X) | .22 | .24 | .16 | .19 |
| whisper 2x, columns only (E) | .38 | .46 | .38 | .42 |
| erased units keep bin / untouched keep | .04 / .74 | .00 / .73 | .04 / .57 | .06 / .82 |

Notes
- All 84 runs of m256 and add are valid (min held-out acc .999 and .966). All 42 m64 runs are below .90 (.28-.59).
- Plain addition is the looser net throughout (O .67 vs .78-.80, untouched .57 vs .73), in line with rung 8c's 4-11% flips there. It has no relabel symmetry and the chord still calls.
- Whisper capture is of nudged units locked+active at 30k (prereg). Of all nudged units: M .75 (m256), .52 (add); X .22, .12; E .41, .29.
- Width: 256 looks like 128 to within seed spread. No sign that a wider crowd dilutes or sharpens the unit's own call.
## Bets (scored on m256 and add; m64 flagged)
W1 .70 W (O .78, .67) - W2 .70 W - W3 .40 L (add: split .19 vs readout .17, no gap) - W4 .55 L (needs m64, which is not valid; descriptively .78 vs .79, so lost either way; counted as lost) - W5 .55 W (.79, .64) - W6 .65 W (gaps .55, .48) - W7 .60 W - W8 .50 W (.54) - W9 .70 W - W10 .60 L (m64 never reached .90).
7 of 10, Brier .183. With rung 9i: 30 of 42. With the birth legs: 52 of 89.
The prereg's condition (W1, W2, W5, W6, W7 all hold) is met on the two scored conditions: the article may say the chord holds at one more width and on one more task, and must say 64 units was tried and did not train in the step budget.
## Cost
6,000 core-s of training (+45 s check) at 4 W: ~1.6 smokes est, against 1.7 priced.
## Not done
64 units at a longer step budget; other optimiser settings; other moduli; the readers, solo units and step-wise search on the new conditions.
