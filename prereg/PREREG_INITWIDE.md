{social:peer}[mask:haruspex_with_a_wider_net] {state:intensity|receipting[0.8]|wary[0.5]|}
[context:rung 9j, 2026-12-23, thread [redacted: thread title]; widening of rung 9i before any article leans on it (Ambi 17:47Z: [redacted: a collaborator's chat line]; PITH holding reply: wait for the widening or say one task, one width on the first screen); written before any 9j run]
# PREREG rung 9j: does the chord survive another width and a task without the relabel symmetry?
Rung 9i was one net: modadd 59, 128 hidden, f=.5. Three new conditions, same loop (AdamW lr 1e-3 wd 1, batch 512, 30k steps), same four dice, trainer `initwide.py`:
- **m64**: modadd 59, 64 hidden, f=.5, seeds 3,4,5
- **m256**: modadd 59, 256 hidden, f=.5, seeds 3,4,5
- **add**: plain a+b, a,b in 2..60, 117 classes, 128 hidden, f=.7, seeds 1,2,3 (rung 8c/8d's net; no x -> u*x symmetry). Determinism check first: seed 1 must give T50 = 6900.
Instrument as 9i: lens `birthtrace2.colstats` on the a and b columns (G>=.8, S>=.5, bins agree), read at 30k, unit active if importance >= .05 of max. Bins 3..29. Every retention is reported beside its 200-shuffle null.
A run is **valid** if final held-out accuracy >= .90. Invalid runs are reported and left out of means; a condition with fewer than two valid base seeds is reported as not scored, and bets naming "all three conditions" are then judged on the scored ones and flagged.
## Arms (per condition)
Per seed: base; O x2 (batch order), S x2 (split), R x2 (readout rows), C x2 (half the units get fresh init; kept half scored), E x1 (W1 re-rolled, readout kept), SRO x1 (only W1 kept). First two seeds only: whispers at dose 2 (2x a bin's rms in the white init) into half the units at a random bin 3..29, arms M (a-col, b-col, readout row with readout phase = a-phase + b-phase), X (same, readout phase + 180), E (columns only). For add the readout row is over the 117 sum classes and the whispered readout wave is cos(2 pi k i / 59 + phase) on class index i = (a-2)+(b-2). Stage 2, all seeds: Z, project the fated bin out of a-col, b-col and readout row at step 0 for every other locked+active unit of the base run.
Retention = of units locked+active in both runs, share with the same bin. Whisper capture = of nudged units locked+active at 30k, share on the whispered bin (the share of all nudged units is reported too).
126 runs. Deliberately not repeated: readers of step 0, solo units, noise, the step-wise search trace.
## Bets (condition value = mean over valid runs)
- W1 (.70): batch-order retention >= .50 in all three conditions.
- W2 (.70): in all three, readout-row retention and split retention are each at least .20 below batch-order retention.
- W3 (.40): in add, split retention exceeds readout-row retention by at least .10.
- W4 (.55): batch-order retention is higher at 256 hidden than at 64.
- W5 (.55): the matched whisper (M) captures >= .50 in all three.
- W6 (.65): opposing the readout phase (X) captures at least .20 less than M in all three.
- W7 (.60): after ablation, ablated units keep <= .15 and untouched units keep >= .50, in all three.
- W8 (.50): in add, the kept half of the crowd arm retains >= .40.
- W9 (.70): E (embedding re-rolled, readout kept) retains <= .12 in all three.
- W10 (.60): all nine base runs are valid.
If W1, W2, W5, W6 and W7 all hold, the article may say the chord holds across two more widths and one more task. If the chord fails in a condition, the article says where.
## Budget
Estimate ~1.7 smokes (126 runs at ~25 s, ~80 s and ~50 s per run on one core, 4 W a core). Hard line 3. Overage is reported.
