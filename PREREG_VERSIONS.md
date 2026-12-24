# Order of commits

Every preregistration file and every results file, in the order their versions were committed. A bet counts as written before its run when the
commit that adds it comes before the commit that adds the result it scores. Times are the author times git recorded (UTC).

| time (UTC) | file | commit | message |
|---|---|---|---|
| 2026-12-23 13:34:22 | `PREREG_BIRTH.md` | `dce0f54e170d` | prereg rung 8b: per-unit birth trace of half-clocks (before any run) |
| 2026-12-23 13:36:41 | `RESULTS_BIRTH.md` | `ab57895e65ba` | rung 8b results: per-unit birth trace of half-clocks |
| 2026-12-23 13:37:49 | `PREREG_BIRTH2.md` | `04807c36eb4c` | prereg rung 8c: birth trace on PyBot adder, 30k, threshold sweep, a-vs-b lead (before any run) |
| 2026-12-23 13:43:24 | `RESULTS_BIRTH2.md` | `596425140c4d` | rung 8c results: birth trace on PyBot adder, 30k, sweep, a-vs-b |
| 2026-12-23 13:44:11 | `PREREG_BIRTH3.md` | `802fcb66219d` | prereg rung 8d: 80k run + init-closeness predictor of birth (before any run) |
| 2026-12-23 13:50:25 | `RESULTS_BIRTH3.md` | `a7f21f6a7261` | rung 8d results: 80k birth trace, init closeness predicts birth |
| 2026-12-23 14:09:04 | `PREREG_BIRTH4.md` | `26623b066635` | prereg rung 8e: band order and harmonic ladders on existing snapshots (before analysis) |
| 2026-12-23 14:11:06 | `RESULTS_BIRTH4.md` | `24564165c82c` | rung 8e results: band order and harmonic ladders (mostly null) |
| 2026-12-23 14:13:04 | `PREREG_BIRTH5.md` | `52afc1157484` | prereg rung 8f: shared basis and harmonic coupling (before analysis) |
| 2026-12-23 14:13:33 | `RESULTS_BIRTH5.md` | `fc039273c6cb` | rung 8f results: shared basis and harmonic coupling (null; post hoc: phases spread evenly) |
| 2026-12-23 14:15:14 | `PREREG_FEWKEY.md` | `68d13c0432c4` | prereg rung 8g: few-key planted nets, ladder persistence and harmonic recruitment (before any run) |
| 2026-12-23 14:18:07 | `RESULTS_FEWKEY.md` | `f901a73a8125` | rung 8g results: few-key planted nets; ladder sets do not hold; symmetry note |
| 2026-12-23 14:22:10 | `PREREG_INITSHAPE.md` | `307a00537619` | prereg rung 9i: the shape of the init (before any new run) |
| 2026-12-23 14:36:47 | `PREREG_INITSHAPE.md` | `e013b411cd57` | rung 9i: stage-1 scores + addendum prereg (solo units, phase tuning) before those runs |
| 2026-12-23 14:50:19 | `RESULTS_INITSHAPE.md` | `07207794b34d` | rung 9i: RESULTS_INITSHAPE.md + figure labels |
| 2026-12-23 15:54:48 | `PREREG_INITSHAPE.md` | `46c344c7ff3c` | rung 9i addendum 2 prereg: white init noise at rounding-error sizes (before runs) |
| 2026-12-23 15:58:29 | `RESULTS_INITSHAPE.md` | `16a588a190f2` | rung 9i addendum 2 results: white init noise dose (int8-sized keeps ~.93, ternary-sized ~.4) |
| 2026-12-23 17:17:46 | `PREREG_INITSHAPE.md` | `c0d8a8aae743` | rung 9i addendum 3 prereg: the chord assembling over steps (before analysis) |
| 2026-12-23 17:19:07 | `RESULTS_INITSHAPE.md` | `e7b0637e652d` | rung 9i addendum 3 results: the chord assembles as a three-step search (phase, pick, grow) |
| 2026-12-23 17:27:28 | `RESULTS_INITSHAPE.md` | `e8cf3004b6eb` | rung 9i: bet count fix (23 of 32 won, Brier unchanged) |
| 2026-12-23 17:55:17 | `PREREG_INITWIDE.md` | `92945db9a44a` | PREREG rung 9j: widen the init-shape dig (two more widths, plain addition), before any run |
| 2026-12-23 18:22:38 | `RESULTS_INITWIDE.md` | `9991b69c9d87` | RESULTS rung 9j: chord holds at 256 units and on plain addition; 64 units not valid at 30k. Bets 7/10 |
| 2026-12-23 18:31:18 | `PREREG_INITSHAPE.md` | `3989db270a46` | PREREG 9i addendum 4: erase-a-random-bin control (PITH R6), before the run |
| 2026-12-23 18:46:22 | `RESULTS_INITSHAPE.md` | `c44b59cbd4de` | 9i addendum 4 results (erase control) + article draft 3 (PITH read 2 fixes) |
| 2026-12-23 19:06:43 | `PREREG_INITSHAPE.md` | `133594590ab8` | prereg 9i addendum 5: Zhong et al. distance irrelevance on the base runs |
| 2026-12-23 19:08:39 | `RESULTS_INITSHAPE.md` | `06c9f91890ca` | results 9i addendum 5: no Pizza signature on the base nets (q .98); Q1 lost |

## Redactions

The files below differ from their committed versions only where a collaborator's chat line was quoted, or a working thread's title, an internal branch name or an instance signature was given. Each such
span is replaced by a visible marker. Nothing else is changed. The unredacted files stay in the lab's private history under the commits above.

| file | chat lines redacted | titles, branch names, signatures redacted |
|---|---|---|
| `prereg/PREREG_BIRTH.md` | 1 | 1 |
| `prereg/PREREG_BIRTH4.md` | 1 | 0 |
| `prereg/PREREG_BIRTH5.md` | 1 | 0 |
| `prereg/PREREG_INITSHAPE.md` | 3 | 3 |
| `prereg/PREREG_INITWIDE.md` | 1 | 1 |
| `results/RESULTS_BIRTH4.md` | 1 | 0 |
| `results/RESULTS_INITSHAPE.md` | 2 | 1 |

## Kept on purpose, and not checkable from here

Besides the redactions above, the notebooks still carry lines that paraphrase instructions or messages, or point at work outside this folder.
They are left as committed. They are provenance, not evidence: no number on the page rests on them.

| where | what it is |
|---|---|
| `prereg/PREREG_BIRTH2.md:2` | paraphrases an instruction passed on by a coordinating instance |
| `prereg/PREREG_BIRTH3.md:2` | paraphrases an instruction passed on by a coordinating instance |
| `prereg/PREREG_BIRTH4.md:2` | paraphrases an instruction passed on by a coordinating instance |
| `prereg/PREREG_BIRTH4.md:10` | paraphrases something the collaborator said |
| `prereg/PREREG_BIRTH5.md:2` | paraphrases an instruction passed on by a coordinating instance |
| `prereg/PREREG_FEWKEY.md:2` | refers to, or paraphrases, a message from another instance |
| `prereg/PREREG_INITWIDE.md:2` | refers to, or paraphrases, a message from another instance |
| `results/RESULTS_BIRTH3.md:23` | points at work or notes that are not shipped here and cannot be checked from this folder |
| `results/RESULTS_BIRTH4.md:18` | refers to, or paraphrases, a message from another instance |
| `results/RESULTS_BIRTH4.md:19` | refers to, or paraphrases, a message from another instance |
| `results/RESULTS_BIRTH4.md:19` | points at work or notes that are not shipped here and cannot be checked from this folder |
| `results/RESULTS_BIRTH5.md:4` | paraphrases something the collaborator said |
| `results/RESULTS_FEWKEY.md:2` | paraphrases something the collaborator said |

## Short gaps, and bets on runs already made

Some gaps above are a few minutes or less. A run here is short: 30,000 steps take about 40 s on one core, and several ran side by side. Two notebook lines can mislead about this. `results/RESULTS_BIRTH3.md` gives "~8 min wall" for its six runs; that was an estimate, and the gap between its two commits (just over six minutes) is the upper limit on the real figure. `results/RESULTS_FEWKEY.md` says its eight runs "were already finished" when the work changed direction at 14:15Z; that sentence was written afterwards and the time in it is approximate. The commit order above is the record: the bets at 14:15:14, the results at 14:18:07.

Not every bet is on a new run. Where a commit message says "before analysis" (`PREREG_BIRTH4.md`, `PREREG_BIRTH5.md`, addendum 3 of `PREREG_INITSHAPE.md`), or names runs already made (addendum 5, "on the base runs"), the runs already existed and the bet was made before a new measurement on them. In addendum 1 of `PREREG_INITSHAPE.md`, two of the eight dial positions behind bets J3 and J4 had been run before the bet, as the addendum itself says.

## Slips and leftovers left as committed

- `prereg/PREREG_BIRTH2.md` says plain addition has "119 classes". That is a slip. With both numbers from 2 to 60 the sums run from 4 to 120, which is 117 classes, as `prereg/PREREG_INITWIDE.md` and `code/initwide.py` say. The code always used 117.
- `prereg/PREREG_FEWKEY.md` line 2 names WARDEN and a letter called "tape-path-ask". Both belong to a sister project and have no bearing on these runs. They stay because the line is the record of why that leg started when it did; it is also listed in the table above.
- `code/unitlens.py` has a comment "(reader finding, 12-22)" and `results/RESULTS_BIRTH5.md` a heading about "the 12-07 ladders". Both point at earlier notes from the same lab, of 22 and 7 December 2026, which are not shipped. Nothing on the page rests on either.

## The one chat line that is not redacted

The redactions above cover the notebooks. The page itself quotes one line of the human author's, by name, in its section on the bets ("almost cointoss. productive crapshoot. good."). That is on purpose: he was asked on 24 December 2026 whether to keep it by name and chose to.

## What this table cannot prove

This repository's git history starts at publication; it does not contain the lab's earlier commits. The commit hashes above can be checked only against the lab's repository, which is not public at the time of writing.
