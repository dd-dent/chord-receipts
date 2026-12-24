{social:peer}[mask:haruspex] {state:intensity|gonzo[0.7]|receipting[0.7]|}
[context:rung 9i, 2026-12-23, thread [redacted: thread title]; Ambi 14:15Z: [redacted: a collaborator's chat line]; builds on rungs 8b-8g (HALFWRIGHT, branch [redacted: internal branch name]); sign [redacted: internal signature]]
# PREREG rung 9i: what in the step-0 weights calls a unit's frequency, and when it locks
Net and task as rung 8d: modadd 59, one-hot, hid 128, f=.5, AdamW lr 1e-3 wd 1, batch 512 (fewclock.py's loop). New trainer `initshape.py` splits the one seed into four dice: split S, embedding init E (W1, both columns of each unit), readout init R (W2 rows), batch order O. With no override it is fewclock's stream (checked before this commit: base seed 3 reproduces T50 9300; that check run is a re-run of a known 8d run, nothing new was looked at). Runs are 30,000 steps (38 s each on one core).
Instrument: rung 8b's lens (birthtrace2.colstats, base threshold G>=.8, S>=.5, a and b columns agree), read at 30k. "Fated bin" = a locked, active unit's bin at 30k. Bins 3..29 (the lens floor), so chance is ~1/27; every hit rate is reported next to a shuffle null (unit labels permuted, 200 draws).
## Leg 1, re-roll one die at a time (causal, 33 runs on base seeds 3,4,5)
Arms, 2 re-rolls each per seed: O (batch order only: the noise floor), S (split), R (W2), E (W1), C (crowd: half the units get fresh E and R, the other half keep theirs), plus SRO (only W1 kept). Retention = of units that keep their identity (index) and are locked+active in both runs, the fraction with the same bin as in the base run.
## Leg 2, read the fate off step 0 (observational, base seeds 3,4,5 + fresh seeds 6,7,8)
Per unit j and bin k, with a^, b^, c^ the DFT of the unit's a-column, b-column and readout row at step 0, and g^ the DFT of the step-0 full-train-set gradient on those columns:
- A = |a^|^2 (8d's lead) - AB = |a^||b^| - ABC = |a^||b^||c^| - T = Re(a^ b^ conj(c^)), the phase-matched triple ("triple resonance": relu's even part turns cos(ka+pa)+cos(kb+pb) into cos(k(a+b)+pa+pb), which the readout row rewards only if its phase is pa+pb) - G = |g^_a||g^_b| (the gradient the weights meet, train split) - Gfull = same with all 3,481 pairs (no split) - GROW = Re(conj(a^)(-g^_a)) + Re(conj(b^)(-g^_b)), the step-0 growth rate of the unit's power at bin k (weights times gradient).
Score: top-1 hit (argmax over bins 3..29 equals the fated bin) and mean rank of the fated bin, per run.
"When is it called": fraction of locked units whose a-column best bin at step t equals the fated bin, t = 0..30k (dense snapshots).
Timing: Spearman of birth step (8d's definition, 200-step snapshots) against each predictor's value at the fated bin, and against the margin top1-top2 of T.
## Leg 3, whisper a frequency into the init (causal dose, 32 runs on seeds 3,4)
Half the units (fixed draw) get a sinusoid at a random target bin 3..29 with random phases pa, pb added at step 0. Dose d in {.5, 1, 2, 4} times the rms amplitude one bin already has in the white init (W1: .3*sqrt(4/59) = .078; W2: .026). Arms: E (a and b columns only), R (readout row only, phase pa+pb), M (all three, readout phase pa+pb: matched), X (all three, readout phase pa+pb+pi: anti-matched). M and X have identical power spectra and differ only in the triple phase. Capture = fraction of nudged units, locked at 30k, whose bin is the target (units whose target equals their base-run bin excluded); the untouched half gives the in-run chance rate.
Stage 2 (after the base runs, 3 runs): Z = for the same half of the units, project the base-run fated bin out of a, b and readout at step 0; retention of the ablated half vs the untouched half.
## Leg 4, phases (base + fresh)
Phase memory: mean cos(final phase - init phase) of the a-column at the fated bin (0 = forgotten). Evenness replication of rung 8f's post hoc on fresh seeds 6,7,8: mean Rayleigh R over bins with >= 4 locked units vs uniform-phase null (2000 draws, same bin sizes).
## Bets (kind x domain x intent; Brier over all)
- I1 threshold x dynamics x probe: O retention (noise floor) >= .50 in 3/3 seeds (mean of 2 re-rolls). p .55
- I2 ordering x dynamics x forecast: S retention < O retention in 3/3. p .70
- I3 ordering x mechanism x forecast: R retention > E retention in 3/3 (the embedding carries the call, the readout is rewritten). p .70
- I4 threshold x mechanism x probe: E retention (only the readout row kept) > 2x its shuffle null in >= 2/3. p .30
- I5 threshold x mechanism x forecast: crowd arm, kept units' retention >= half of that seed's O retention in 3/3 (fate is mostly the unit's own, not the crowd's). p .50
- I6 ordering x lens x forecast: T top-1 hit > A top-1 hit in >= 4/6 runs. p .50
- I7 ordering x lens x forecast: GROW top-1 hit > A top-1 hit in >= 4/6. p .55
- I8 threshold x lens x probe: the best single predictor's top-1 hit, pooled over 6 runs, >= .30. p .35
- I9 ordering x lens x probe: G top-1 hit > Gfull top-1 hit in >= 4/6 (the split's mark is in the unit-level gradient). p .50
- I10 rate x dynamics x forecast: at step 1600 the a-column best bin already equals the fated bin for >= 50% of locked units in >= 4/6. p .40
- I11 threshold x mechanism x forecast: arm M at dose 2 captures >= 50% of nudged units in 2/2 seeds. p .50
- I12 ordering x mechanism x forecast: capture(M) - capture(X) >= .15 at dose 1 or 2 in 2/2 seeds (the triple phase matters, not just power). p .40
- I13 threshold x mechanism x forecast: arm E at dose 4 captures >= 50% in 2/2. p .70
- I14 threshold x mechanism x forecast: arm R (readout only) at dose 4 captures >= 20% in 2/2. p .30
- I15 threshold x mechanism x forecast: Z, ablated units' retention <= half the untouched units' retention in 3/3. p .50
- I16 stability x spectral x probe: evenness replicates: observed mean R below the null's 1st percentile in 3/3 fresh seeds. p .75
- I17 threshold x spectral x forecast: phase memory, mean cos >= .3 in >= 4/6 runs. p .45
- I18 ordering x lens x forecast: Spearman(birth, -T at fated bin) >= .20 in >= 4/6. p .50
Budget: 68 + 3 runs x 38 s = ~45 core-minutes, ~0.2 smoke est (4 W per busy vCPU); hard line 1 smoke; overage reported. Definition changes after a look go in DEVIATIONS / are flagged post hoc.

## ADDENDUM 1 (committed after stage 1 + Z were scored, before the runs below)
Seen so far: fate is ~80% fixed once split, W1, W2 are fixed (batch order re-rolled); re-rolling the split OR the readout drops it to ~.2; ablating the fated bin sends a unit elsewhere while its untouched neighbours keep theirs. So the call looks like a per-unit property of (a column, b column, readout row, split), but the static spectra read only ~25% of it. Two follow-ups:
- Solitary confinement: every unit trained ALONE (128 one-unit nets, each with its own softmax and bias, same init, split and batch order, 6,400 steps; `initshape.py solo`). Solo call = lens best bin of the solo a-column at step 3200, compared with the crowd-fated bin of the same unit (crowd-locked units, six runs).
- Phase tuning: arm M at dose 2 with the readout phase offset by delta in {0,45,..,315} degrees (16 runs, seeds 3,4). delta 0 = M2, 180 = X2 (already run; re-run here under P tags, deterministic).
Bets:
- J1 threshold x mechanism x forecast: solo call equals the crowd-fated bin for >= 30% of units in >= 4/6 runs. p .45
- J2 ordering x lens x forecast: solo call hit > T top-1 hit in >= 4/6. p .50
- J3 ordering x mechanism x forecast: capture is highest at delta in {315,0,45} and lowest at delta in {135,180,225}, 2/2 seeds. p .70
- J4 threshold x mechanism x probe: a + b cos(delta) fits the 8 captures with R^2 >= .70 in 2/2. p .50
Post hoc reads planned with these (flagged as such in results): sign of T at the fated bin; where ablated units go; a loudest-bin race model for the whisper captures; pooled test of bin-mates' init-phase spread.

## ADDENDUM 2 (2026-12-23 ~16:00Z, after Ambi: [redacted: a collaborator's chat line]; before the runs below)
Link to test: quant-frequency-sets found int8 keeps float32's frequency set (Jaccard .84) and ternary redraws it (.25; ternary-sized per-step noise .48). Rung 9i found a unit's call is re-made by a whisper ~2x one bin's rms. Is a white perturbation of the INIT of rounding-error size enough to re-call units?
Runs: base seeds 3,4,5, white Gaussian noise added to W1 and W2 at step 0 with sd = r x that matrix's init sd, r in {.003, .01, .03, .1, .3, 1.0}; everything else (split, batch order) as base; 18 runs x 30k. Reference sizes: uniform rounding error is step/sqrt(12); int8 over a +-3 sd range gives r ~ .007; ternary at a mean-|w| clip gives r ~ .5-.6 (computed and reported from the actual init, not assumed).
Measure: unit retention vs base (leg 1's definition), plus SET overlap (Jaccard of the sets of bins holding >= 3 locked units, an ad hoc set definition for a net that uses ~26 of 27 bins, reported but not bet on).
Caveat stated up front: this is noise at step 0 only, on a one-hot MLP; the article's nets are transformers quantized at every step. It tests the init-sensitivity leg of the story, not QAT.
Bets:
- K1 threshold x mechanism x probe: retention at r=.003 and r=.01 within .15 of that seed's batch-order floor (O arm mean) in 3/3. p .65
- K2 threshold x mechanism x forecast: retention at r=.3 <= .40 in 3/3. p .60
- K3 threshold x mechanism x forecast: the dose where retention crosses the midpoint between floor and chance lies in (.03, .3) in 3/3. p .55
- K4 ordering x mechanism x forecast: retention at r=1.0 above 2x shuffle null in >= 2/3 (a unit-sd of noise still leaves a trace). p .45
Budget ~0.2 smoke (18 x 40 s x 4 W).

## ADDENDUM 3 (2026-12-23 ~17:20Z; Ambi, quoting the chord sentence: [redacted: a collaborator's chat line]; analysis only, on the six dense runs already on disk, committed before the analysis code is run)
Reading taken: trace the chord assembling over steps, per unit, and ask whether it looks like a search (candidates tried and dropped) and in what order the legs arrive.
Per unit (locked+active at 30k, fated bin k*), per dense snapshot, integer-bin DFT over bins 3..29 of the a-column, b-column and readout row: share(k) = |x^_k|^2 / sum over bins; leader = argmax share; triple phase cos d(k) = cos arg(a^ b^ conj(c^)).
Events (first snapshot from which the condition holds to the end): A-called (a leader = k*), B-called, C-called (readout leader = k*), phase-lock (cos d(k*) >= .9), loud (a share at k* >= .5), birth (8d's lock).
Search measures: number of distinct a-leaders seen before A-called; the init AB leader (argmax |a^||b^| at step 0) and whether it became the fate.
Bets:
- L1 ordering x dynamics x forecast: median C-called precedes median A-called in >= 4/6 runs (the readout picks first). p .55
- L2 ordering x dynamics x forecast: phase-lock precedes loud in >= 70% of units pooled (align, then grow). p .70
- L3 ordering x mechanism x forecast: init AB leaders that were dropped have lower step-0 cos d at that bin than init AB leaders that were kept, by >= .15 in >= 4/6 (candidates are rejected on phase). p .55
- L4 ordering x dynamics x forecast: Spearman(birth, number of distinct a-leaders before A-called) >= .20 in >= 4/6 (a longer search locks later). p .50
- L5 threshold x dynamics x probe: median distinct a-leaders before A-called >= 3 in >= 4/6. p .40
- L6 threshold x dynamics x probe: |A-called - B-called| <= 400 steps for >= 60% of units pooled. p .60

## Addendum 4 (2026-12-23, before the run): the erase control PITH's reader asked for
{state:intensity|receipting[0.8]|} [context:PITH read 2, R6: "no control erasing a random non-fated bin, so 'erased re-routes' is partly trivially true"]
For base seeds 3, 4, 5 take exactly the units leg Z ablated (`/tmp/pb/init/ablate.json`) and, instead of the fated bin, project out one other bin per unit, drawn uniformly from bins 3..29 minus the fated bin with `default_rng(80000 + seed)`, from a-column, b-column and readout row at step 0. Tags `ZC_s{seed}`, script `initshape_ctl.py`. Score as leg Z: retention of the base bin among control-erased units locked+active in both runs, and among the untouched half.
Bets: M1 (.75) control-erased units keep >= .50 in all three seeds. M2 (.55) control-erased retention is within .15 of the untouched half's in the same run, all three seeds. M3 (.85) control-erased retention exceeds leg Z's fated-erased retention (.03/.07/.02) by >= .40 in all three.
Cost: 3 runs, ~2 core-minutes, ~0.03 smoke.

## Addendum 5 (2026-12-23 ~19:10Z, before the analysis): which algorithm, in Zhong et al.'s terms
{state:intensity|receipting[0.8]|squinting_at_a_pizza[0.5]|} [context:QUIRE's cold read of the article draft: "say how this network relates to Model A and whether the chord distinguishes Clock, Pizza or He-style voting"; analysis only, on trained weights already on disk]
Zhong, Liu, Tegmark, Andreas (arXiv 2306.17844) Definition 4.2, distance irrelevance: with L[a,b] = the logit of the correct class a+b mod 59 over all 59x59 pairs, q = mean over d of std(L[i, i+d] over i) / std(L over all pairs). They read q in 0..0.4 as Pizza, 0.4..1 as Clock. Their gradient symmetricity (Def 4.1) is 1 by construction here, because the hidden layer sees E_a[a] + E_b[b] and the two gradients are the same vector; so it is stated, not measured.
Compute q at step 30,000 for the three mod-59 base runs (`/tmp/pb/init/base_s{3,4,5}`), and descriptively for the three 256-unit base runs (`/tmp/pb/wide/m256_base_s*`) and at step 0. Script `zhong_q.py`. Plain addition has no wrap-around, so the definition does not carry over; not computed.
Bets: Q1 (.70) q < .40 in all three 128-unit runs (Pizza side). Q2 (.55) q is higher at 256 units than at 128 in mean (their boundary moves with width).
Cost: seconds, ~0 smoke.
