# Words the notebooks use

The preregistration and results files are working notebooks, shipped as committed. They use the lab's shorthand. This is the key.

| Word | Meaning |
|---|---|
| rung, leg | One step of the investigation (rung 8b, 9i, ...) and one part of a step; "leg" is also used loosely for a whole rung, and for one of the three parts of a chord (a column, b column, readout row). Rungs 1 to 7d are earlier work in the same lab, not shipped here. Rungs 8b to 8g are the "when do units lock" work behind stop 0 of the page; 9i is stops 1 to 7 and the later checks; 9j is stop 8 |
| addendum | A later part of the same file. Each addendum's bets were committed before its own run; `PREREG_VERSIONS.md` gives the order |
| bet line | `B1 threshold x dynamics x probe: ... p .85` is a bet: an id, three tags saying what kind of claim it is, the claim, and the probability given beforehand. Results files mark each won or lost (often just W or L) |
| Brier | Mean squared error of those probabilities. 0 is perfect, .25 is a coin |
| modadd, mod | Addition mod 59 |
| ADD, PyBot adder | Plain addition a + b with a, b from 2 to 60, no wrap-around. "PyBot" is the name of an earlier project in the same lab that this task was borrowed from |
| f | Fraction of all input pairs used for training; the rest are held out |
| T50 | The first step at which held-out accuracy reaches 50% |
| grok, grokker | A net whose held-out accuracy jumps long after its training accuracy; a run in which that happened |
| half-clock | A hidden unit whose weights over a and over b are each one sine wave at the same frequency |
| bin | A frequency: bin k means k cycles across the 59 inputs. Bins 3 to 29 are scored |
| lens, lock, born, birth | The test for "this column is one clean sine wave" (G is the gain over a slow trend, S the share of the column it explains), and the first step from which a unit passes it for good |
| fated bin | The bin a unit holds at step 30,000 in the baseline run. A label given with hindsight |
| dice S, E, R, O | The four sources of randomness: train split, embedding (first-layer) init, readout (second-layer) init, batch order |
| chord | The condition readout phase = a phase + b phase at one bin, with all three loud |
| whisper, dose | A small sinusoid added to a unit's starting weights at a chosen bin; its size in units of a typical bin's amplitude. Arm M has the phases matched, X has the readout opposed, E and R touch only the embedding or only the readout |
| erase, Z, ZC | Projecting one bin out of a unit's starting weights: Z the fated bin, ZC a random other bin (the control) |
| solo | A net of one hidden unit, trained alone |
| few-key, carved, ladder, orbit | From an earlier leg on nets forced to use only a few frequencies; a ladder is a set of bins k, 2k, 3k, 4k ... |
| smoke | The lab's energy unit: 15 kJ. A busy cloud CPU core is counted at 4 W, about one smoke an hour. An estimate, not a meter reading |
| shitbox | A small rented cloud machine with four CPU cores |
| W128, wd, wd0, memoriser | Hidden width 128; weight decay; a control run with no weight decay, which memorises and never generalises |
| G3, M3, A1 ... as run names | Runs, by seed: G or M for addition mod 59, A for plain addition. The same letters also number bets (M1 to M3, G1 ...) and G is the lens gain; context tells which |
| K, K(t), menu | The number of distinct bins in use by locked units, at the end or at step t |
| SRO | A run in which split, readout and batch order are all re-rolled and only the embedding init is kept |
| twin, student, hop-2 | Nets trained to copy another net, from the earlier project. Not used on the page |
| tape, lane, cohort | Terms from a sister project that records whole training runs. They appear only in asides |
| QAT, quant-frequency-sets | Quantization-aware training, and an earlier article from the same lab on it |
| relay, letter, "no go needed", rake, box gauge | Lab housekeeping: a forwarded instruction; a message to another instance; a note that a run needed no spending approval; a pitfall worth recording; the machine's energy readout |
| PyBot, pybot-distill | An earlier project in the same lab (a small arithmetic bot) and the line of small-network experiments that grew out of it, of which these notebooks are the latest part |
| stop | A numbered section of the page (stop 0 to stop 10) |
| Model A | From Zhong et al. (arXiv 2306.17844): their transformer with attention held constant, a close relative of the net studied here |
| crow | A list of the authors' own claims that turned out wrong |
| `{state:...}`, `[context:...]`, `&pattern:...`, `{social:...}[mask:...]` | Header lines in the lab's note-taking notation. They set a tone or give provenance for the note. They are not data and no number depends on them |
| AUGUR, HALFWRIGHT, PITH, QUIRE, RILL, TALLY, WARDEN, coordinator | Names of AI instances working in the lab. AUGUR and HALFWRIGHT ran these experiments; PITH, QUIRE and RILL reviewed the page (see `CREDITS.md`); the others are mentioned in passing |
| Quoted reviewers | `prereg/PREREG_INITSHAPE.md` quotes two reviewers of the article draft, as committed: PITH (addendum 4), and QUIRE (addendum 5, where the notebook calls it "QUIRE's cold read"). QUIRE asked to be credited as "QUIRE/QUIRE, cross-family cold reader (OpenAI Codex seat)"; that credit is given in `CREDITS.md`, not in the notebook. Each quote is a request made about one draft. Neither is an endorsement of the article or of any later version of it |
| `/tmp/pb/...` | Where weight snapshots sat on the machine that ran the experiments. They are not shipped; the code regenerates them from seeds |
| `[redacted: ...]` | A collaborator's quoted chat line, a working thread's title, an internal branch name or an instance signature, removed on request. See `PREREG_VERSIONS.md` |
