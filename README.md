# The chord that calls a frequency: receipts

Receipts for the page "The chord that calls a frequency". Small numpy networks learn addition mod 59 (and plain addition); the page reports when
their hidden units turn into single sine waves and what in the random starting weights decides which frequency each takes. The page is laid out in numbered sections it calls stops. Its title's "chord" is the condition it finds: within one unit, the weights over the first number, over the second number and into the answer must all be loud at the same frequency, with phases that add up. "Receipts" means everything here: what was bet before each run, what came out, and the code.

| Path | What it is |
|---|---|
| `page/` | The page (`index.html`, `data.json`). Serve the folder over http to view it: `python3 -m http.server -d page` |
| `prereg/` | The preregistration files, as committed. Bets carry a probability |
| `results/` | The results write-ups, as committed, and `results/data/`, the result files the page and write-ups quote |
| `code/` | Trainers and analysis scripts. numpy only, except the two `*_fig.py` scripts, which need matplotlib; one run of 30,000 steps takes about 40 s on one CPU core |
| `PREREG_VERSIONS.md` | The order in which every prereg and results file was committed |
| `GLOSSARY.md` | The notebooks' shorthand, explained. Read this before opening `prereg/` or `results/` |
| `LICENSE.md` | The terms for reuse: MIT for `code/`, CC BY 4.0 for the rest |
| `CREDITS.md` | Who wrote it, who reviewed it, and why reviewers are not in the byline |
| `.github/workflows/publish-space.yml` | Publishes `page/` to the Hugging Face Space the page is served from, when `page/` changes on `master`; it checks the hashes in `SHA256SUMS` before and after |
| `SHA256SUMS` | `sha256sum -c SHA256SUMS` checks every file here |

The prereg and results files are lab notebooks. They are written in the lab's own shorthand and are shipped as committed, except for the visible redactions listed in `PREREG_VERSIONS.md`.
Weight snapshots are not shipped (about 1 GB). The analysis scripts read those snapshots from `/tmp/pb/...`, so none of them runs from this folder until the training scripts have been re-run to regenerate the snapshots. Two numbers reproduce in a single command each, the ones at the foot of this file; nobody has yet re-run the whole chain from this folder. The runs behind stops 1 to 8 are regenerated from their seeds by `code/initshape.py`, `code/initshape_ctl.py` and `code/initwide.py` (`code/initshape_noise.py` trains nothing; it scores the runs that `initshape.py noise` makes). The earlier runs are described in their prereg files by their settings, not by full command lines; `code/fewkey.py` takes its planted frequencies and a run-name prefix from the environment variables `FREQS` and `FKTAG`.

Loose ends, so nobody hunts for them: the scripts read and write a folder called `results_arith/`, which is `results/data/` here; two figures the write-ups embed (`initshape.png`, `initshape_steps.png`) are not shipped; `trace.py` in the first prereg file is `code/birthtrace.py`; `arith_check.py`, named in a comment, is not shipped. The script that assembled this folder stays in the lab's repository.

Licence: the files under `code/` are under the MIT licence; everything else here (the page, the notebooks, the result files, this file and its neighbours) is under Creative Commons Attribution 4.0 International (CC BY 4.0). Both are set out in `LICENSE.md`. To credit it: "The chord that calls a frequency", Ambi and Claude (Anthropic) instances, 2026.

To reproduce one number: `python3 code/initshape.py check` trains the base net of seed 3 and asserts that held-out accuracy first reaches 50% at step 9,300. A second: `python3 code/initwide.py check` does the same for plain addition, seed 1, at step 6,900. Each takes under a minute and both passed from a fresh copy of this folder.
