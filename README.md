# Echo Tax

What happens to a source you only hear once when the wire is full of repeats?

I trained a tiny Transformer from scratch on a made-up news wire. The first chart had a neat twist: **the winning model changed when I changed the scoreboard**. That result did **not** replicate on average. Something less dramatic held up: on the 240 quieter desks, giving every desk equal replay improved code accuracy in all 32 fresh trials.

An ordinary lookup table got **100%**. On this task, use the table.

![Equal replay improved quiet-desk code accuracy on all 32 new wires. The pilot ranking flip did not replicate on average.](echo-tax.png)

**Try it:** download [index.html](index.html) and open it locally. Change the weight of the 16 loud desks. The viewer changes the score, not the training. It contains the hit counts and needs no server, account, script library or internet connection. [Per-fit CSV](scores.csv) · [Pilot plan](DESIGN.md) · [Follow-up plan](FOLLOWUP.md)

## What changed

Each of 256 fictional desks has one arbitrary letter, A–D. A row looks like `msg 0123 | 5f:A`. The number is just noise. Each desk has four distinct training rows and four fresh test rows. The model must predict the letter from the prefix, choosing from **all 256 bytes**. No new desks appear at test time.

- **Volume replay:** each row from 16 loud desks appears 49 times. Each row from the other 240 appears once. The 16 desks occupy 76.56% of the wire.
- **Equal replay:** every row appears four times.
- **Matched:** the 1,024 distinct rows, overall letter frequencies, 4,096 rows per epoch, initial weights, shuffled position indices, 768 updates and 737,280 next-byte targets per fit. The contents at those positions differ. Two layers, four heads, width 64, 101,056 parameters, 12 epochs. The model also learns the digits and punctuation.
- **Scoring:** equal-desk scoring gives every desk one vote. Traffic scoring uses 49:1 weights on the same predictions. The noisy ID changes; the desk code does not. A balanced one-letter guess gets 25% in expectation. A dictionary made from the training rows already knows every answer.

## Results

The pilot used **one** wire and four paired initializations. Under equal-desk scoring, volume → equal went from 49.58% to 67.58%; under traffic scoring it went from 66.60% to 59.67%. The two signs occurred together in only two of four pairs. I froze the follow-up plan **after seeing the pilot**. The hash records are local consistency checks, not external preregistration.

The follow-up redrew the wire and initialization together 32 times. Changes below are paired differences, equal replay minus volume replay, in percentage points. The intervals are descriptive 95% paired t intervals across **32 draws**, not independent messages or forecasts about real-world performance.

| Scoring rule | Volume replay | Equal replay | Change [interval] | Equal wins / 32 |
|:--|--:|--:|--:|--:|
| Every desk equally (primary) | 49.08% | 75.62% | +26.54 [21.14, 31.93] | 30 |
| Original traffic mix | 72.81% | 74.94% | +2.13 [−2.95, 7.21] | 18 |
| Quiet desks only | 46.98% | 75.68% | +28.70 [23.24, 34.17] | 32 |
| Loud desks only | 80.71% | 74.71% | −6.01 [−11.18, −0.83] | 10 |

The traffic interval spans zero. The pilot's ranking flip appeared in **12/32** individual pairs but failed the specified test for a reversal in the means. The subgroup intervals are exploratory, with no multiple-testing adjustment. Average code loss / whole-record loss (bits per code / bits per predicted byte) went from 1.858 / 1.866 to 0.968 / 1.536 at equal weights and 1.078 / 1.809 to 0.997 / 1.538 at traffic weights. Equal and volume replay averaged about 7.12 and 7.02 seconds of training per fit here. Timing is descriptive, not a hardware benchmark.

**Separate check, not pooled:** on eight other wires the correct letter at each training position was aligned between arms. Equal-desk accuracy went from 49.88% to 83.36% (8/8 higher); traffic accuracy went from 76.63% to 84.85% (7/8 higher). This is a stress check with different draws, not a comparison that isolates the effect of order.

## Verify without training

Use normal Python 3.12 with assertions on. From this directory:

```sh
sha256sum -c SHA256SUMS  # on macOS: shasum -a 256 -c SHA256SUMS
python3 -IB verify_all.py
```

The standard-library verifier reconstructs inputs from seeds, checks splits and arm pairing, recomputes scores from saved predictions and per-row losses, checks the CSV and reports 44 pairs, 88 fits, 90,112 held-out code predictions. It does not prove training provenance or recompute logits from weights. No model checkpoints are included.

- `run01/`: pilot generator metadata, per-fit predictions and summary.
- `run02/`: receipt, 32 replication pairs, eight order-control pairs and summary. Each pair records test and training fingerprints, initial and final weight fingerprints, row-order fingerprint, timing, losses and predictions.
- `scores.csv`: one row per fit; accuracy stored as a fraction. The `volume` **column prefix** is a scoring rule, not an arm. `chart.html` is the flat artwork source; `index.html` is the interactive figure.

## Train again

Recorded with Python 3.12.3, PyTorch 2.9.1+cu128 and NumPy 2.5.5, one CPU thread. No GPU, dataset download or API required. Use a disposable environment with compatible PyTorch and NumPy installed. Run offline. Use **new** output directories; the scripts refuse to reuse them. On Linux, enforce the plan's time limits with GNU timeout (or use your platform's equivalent):

```sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir replay
timeout 900s python3 -IB pretrain.py replay/run01
timeout 2400s python3 -IB followup.py replay/run02
python3 -IB verify_all.py replay
```

The last command checks that replay's outputs internally, not that they match the packaged run. Compare predictions and final weight fingerprints separately. Times will differ; exact floating-point agreement is not promised across libraries or processors. Keep the two plans and their locked sources byte-for-byte intact (LF line endings).

**Scope:** this is a finite-budget memorization experiment, not an evaluation of truth, source credibility, real news quality, generalization to unseen desks, useful language ability, or the value of equal weighting in a deployed system.

## Reproducibility note

Built with AI assistance. The published 88 fits were rerun from an extracted copy on the same CPU and software stack. All 52 JSON files agreed after ignoring the timing fields (`fit_s`, `elapsed_s`, `elapsed`), including the predictions and final weight fingerprints. That checks repeatability, not independent replication by another researcher.

The [MIT license](LICENSE) covers the material in this repository. Third-party runtimes retain their own terms.
