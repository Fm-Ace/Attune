# Model comparison

## Release evaluation

Attune ships v5. The starting point was v3 on GitHub's
[codex/bge-base-activity-classifier branch](https://github.com/Fm-Ace/Attune/tree/94e6b63304f457332274e62500eddfba01d7fb2f).
The main branch at fd54780 had tracking and CSV tools only.

| Synthetic windows | Tasks | v3 correct | v5 correct | False alarms v3 / v5 | Missed distractions v3 / v5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Release | 34 | 204/236 | 215/236 | 24 / 17 | 8 / 4 |
| Sessions | 30 | 195/210 | 196/210 | 13 / 9 | 2 / 5 |
| Desktop | 24 | 108/120 | 113/120 | 8 / 5 | 4 / 2 |
| Total | 88 | 507/566 | 524/566 | 45 / 31 | 14 / 11 |

Both classified all 88 navigation examples correctly. Pooled macro F1 rose
from 91.74% to 94.13%. Brier score fell from 0.0931 to 0.0744 and calibration
error fell from 6.13% to 4.34% on the 478 scored windows. The latter is the
weighted gap between confidence and accuracy in ten-point bands. Desktop
calibration error alone was 6.41%. The biggest remaining error was labeling
useful work as distracting.

The lower endpoint of a paired 95% bootstrap interval for the macro F1 gain
was +0.99 percentage points (2,000 whole-task resamples, seed 42). Treat this
as descriptive. The examples are synthetic, the release and session sets
were used in earlier project evaluations, and we checked an intermediate
model on all three sets before running the final fine-tuning experiment.
None of these test rows were used for fitting or calibration. Performance on
personal activity is unknown. Blind local reviews are the best check for that.

## Training and selection

- Fit on 1,182 useful or distracting examples from the seven original CSVs
  in ml.experiment.TRAINING_SETS plus selection, switches and context.
  Switches includes titles that change label when the task changes.
- Fit the confidence curve separately on windows_fit (288 rows, excluding
  unscored decisions). Choose configurations on windows_test, field_check
  and audit (508 rows). Check for overlap by normalized task and content
  title. Generic navigation can repeat. Desktop adds 120 examples with
  files, message subjects, game titles, abbreviations and repeated titles.
- Compare ridge penalties, feature scales, thresholds, weighting of repeated
  titles, paired differences and logistic regression. Scaling the title and
  task-title product by two and centering cosine similarity at 0.55 before
  multiplying it by ten gave a strong frozen model. Folding these changes
  into the coefficients keeps live features compatible with personal training.
- Freeze the first 11 BGE transformer layers. Train the final block with
  AdamW, learning rate 0.00003, batch size 32 and seed 42. The binary loss
  rewards greater task-title similarity for useful pairs. With ridge penalty
  3 the development counts for epochs 0 through 4 were 459, 462, 467, 471
  and 468. Keep epoch 3. The saved final block adds 28.4 MB to the 438 MB
  base encoder. The decision layer takes another 19 KB.

| Development run | Correct / 508 | Brier | Calibration error |
| --- | ---: | ---: | ---: |
| Original BGE v3 | 459 | 0.0826 | 3.91% |
| BGE plain ridge, penalty 3 | 453 | 0.0801 | 6.23% |
| BGE paired differences, penalty 3 | 454 | 0.0813 | 5.43% |
| BGE logistic regression, C = 1 | 457 | 0.0860 | 7.10% |
| BGE scaled ridge, penalty 10 | 466 | 0.0726 | 3.40% |
| MiniLM scaled ridge | 429 | 0.1200 | 5.69% |
| GTE-small centered ridge | 442 | 0.1061 | 3.77% |
| Fine-tuned BGE v5 | 471 | 0.0660 | 5.88% |

Two exploratory checks also fell short. Word and character TF-IDF with
logistic regression reached 363/508. Three epochs of MiniLM final-block
training (AdamW at 0.00005, mean pooling, ridge penalty 3) reached 429/508.
The frozen scaled BGE candidate reached 511/566 on the pooled comparison.
V5 had the best development accuracy and Brier score, though its development
calibration error was higher. No private database or window history was used.

## Further tuning after v5

Run `& $py -m ml.finetune --extend` after setup. This starts from the saved
v5 layer with a fresh AdamW optimizer at 0.00001 and keeps the experiment in
memory. Three additional epochs scored 470, 470 and 469 out of 508 on the
development set. Epoch two had the lowest development Brier score.

| Existing test sets | v5 | Two extra epochs |
| --- | ---: | ---: |
| Correct | 524/566 | 525/566 |
| Useful windows flagged | 31 | 29 |
| Missed distractions | 11 | 12 |
| Macro F1 | 94.13% | 94.27% |
| Brier score | 0.0744 | 0.0718 |
| Calibration error | 4.34% | 3.91% |

We kept v5. The candidate missed an extra distraction on release, and
sessions calibration error rose from 4.56% to 4.94%. These repeated checks
on synthetic data do not establish a gain on new users.

## Cost on this Windows PC

| English encoder and model card | License | Base weights | Median / p95 per string | Peak working set |
| --- | --- | ---: | ---: | ---: |
| [BGE-base](https://huggingface.co/BAAI/bge-base-en-v1.5) | MIT | 438 MB | 45.42 / 56.42 ms | 753 MiB |
| [MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) | Apache 2.0 | 90.9 MB | 7.23 / 10.62 ms | 442 MiB |
| [GTE-small](https://huggingface.co/thenlper/gte-small) | MIT | 66.7 MB | 16.33 / 21.21 ms | 566 MiB |

Each development process encoded 1,804 distinct strings with one Torch CPU
thread. BGE uses its first token. The other encoders average tokens. In the
paired test with 454 distinct strings, v3 and v5 took 37.73 and 38.13 ms
at the median. Process peak reached 752 MiB across both passes. These timings
exclude startup and SQLite writes. Other workloads can affect them. Attune
caches recent texts, so a new title usually needs just one encoder call.

## Reproduce

After [ML setup](README.md#suggest-activity-labels-locally), run from the
project root in PowerShell with the same $py variable as in the README.

```powershell
& $py -m ml.selection bge --test
& $py -m ml.finetune
& $py -m ml.calibrate
& $py -m ml.benchmark --summary
```

The first command scores both saved models using their respective encoders.
The second retrains and checks the layer, ridge weights and calibration.
Use `--output ml/data/candidate` to save a new directory instead. Training
uses more memory than inference. Small numerical differences across CPUs
and library versions can affect weight checks. The last command simulates
personal updates with different review budgets.

For the development sweep only, install scikit-learn. The alternative
encoders need one download each. Omit `--download` for offline runs.

```powershell
& $py -m pip install scikit-learn==1.9.1
& $py -m ml.selection bge
& $py -m ml.selection mini --download
& $py -m ml.selection gte --download
```

For historical v1 to v3 checks use `& $py -m ml.challenger --rebuild`.
The `--sessions` option evaluates the older v4 experiment. Those comparisons
use the unmodified BGE encoder. `ml.experiment` still fits v1-style heads.
Passing those heads to `ml.benchmark --head PATH` uses the original encoder
and v3 calibration as a reference. Only the bundled v5 head uses the tuned
encoder in that benchmark.

## Personal adjustments

On windows_test, the bundled v5 classifier got 92.58% of 256 scored
windows right. In 20 seeded simulations per budget, the average after
24, 48 and 96 fit labels was 91.66%, 91.04% and 90.72%, respectively.
The simulations sample windows_fit, which also supplied the original
confidence fit. They do not represent an independent user's history.
Keep automatic activation off unless the local checks support a switch.
Exact-match reviews work without retraining.
