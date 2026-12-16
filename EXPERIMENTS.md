# Reproduce an Attune model comparison

Run from the repository in PowerShell after [ML setup](README.md#suggest-activity-labels-locally).
The commands below use the pinned local BGE encoder and synthetic CSVs. They never
read activity logs, register a personal model or replace the shipped weights.

## Session evaluation

Run `python -m ml.challenger --sessions` to fit v4 in memory and compare
it with v3. V4 learns from 322 rated windows in release and field_check.
Those sets are now training data for v4. The tracker still uses v3.

The session test covers 30 new tasks with seven windows each in shuffled
order. It includes related diversions, windows from unrelated tasks and
navigation. No personal history is involved. Before fixing the Home rule,
v3 got 194/210 right with 5.34% calibration error. V4 got 192/210 with 8.13%.
After the fix, both gained one correct answer. The new results are regression
checks because we saw the error before changing the rule.

A separate experiment used app type, similarity to the previous rated title
and its margin within each task. On the original 179 rated windows it got
162 right versus 164 for v3. Shuffled sessions cannot establish whether
real chronological context helps. We kept the live prediction path unchanged
apart from the navigation fix.

## Release evaluation

V1 won on 168 selection windows (142 correct versus 140). V3 updates v1
with the 144 rated selection examples using ridge regression anchored to v1.
We tried penalties of 3, 10, 30 and 100 and kept 10 with the original threshold
based on development results. Confidence was refit on windows_fit.

After freezing v3 we excluded 16 of 252 test rows because two tasks and two
titles appeared in older data. The remaining 34 tasks are synthetic. Each
includes a navigation window, and some titles recur under different tasks.

| Model | Correct | Missed distractions | Calibration error | Average CPU | Peak MB |
| --- | ---: | ---: | ---: | ---: | ---: |
| V1 | 192/236 | 3 | 8.99% | 4.07% | 685 |
| V2 | 197/236 | 4 | 8.32% | 3.06% | 685 |
| V3 (branch default) | 204/236 | 8 | 5.69% | 4.55% | 684 |

CPU is process time divided by elapsed time and eight logical processors.
Each fresh process scored the first 35 selection windows at half-second intervals
after loading. Peak working set includes startup. These short runs share the
same encoder and timing differences may reflect system load.

V3 falls short of 90% accuracy and below-5% calibration error. On the older
Windows set it missed 13 distractions versus four for v1. Keep this branch
under evaluation. Run the commands below to compare all three versions.

## Compare v1 and v2

Both versions use BGE-base-en-v1.5 to turn a task and a window title into numbers.
A small classifier learns whether the window helps with that task. Rules handle neutral windows.

- **v1** is the original baseline. It learned from 510 labeled examples.
- **v2** adds 480 examples where the task changes what counts as useful.
  Repeated titles get half weight. Examples v1 got wrong get 50% more weight
  than other examples in the same group. A separate set teaches v2 how confident to be.

Run the first command to compare the saved models. The second retrains v2 and v3 and checks
that its weights and confidence curve match the saved version.

```powershell
.\.venv\Scripts\python.exe -m ml.challenger
.\.venv\Scripts\python.exe -m ml.challenger --rebuild
```

| Synthetic set | v1 correct | v2 correct | v1 calibration error | v2 calibration error |
| --- | ---: | ---: | ---: | ---: |
| Windows | 259/288 | 260/288 | 3.69% | 4.06% |
| Audit | 93/100 | 92/100 | 6.20% | 9.94% |
| Task switches | 94/120 | 101/120 | 8.38% | 6.75% |

Both missed nine distractions overall. We checked these sets during development.
Before switching defaults, test on fresh activity and check whether confidence
matches accuracy within five percentage points. This comparison does not measure
long-term personal learning.

## Quick comparison

```powershell
$python = ".\.venv\Scripts\python.exe"
$env:HF_HUB_OFFLINE = "1"
& $python -m ml.benchmark --summary
```

The first run encodes the windows and caches arrays under the ignored
`ml/data/benchmark` directory. Use `--refresh` to regenerate them. Omit `--summary` for JSON. The report
includes the encoder revision, head and input hashes, Python and NumPy versions,
seed count, budget, and per-metric mean and population standard deviation.
For a saved copy, run the following after the first run.

```powershell
& $python -m ml.benchmark --budget 24 48 96 --calibration 12 --seeds 20 > ml/data/baseline.json
```

## Try the extra training examples

```powershell
& $python -m ml.experiment --context --output ml/data/context.npy
& $python -m ml.benchmark --head ml/data/context.npy --summary
```

The first command adds 48 labeled windows from context.csv and saves a separate
candidate. The second tests it. It scored 228/256 versus 227/256 for the
bundled model, with three fewer false alarms but two more missed distractions.
The bundled model stays active.

## Train a candidate

```powershell
& $python -m ml.experiment
& $python -m ml.experiment --penalty 5 --output ml/data/ridge5.npy
& $python -m ml.benchmark --head ml/data/ridge5.npy > ml/data/ridge5.json
```

The first command verifies that the default ridge penalty of 3 reproduces the
bundled head within numerical tolerance. The second fits a new head using the
same features and training CSVs. Choose a fresh output filename on each run.
The benchmark's `--penalty` overrides the *personal adjustment* penalty only.
Use `--head` only for weights with the same encoder, feature order and threshold.
Its baseline uses the shipped confidence coefficients for reference. Refit
and validate those coefficients before deploying a different head.

For other encoder families, see [the model registry](ml/compare.py). Add a
short name and pinned model revision, then run `python -m ml.compare NAME`.
Remove the offline flag to allow a download or pass `--folder PATH`.
That comparison uses a similarity threshold on workflows and holdout.
Its numbers are separate from the trained-head benchmark. Run
`python -m ml.calibrate` to verify the bundled confidence curve.

## What the benchmark measures

- The shipped head was trained on workflows, holdout, unseen, verification,
  calibration, check and contrast. The shipped confidence curve uses windows_fit.
- Each seed samples entire calibration tasks from windows_fit. Their tasks and
  selected titles are excluded from the personal fitting pool. Both recipes
  receive the same fitting and calibration examples. Neither uses windows_test.
- The comparison evaluates 256 binary predictions from windows_test. It excludes
  neutral rules. There is no task or title overlap between the two windows CSVs.
  Each seed reuses the same test set. More seeds measure sampling sensitivity,
  not more independent users. The suite is a development benchmark.
- Legacy applies the earlier penalty of 10 and estimates confidence from scratch.
  Anchored uses stronger regularization for small updates and a penalty of 20
  toward the bundled confidence coefficients below 100 calibration rows.
  This comparison simulates small budgets even when the old scheduler would
  have refused to train. It scores every candidate before deployment checks.
- Accuracy is the fraction correct. Brier score measures squared probability
  error. ECE is the weighted absolute confidence gap across fixed ten-point bins.
  Compare accuracy, distraction recall and false alarms alongside ECE. Lower
  ECE alone can hide a classifier that makes more mistakes.

## Reference results

Twenty seeds per budget with 12 additional calibration labels, using BGE-base
and activity-v1. Each row reports the mean across seeds.

| Fit labels | Legacy accuracy | Anchored accuracy | Legacy ECE | Anchored ECE |
| ---: | ---: | ---: | ---: | ---: |
| 24 | 86.70% | 88.57% | 10.26% | 4.47% |
| 48 | 88.34% | 88.83% | 10.24% | 3.98% |
| 96 | 88.87% | 89.02% | 10.22% | 4.16% |

The bundled head got 88.67% accuracy and 3.69% ECE. At 24 fit labels the
anchored model flagged 17.85% of useful windows versus 19.53% for bundled,
and caught 95.00% of distractions versus 96.88%. An average close to baseline
cannot guarantee equivalent accuracy for one person. Deployment still requires
an independent evaluation and a silent trial.

The earlier 79-scored-window audit had 6.20% ECE for the bundled classifier.
The previous 800-row synthetic stress run reused examples with modified
titles and tasks. Its 160 evaluation rows yielded 149 correct and 6.53% ECE.
Increasing the ridge penalty to 30 and anchoring calibration reduced ECE to
4.75% but dropped accuracy to 145 correct. That tradeoff was rejected.
The large-history path keeps the earlier formulas. Neither the small audit
nor the repeated stress sample provides a personal accuracy guarantee.
