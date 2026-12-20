# Model comparison

## V13 final on model-training

### New challenge set

[Blind13b](ml/blind13b.csv) contains 30 tasks with two useful and two
distracting titles each. All titles are distinct. Many distractions
share words with the task. For example, a comparison of screen reader
market share does little to test checkout accessibility. These synthetic
examples stress a failure mode and cannot estimate typical desktop accuracy.
The candidate was frozen before scoring this set.

| Model | Correct | Macro F1 | False alarms | Missed | Brier | ECE | Errors at 90%+ |
|---|---:|---:|---:|---:|---:|---:|---:|
| v5 | 71/120 | 56.25% | 9 | 40 | .3064 | 25.71% | 23 |
| v6 | 70/120 | 55.14% | 9 | 41 | .3144 | 27.46% | 25 |
| v7 | 70/120 | 54.70% | 8 | 42 | .3254 | 29.37% | 29 |
| v8 | 73/120 | 58.74% | 10 | 37 | .2891 | 24.46% | 20 |
| v9 | 77/120 | 63.25% | 12 | 31 | .2672 | 21.42% | 14 |
| v10 | 79/120 | 65.13% | 12 | 29 | .2572 | 19.37% | 16 |
| v11 | 78/120 | 64.19% | 12 | 30 | .2567 | 20.25% | 16 |
| v12 | 80/120 | 66.33% | 14 | 26 | .2434 | 17.79% | 11 |
| v13 | 80/120 | 66.33% | 14 | 26 | .2471 | 19.00% | 16 |
| v13 final | 83/120 | 69.11% | 16 | 21 | .2236 | 14.83% | 10 |

The update fixed five labels and broke two. The task-level bootstrap
95% interval for the macro F1 change spans -1.46 to +7.19 percentage
points. A general improvement remains uncertain.

### Training

[50 pairs of goals](ml/contrasts13.txt) each supply four task phrasings
and four titles. Five formats give 4,000 combinations, evenly split by
label. Each title changes label with the task. Each generated pair gets
a quarter of the weight of an ordinary scored development example.
The former development sets now contribute to training. We excluded
neutral predictions and kept windows_fit separate for calibration.

We tried 28 combinations of regularization and sample weight for the
three signals, plus 16 refits of the full feature vector. The selected
logistic fit combines BGE features, cosine similarity and the MiniLM
score. We folded the coefficients into the existing linear layer so
runtime still needs only the two encoders. We selected the margin
offset (+0.17) on older sets, including blind13. Those sets are now
tuning data. The encoders stayed frozen.

Across 1,622 older windows, correct calls rose from 1,457 to 1,463,
misses fell from 112 to 86 and errors at 90% or higher fell from 56 to
41. False alarms rose from 53 to 73. Brier improved from .0926 to .0887
while ECE rose from 2.40% to 2.52%. On the earliest 942 windows,
accuracy fell from 874 to 867 correct. On blind13 correct calls rose
from 139 to 142 of 160 but ECE rose from 1.56% to 5.28%.

### Do both models help?

With the same fitting recipe, BGE alone scored 76/120, MiniLM alone
82/120 and both 83/120. MiniLM alone had lower Brier (.1978) and ECE
(8.92%) than the combination on this challenge. On the older 1,622
windows the respective counts were 1,424, 1,383 and 1,463 correct.
The combination missed 86 distractions versus 129 for BGE and 178
for MiniLM. This comparison disables feature groups in the scoring
layer. It retains the shared neutral rule and does not measure runtime
savings or independently optimize each single-model threshold.

After ML setup and the SciPy and v6 setup below, run the following
commands. The first verifies the saved model and compares signal groups.
The second evaluates all versions on the new set. Use `--v13` in
place of `--only-new` for the older sets too.

```powershell
& $py -m ml.final13
& $py -m ml.compare_v8 --only-new --v6 ml/data/v6
```

## Original v13

### Fresh evaluation

We fixed the model and confidence settings before scoring [blind13](ml/blind13.csv).
Its 40 tasks and 160 titles are separate from training and earlier benchmarks.
Each task has two useful windows and two distractions. There are no neutral
windows. These are authored scenarios, so comparisons with older sets that
include neutral windows can be misleading.

| Model | Correct | Macro F1 | False alarms | Missed | Brier | ECE | Errors at 90%+ |
|---|---:|---:|---:|---:|---:|---:|---:|
| v5 | 127/160 | 78.94% | 5 | 28 | 0.1530 | 5.84% | 8 |
| v6 | 127/160 | 78.94% | 5 | 28 | 0.1572 | 6.69% | 8 |
| v7 | 128/160 | 79.46% | 3 | 29 | 0.1558 | 8.19% | 10 |
| v8 | 133/160 | 82.93% | 5 | 22 | 0.1296 | 3.00% | 8 |
| v9 | 136/160 | 84.94% | 7 | 17 | 0.1190 | 1.56% | 7 |
| v10 | 139/160 | 86.79% | 4 | 17 | 0.1078 | 4.37% | 7 |
| v11 | 139/160 | 86.79% | 4 | 17 | 0.1074 | 3.59% | 7 |
| v12 | 139/160 | 86.79% | 4 | 17 | 0.1058 | 1.53% | 7 |
| v13 | 139/160 | 86.79% | 4 | 17 | 0.1045 | 1.56% | 7 |

V13 changed no v12 labels. The average squared probability error (Brier)
fell slightly while the gap between binned confidence and accuracy (ECE)
grew slightly. Lower is better for both. With only 40 tasks this gives
little evidence of a general improvement.

### Training and earlier results

Some generated pairs label plausible research as distracting, such as
reading about rate limits while improving API performance. We kept the
original data for reproducibility and tried weights of 0.1, 0.25 and 0.5
for the 5,000 generated pairs. The selected fit uses 0.1 and gives full
weight to 3,966 earlier pairs and 160 [new pairs](ml/context13.csv).
The new tasks include indirect evidence of useful work and distractions
that share vocabulary with the task.

We froze the v12 encoder and regularized the new logistic classifier
toward the v12 weights. We tried penalties of 10, 100, 500 and 2,000
and selected 500. We adjusted the decision margin by
`0.1 * (cosine - 0.55) - 0.02`, fit confidence on 288 calibration
windows and scaled the fitted logits by 1.15.

The older benchmarks informed tuning. On the 942-window set, correct
calls rose from 873 to 874 and ECE fell from 2.64% to 2.27%, but errors
at 90% confidence or higher rose from 15 to 22. On blind12, correct
calls rose from 271 to 272 and ECE rose from 4.52% to 4.90%.
Across all 1,462 older windows, correct calls rose from 1,315 to 1,318,
false alarms fell from 52 to 49 and misses stayed at 95. Brier fell
from 0.0918 to 0.0911 and ECE fell from 2.86% to 2.62%.

### Reproduce v13

After [ML setup](README.md#suggest-activity-labels-locally), run these
commands from the project root. Skip the v6 rebuild if already present.
Use `--v13` to include the original blind13 benchmark.

```powershell
& $py -m pip install scipy==1.18.1
& $py -m ml.refit_pair --v13
& $py -m ml.finetune --extend --output ml/data/v6
& $py -m ml.compare_v8 --only-new --v6 ml/data/v6
```

## V12 comparison

### Reproduce the results

After [ML setup](README.md#suggest-activity-labels-locally), use PowerShell
from the repository root. The first command trains v12 and verifies its
saved weights and confidence curve. The second rebuilds the v6 candidate.
Skip that step if the output directory already contains v6. The third
command runs all eight classifiers. Omit `--v6 ml/data/v6` to skip v6.

```powershell
& $py -m ml.train_block
& $py -m ml.finetune --extend --output ml/data/v6
& $py -m ml.compare_v8 --v12 --v6 ml/data/v6
```

All three commands use local files. No personal activity is read.

### Training data

[Diverse](ml/diverse.csv) adds 5,000 synthetic pairs to the previous
3,966. We built 50 scenario families with five subjects and five goals
per family. For example, a user might be investigating a service outage,
muting notifications or looking for a job at the same company. The 1,250
tasks each have two useful titles and two distractions. Each of the 2,500
distinct titles appears on both sides of the decision. Chrome is a
placeholder. The learned model sees the task and title only.

| Category | Pairs |
| --- | ---: |
| Programming and software development | 600 |
| School and university | 600 |
| Professional and office work | 600 |
| Entertainment and social media | 500 |
| Research and documentation | 500 |
| Everyday personal activities | 500 |
| Related distractions | 800 |
| Ambiguous titles and shorthand | 500 |
| Task switching | 400 |

The templates make it possible to test closely matched examples at scale.
They also repeat wording. The 5,000 pairs are not independent observations
of people using their computers.

### Model selection

We started from the bundled v10 MiniLM checkpoint. We kept BGE and
MiniLM's first five transformer layers frozen. We trained the last
transformer layer, pooling layer and classifier on 8,966 labeled pairs
with AdamW, learning rate 0.00001, batch size 48 and seed 42. We compared
the starting point and three more epochs, with and without a separate
logistic refit. The selected model uses epoch two without that extra fit.
The additional parameters are in `ml/block-v12.safetensors` (7.7 MB).
The [MiniLM attribution and license](ml/pair-v10/README.md) apply to this
fine-tuned block too.

We varied the weights for the pair score and cosine similarity, the
decision offset and confidence fit. The selected score starts from v9,
adds 0.07 times the raw MiniLM score, subtracts twice the cosine similarity
centered at 0.55 and adds 0.14. Confidence uses the 288 windows in
windows_fit, excluding neutral predictions, with L2 penalty 0.8.

We used development and historical regression scores to choose settings.
The original 942 examples therefore measure performance on familiar
cases. The separate [blind test](ml/blind12.csv) contains 60 hand-written
tasks with two useful windows, a related distraction, an unrelated
distraction and a neutral window each. We checked normalized tasks and
scored titles for overlap, then froze v12 before scoring this set.
All labels are synthetic. Future versions should treat these as regression
cases once results have been seen.

### Results

Lower Brier scores mean smaller squared errors in the probability of a
correct prediction. ECE compares average confidence and accuracy within
ten-point bins. Both exclude neutral predictions. Accuracy and macro F1
include neutral windows.

| Windows | Model | Correct | Macro F1 | False alarms | Misses | Brier | ECE |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Blind12 | v5 | 263/300 | 89.59% | 5 | 32 | 0.1247 | 2.29% |
| Blind12 | v6 | 261/300 | 89.01% | 5 | 34 | 0.1268 | 2.33% |
| Blind12 | v7 | 261/300 | 88.96% | 3 | 36 | 0.1278 | 4.58% |
| Blind12 | v8 | 264/300 | 89.88% | 5 | 31 | 0.1129 | 1.94% |
| Blind12 | v9 | 269/300 | 91.35% | 7 | 24 | 0.1036 | 2.52% |
| Blind12 | v10 | 269/300 | 91.33% | 6 | 25 | 0.0952 | 4.04% |
| Blind12 | v11 | 269/300 | 91.32% | 5 | 26 | 0.0946 | 4.17% |
| Blind12 | v12 | 271/300 | 91.89% | 5 | 24 | 0.0928 | 4.52% |
| Previous | v5 | 837/942 | 91.16% | 58 | 47 | 0.1035 | 1.56% |
| Previous | v6 | 838/942 | 91.24% | 57 | 47 | 0.1019 | 2.21% |
| Previous | v7 | 845/942 | 91.83% | 53 | 44 | 0.0958 | 3.48% |
| Previous | v8 | 858/942 | 92.93% | 47 | 37 | 0.0835 | 1.70% |
| Previous | v9 | 856/942 | 92.75% | 61 | 25 | 0.0825 | 3.16% |
| Previous | v10 | 871/942 | 94.02% | 46 | 25 | 0.0725 | 1.66% |
| Previous | v11 | 872/942 | 94.10% | 45 | 25 | 0.0708 | 1.62% |
| Previous | v12 | 873/942 | 94.19% | 45 | 24 | 0.0704 | 2.64% |
| All | v5 | 1250/1462 | 88.67% | 66 | 146 | 0.1292 | 3.10% |
| All | v6 | 1251/1462 | 88.72% | 65 | 146 | 0.1288 | 3.79% |
| All | v7 | 1256/1462 | 88.98% | 59 | 147 | 0.1281 | 5.44% |
| All | v8 | 1273/1462 | 89.89% | 53 | 136 | 0.1152 | 2.56% |
| All | v9 | 1291/1462 | 90.89% | 70 | 101 | 0.1052 | 2.84% |
| All | v10 | 1311/1462 | 91.95% | 53 | 98 | 0.0945 | 1.67% |
| All | v11 | 1313/1462 | 92.05% | 51 | 98 | 0.0929 | 1.73% |
| All | v12 | 1315/1462 | 92.16% | 52 | 95 | 0.0918 | 2.86% |

The independent set contains 120 useful windows, 120 distractions and
60 neutral screens. V12 got 271/300 (90.33%), short of the 294 correct
needed for 98%. Excluding neutral screens it got 211/240 (87.92%).
V11 got 269/300. Four labels changed. V12 corrected three mistakes and
introduced one. It recognized that a boxing glove review did not help
adjust button padding but missed that a cash split spreadsheet was useful
for reconciling tips.

The 95% bootstrap interval for the change in macro F1 was approximately
-0.53 to +1.70 percentage points, resampling 60 whole tasks 2,000 times.
The interval includes zero. A larger independent sample would help
distinguish a consistent gain from a few changed cases.

Calibration was mixed. On the independent set Brier error fell from
0.0946 to 0.0928 but ECE rose from 4.17% to 4.52%. Of the 159 scored
windows rated at least 90% confident, five were wrong, down from seven
of 171 for v11. On the familiar 942 windows the count of errors at
90% confidence or higher fell from 23 to 15. Those windows helped
select the model, so treat that drop as a regression check only.

Across all 1,462 windows v12 made 39 errors at 90% confidence or higher,
compared with 51 for v11. It caught three additional distractions and
raised one additional false alarm. Pooled ECE rose from 1.73% to 2.86%.
The benchmark process used 873 MiB of resident memory after encoding.
Median CPU time including cache hits was 41.40 ms per window and the
95th percentile was 85.18 ms.

## V11 comparison

V11 keeps both v10 encoders. It refits the final MiniLM scoring layer,
nudges the combined decision toward useful by 0.015 and recalibrates
confidence. The two new weight files total about 22 KB. Normal use
requires no new packages or downloads after v10.

### Reproduce the results

After [ML setup](README.md#suggest-activity-labels-locally), run the
following in PowerShell. Skip the v6 command if its output directory
already contains the rebuilt candidate. SciPy is only needed for the
v11 training step. The comparison reads bundled examples and local
model files. It never opens the activity database.

```powershell
& $py -m pip install scipy==1.18.1
& $py -m ml.refit_pair
& $py -m ml.finetune --extend --output ml/data/v6
& $py -m ml.compare_v8 --v11 --v6 ml/data/v6
```

### What changed

[Practical](ml/practical.csv) adds 236 pairs based on 54 GOV.UK titles,
36 Git commands and 28 Python library entries. We paired each title
with a useful task and a different task for which it would be distracting.
For example, a guide to contesting a parking fine is a poor match for
someone who wants a resident permit. We constructed browser titles from
public listings and wrote the tasks and labels by hand. Each row links
to its source. None came from personal history.

Sources include the [Git reference](https://git-scm.com/docs) and the
[Python library index](https://docs.python.org/3/library/index.html)
under the [Python documentation license](https://docs.python.org/3/license.html).
Contains public sector information licensed under the
[Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/).

We used 3,966 labeled training pairs. Each pair produces 384 features
from the frozen MiniLM encoder. We fitted logistic regression with
L-BFGS, testing penalties of 1, 10, 100, 500 and 2,000 on changes to
the previous weights and bias. We selected 500. We also tried different
weights for similarity and the pair score, decision offsets and
calibration settings. The final model keeps v10's score weights.
On windows_fit we used penalty 0.5 and multiplied the fitted margin
coefficient by 1.1. The personal training stability checks still apply.

### Results

The previous 942 windows were used to choose settings. Small changes on
this set can reflect tuning. The 60 [new checks](ml/check11.csv) were
written after the model was frozen. They pair 30 tasks with both useful
and distracting windows. They are synthetic and have no navigation cases.
The full comparison adds these to all 1,102 earlier windows. Lower Brier
and ECE values indicate smaller confidence errors.

| Windows | Model | Correct | Macro F1 | False alarms | Misses | Brier | ECE |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Previous | v5 | 837/942 | 91.16% | 58 | 47 | 0.1035 | 1.56% |
| Previous | v6 | 838/942 | 91.24% | 57 | 47 | 0.1019 | 2.21% |
| Previous | v7 | 845/942 | 91.83% | 53 | 44 | 0.0958 | 3.48% |
| Previous | v8 | 858/942 | 92.93% | 47 | 37 | 0.0835 | 1.70% |
| Previous | v9 | 856/942 | 92.75% | 61 | 25 | 0.0825 | 3.16% |
| Previous | v10 | 871/942 | 94.02% | 46 | 25 | 0.0725 | 1.66% |
| Previous | v11 | 872/942 | 94.10% | 45 | 25 | 0.0708 | 1.62% |
| Check11 | v5 | 45/60 | 73.33% | 0 | 15 | 0.1735 | 10.08% |
| Check11 | v6 | 46/60 | 75.32% | 0 | 14 | 0.1730 | 12.75% |
| Check11 | v7 | 45/60 | 73.33% | 0 | 15 | 0.1898 | 14.75% |
| Check11 | v8 | 48/60 | 79.17% | 0 | 12 | 0.1523 | 13.17% |
| Check11 | v9 | 51/60 | 84.65% | 0 | 9 | 0.1286 | 7.75% |
| Check11 | v10 | 51/60 | 84.65% | 0 | 9 | 0.1104 | 5.92% |
| Check11 | v11 | 51/60 | 84.65% | 0 | 9 | 0.1108 | 8.25% |
| All | v5 | 987/1162 | 88.44% | 61 | 114 | 0.1303 | 3.77% |
| All | v6 | 990/1162 | 88.64% | 60 | 112 | 0.1293 | 4.17% |
| All | v7 | 995/1162 | 88.97% | 56 | 111 | 0.1282 | 5.64% |
| All | v8 | 1009/1162 | 89.89% | 48 | 105 | 0.1157 | 2.72% |
| All | v9 | 1022/1162 | 90.78% | 63 | 77 | 0.1055 | 3.04% |
| All | v10 | 1042/1162 | 92.09% | 47 | 73 | 0.0943 | 1.15% |
| All | v11 | 1044/1162 | 92.22% | 46 | 72 | 0.0925 | 1.40% |

On the previous 942 windows, v11 corrected one false alarm and kept
the same 25 misses as v10. Its ECE fell from 1.66% to 1.62%. At 90%
confidence or higher it made 23 errors among 602 predictions, compared
with 22 among 587 for v10.

On the new 60 windows, v9, v10 and v11 each got 51 right. V10 had
lower ECE than v11 here and on the combined set. Across all 1,162
windows, v11 got two more labels right than v10 and made 44 errors
at 90% confidence or higher, up from 43. The results show a small
gain on familiar cases and no accuracy gain on the new tasks.
They do not establish how well either version works on your desktop.

## V10 comparison

V10 keeps the v9 BGE encoder and adds a small model that reads the task
and title together. This gives the classifier a second way to judge
whether the window helps with the current goal.

### Reproduce the comparison

Run the [ML setup](README.md#suggest-activity-labels-locally) first.
The comparison runs offline. The first command rebuilds the unreleased
v6 candidate. Skip it if that directory already contains the v6 files.

```powershell
& $py -m ml.finetune --extend --output ml/data/v6
& $py -m ml.compare_v8 --v10 --v6 ml/data/v6
```

To verify the new weights, run `& $py -m ml.train_pair --download`.
This downloads the pinned MiniLM starting weights for training only.
Once cached, omit `--download`. The training command also checks
v10 confidence. The standalone `ml.calibrate` command now checks v12. The earlier `ml.finetune` command still
defaults to v9.

### Data and training

[Public](ml/public.csv) adds 304 examples built from 90 Python library
titles and 62 GOV.UK titles. Each appears with a relevant task and an
unrelated or easily confused one. We appended a site suffix and kept
the original URL in each row. Tasks and labels are hand-written. No
personal activity was used.

Python titles come from the [standard library index](https://docs.python.org/3/library/index.html)
under the [Python documentation license](https://docs.python.org/3/license.html).
Contains public sector information licensed under the
[Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/).

We trained [MiniLM](ml/pair-v10/README.md) on 3,730 pairs. We used
binary cross entropy, AdamW at 0.00002, batches of 32, gradient norm
clipping at 1 and seed 42. We compared four epochs, both v8 and v9
as starting classifiers, different score weights, offsets and confidence
settings. Epoch three with v9 gave the selected combination.

The new margin adds 0.06 times the pair model logit to the v9 margin,
subtracts cosine similarity centered at 0.55 and adds 0.08. We folded
these changes into one decision vector. The confidence fit uses
windows_fit with penalty 0.5 and multiplies the fitted logits by 1.05.
A weaker penalty produced a negative intercept that failed Attune's
personal training checks. Those checks remain in place.

### How to read the results

We used the 942-window regression set to select the final scoring and
calibration settings after an initial candidate made 53 false alarms.
The 100 [field examples](ml/field10.csv) include 26 new GOV.UK titles
and 24 synthetic titles, each paired with two tasks. We saw results on
these cases during development. Only the 60 [final checks](ml/recheck.csv)
were written after freezing the model. They are synthetic, with 30
tasks and no neutral windows. We checked for repeated task names and
scored titles across splits. Related topics can still recur.

Lower Brier and ECE mean smaller probability errors and closer agreement
between confidence bins and observed accuracy, respectively. Pooled ECE
can hide large errors within a particular group.

| Windows | Model | Correct | Macro F1 | False alarms | Misses | Brier | ECE |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Previous | v5 | 837/942 | 91.16% | 58 | 47 | 0.1035 | 1.56% |
| Previous | v6 | 838/942 | 91.24% | 57 | 47 | 0.1019 | 2.21% |
| Previous | v7 | 845/942 | 91.83% | 53 | 44 | 0.0958 | 3.48% |
| Previous | v8 | 858/942 | 92.93% | 47 | 37 | 0.0835 | 1.70% |
| Previous | v9 | 856/942 | 92.75% | 61 | 25 | 0.0825 | 3.16% |
| Previous | v10 | 871/942 | 94.02% | 46 | 25 | 0.0725 | 1.66% |
| Field10 | v5 | 64/100 | 59.29% | 1 | 35 | 0.2679 | 22.35% |
| Field10 | v6 | 65/100 | 60.72% | 1 | 34 | 0.2693 | 22.35% |
| Field10 | v7 | 63/100 | 59.07% | 3 | 34 | 0.2921 | 25.90% |
| Field10 | v8 | 59/100 | 51.65% | 1 | 40 | 0.3044 | 28.70% |
| Field10 | v9 | 69/100 | 66.56% | 2 | 29 | 0.2366 | 19.15% |
| Field10 | v10 | 73/100 | 71.20% | 1 | 26 | 0.2223 | 16.70% |
| Recheck | v5 | 41/60 | 66.22% | 2 | 17 | 0.2113 | 18.50% |
| Recheck | v6 | 41/60 | 66.22% | 2 | 17 | 0.2141 | 18.83% |
| Recheck | v7 | 42/60 | 67.03% | 0 | 18 | 0.2211 | 19.17% |
| Recheck | v8 | 44/60 | 71.29% | 0 | 16 | 0.1896 | 13.50% |
| Recheck | v9 | 46/60 | 75.32% | 0 | 14 | 0.1680 | 14.58% |
| Recheck | v10 | 47/60 | 77.27% | 0 | 13 | 0.1530 | 9.92% |
| All | v5 | 942/1102 | 88.78% | 61 | 99 | 0.1275 | 3.37% |
| All | v6 | 944/1102 | 88.92% | 60 | 98 | 0.1265 | 3.85% |
| All | v7 | 950/1102 | 89.34% | 56 | 96 | 0.1243 | 5.19% |
| All | v8 | 961/1102 | 90.10% | 48 | 93 | 0.1134 | 2.58% |
| All | v9 | 971/1102 | 90.83% | 63 | 68 | 0.1041 | 3.21% |
| All | v10 | 991/1102 | 92.22% | 47 | 64 | 0.0933 | 0.96% |

On the 942 previous windows v10 missed 25 distractions, matching v9.
It recovered four misses and introduced four others. It beat v8 by
13 correct labels, one false alarm and 0.04 percentage points of ECE.
The latter two margins are too small to establish a reliable advantage.
V10 made 22 errors among 587 predictions at 90% confidence or higher.
V9 made 11 among 482. Across all 1,102 windows the corresponding error
counts were 41 and 25. V10's lower overall Brier score does not make
every high score more trustworthy.

The final check improved by one label over v9. All 13 remaining mistakes
were missed distractions. These figures describe a small constructed
test, not the expected accuracy on a user's PC.

The additional model uses 45.4 MB on disk. In a CPU run with training
in progress, median v10 time was 53.24 ms per window including cache hits.
The 95th percentile was 113.03 ms. The benchmark process used 862 MiB
of resident memory at the end of encoding. Earlier timings per unique
string are not directly comparable.

## V9 comparison

After [ML setup](README.md#suggest-activity-labels-locally), run these
commands from the project directory. Skip the second command if you
already rebuilt v6 there. The rebuild accepts any unused output path
for v6 as long as both commands use the same directory.

```powershell
& $py -m ml.finetune
& $py -m ml.finetune --extend --output ml/data/v6
& $py -m ml.compare_v8 --v9 --v6 ml/data/v6
```

### Data and training

We inspected the 23 distractions that v8 missed on the original 876
windows. Some shared a word with the task, like salsa music and mango
salsa. Others involved the right topic but the wrong goal. These are now
regression tests. We kept their titles and tasks out of training.

[Intent](ml/intent.csv) adds 900 pairs to the previous 2,526. There are
800 hand-written examples covering 100 goals with two phrasings each.
The other 100 pair 50 public GOV.UK search titles with hand-written tasks.
The source column links to each page. We added the site suffix to emulate
a browser title. Contains public sector information licensed under the
[Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/).
All labels are manual. No personal activity was used.

We compared the frozen v8 encoder with one and two more epochs of training
on the last BGE layer. We tried different ridge penalties, feature scales,
offsets and regularization for confidence. Giving the new pairs equal
weight in the decision layer produced too many errors on development.
All pairs count equally during encoder training. During ridge fitting each
new pair counts one fifth as much as an older one. We used the v8 ridge
settings, then combined 75% of the old head with 25% of the refit and
subtracted 0.02 from the intercept. This produces one set of weights
for inference. We refit confidence on windows_fit with L2 penalty 2.

We preferred fewer misses and checked false alarms, Brier and ECE on
508 development windows. Epoch two had 13 misses and 19 false alarms,
versus 16 and 15 for v8. Brier rose from 0.0547 to 0.0566 and ECE rose
from 5.25% to 5.44%. We froze the candidate before running the comparison.

### Results

[Nearby](ml/nearby.csv) adds 33 unseen tasks with one useful window and
one related diversion each. It deliberately excludes easy navigation cases.
The combined results weight each window equally. Brier and ECE measure
confidence error, so lower is better.

| Windows | Model | Correct | Macro F1 | False alarms | Misses | Brier | ECE |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original 876 | v5 | 790/876 | 92.09% | 56 | 30 | 0.0937 | 1.88% |
| Original 876 | v6 | 791/876 | 92.19% | 55 | 30 | 0.0918 | 2.52% |
| Original 876 | v7 | 796/876 | 92.65% | 51 | 29 | 0.0861 | 3.88% |
| Original 876 | v8 | 808/876 | 93.75% | 45 | 23 | 0.0749 | 2.73% |
| Original 876 | v9 | 803/876 | 93.28% | 57 | 16 | 0.0761 | 3.86% |
| Nearby | v5 | 47/66 | 69.64% | 2 | 17 | 0.2105 | 16.06% |
| Nearby | v6 | 47/66 | 69.64% | 2 | 17 | 0.2125 | 16.67% |
| Nearby | v7 | 49/66 | 73.20% | 2 | 15 | 0.2029 | 15.15% |
| Nearby | v8 | 50/66 | 74.93% | 2 | 14 | 0.1782 | 12.80% |
| Nearby | v9 | 53/66 | 80.19% | 4 | 9 | 0.1533 | 6.36% |
| All | v5 | 837/942 | 91.16% | 58 | 47 | 0.1035 | 1.56% |
| All | v6 | 838/942 | 91.24% | 57 | 47 | 0.1019 | 2.21% |
| All | v7 | 845/942 | 91.83% | 53 | 44 | 0.0958 | 3.48% |
| All | v8 | 858/942 | 92.93% | 47 | 37 | 0.0835 | 1.70% |
| All | v9 | 856/942 | 92.75% | 61 | 25 | 0.0825 | 3.16% |

V9 recovered seven of the 23 v8 misses without introducing a new miss
on the original 876 windows. It falsely flagged 12 more useful windows.
On Nearby it caught five more distractions for two extra false alarms.
Across all 942 windows the number of errors at 90% confidence or above
was 23, 22, 26, 19 and 11 for v5 through v9 respectively. V9 had the
lowest pooled Brier score, but its pooled ECE was worse than v8 and both
confidence metrics worsened on the original 876. V8 remains the better
choice for overall accuracy. V9 favors distraction recall.

Median CPU encoding time was 38.43 ms for v9 and 39.27 ms for v8 over
745 distinct strings. The comparison process peaked at 774 MiB. Concurrent
training makes small timing differences hard to interpret.

## V8 comparison

Run the [ML setup](README.md#suggest-activity-labels-locally) first. The
first command rebuilds v8 from v7 and checks all saved parameters.
The second recreates the unreleased v6 candidate in a new directory.
Choose an unused output path. The last command compares all four models.
Omit `--v6 ml/data/v6` to compare just the three bundled versions.

```powershell
& $py -m ml.finetune --v8
& $py -m ml.finetune --extend --output ml/data/v6
& $py -m ml.compare_v8 --v6 ml/data/v6
```

### Training

[Variety](ml/variety.csv) adds 132 synthetic scenarios, each with two ways
of phrasing the task. For each phrasing we paired two useful titles with
a related diversion and a title from another task. The result is 1,056
new pairs and 2,526 training pairs in total. Chrome stands in for an app.
The encoder sees only the task and title.

We started from v7 and trained the last BGE layer for five more epochs
with AdamW, learning rate 0.00001, batches of 32 and seed 42. We compared
checkpoints on 508 development windows, varying the ridge penalty, feature
scales, decision offset and confidence regularization. We gave more weight
to missed distractions than false alarms and checked both confidence
metrics. All candidates used windows_fit to fit their confidence curves.

Epoch four scored 477/508 with 15 false alarms and 16 missed distractions,
including one distraction classified as neutral. V7 scored 475/508 with
16 false alarms and 17 misses. Development Brier error fell from 0.0590
to 0.0547. The selected head halves the absolute difference features
before fitting, uses ridge penalty 9 and subtracts 0.04 from the intercept.
Confidence was refitted after that adjustment. Scores still round to the
nearest five points and stop at 95%.

### Evaluation

The original and fresh sets are regression checks. We held back
[switchback](ml/switchback.csv) until the choice was final. It adds 32
tasks and 160 windows. A hockey tutorial, for example, helps with skating
practice but distracts from checking rink hours. We checked for repeated
tasks and scored titles across splits after normalizing case and whitespace.
Similar topics can still recur. All sets are synthetic.

A false alarm is useful work labeled distracting. A miss is any distraction
the model failed to flag. Brier measures squared error in the probability
that a prediction is right. ECE measures how closely confidence matches
accuracy in ten-point bins. Lower is better for both. Neutral predictions
have no confidence score. Pooled ECE can hide differences between sets.

| Set | Model | Correct | Macro F1 | False alarms | Misses | Brier | ECE |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All | v5 | 790/876 | 92.09% | 56 | 30 | 0.0937 | 1.88% |
| All | v6 | 791/876 | 92.19% | 55 | 30 | 0.0918 | 2.52% |
| All | v7 | 796/876 | 92.65% | 51 | 29 | 0.0861 | 3.88% |
| All | v8 | 808/876 | 93.75% | 45 | 23 | 0.0749 | 2.73% |
| Original | v5 | 524/566 | 94.13% | 31 | 11 | 0.0744 | 4.34% |
| Original | v6 | 525/566 | 94.27% | 29 | 12 | 0.0718 | 3.91% |
| Original | v7 | 525/566 | 94.28% | 28 | 13 | 0.0677 | 4.19% |
| Original | v8 | 536/566 | 95.81% | 22 | 8 | 0.0562 | 5.50% |
| Fresh | v5 | 124/150 | 85.41% | 19 | 7 | 0.1531 | 8.25% |
| Fresh | v6 | 125/150 | 85.95% | 19 | 6 | 0.1496 | 9.87% |
| Fresh | v7 | 127/150 | 87.07% | 18 | 5 | 0.1466 | 7.54% |
| Fresh | v8 | 127/150 | 87.07% | 18 | 5 | 0.1334 | 7.04% |
| Switchback | v5 | 142/160 | 90.60% | 6 | 12 | 0.1105 | 2.58% |
| Switchback | v6 | 141/160 | 90.09% | 7 | 12 | 0.1124 | 2.93% |
| Switchback | v7 | 144/160 | 91.65% | 5 | 11 | 0.0980 | 5.59% |
| Switchback | v8 | 145/160 | 92.18% | 5 | 10 | 0.0899 | 4.10% |

V8 caught 340 of 363 distractions. It made 14 errors at 90% confidence
or higher, compared with 16 for v5, 15 for v6 and 18 for v7. Its pooled
Brier score was the lowest. Pooled ECE was higher than v5 and v6, and
original-set ECE rose from 4.19% on v7 to 5.50% on v8. Eleven of the
twelve extra correct labels over v7 came from the original set. The
single extra correct label on switchback gives little evidence about
how much this will help a particular user.

In this CPU run the median time to encode one of 679 distinct strings
was 47.65 ms for v8 and 47.93 ms for v7. V8's 95th percentile was
59.30 ms. The comparison process peaked at 771 MiB across all versions.
Training ran concurrently, so small timing differences carry little
weight. The base download is unchanged at 438 MB and the v8 layer
adds 28.4 MB on disk.

## V7 comparison

Run these commands after the [ML setup](README.md#suggest-activity-labels-locally).
The first compares the saved v5 and v7 models. The second rebuilds v7
from the bundled v5 layer and checks the saved parameters. Training uses
the CPU and does not read personal history.

```powershell
& $py -m ml.selection bge --v7
& $py -m ml.finetune --v7
```

We added 288 synthetic examples for 72 tasks in contrasts_v7.csv. Each
task has two useful titles, a related diversion and a title from another
task. A title can change labels, for example when switching from tuning
a drone to preparing a safety presentation. Chrome is a placeholder for
these titles. Only task and title enter the learned model.

We continued from v5 with 1,470 labeled pairs, seven further epochs,
AdamW at 0.00001, batches of 32 and seed 42. We compared ridge penalties
1, 3, 6 and 10, feature group scales and decision offsets. On the 508
development examples, we weighted a missed distraction 1.25 times as
heavily as a false alarm and broke ties by Brier score. Epoch six and
seven both scored 475/508, with 16 false alarms and 17 misses. Epoch
six had lower Brier error (0.0590 versus 0.0593). V7 uses epoch six,
ridge penalty 6, half weight on absolute differences before fitting
and no additional decision offset. The confidence curve uses windows_fit.

The 150 examples in fresh.csv cover 30 tasks outside the earlier splits.
We froze the candidate before evaluating them. They are synthetic and
share the author's labeling conventions. Treat them as regression tests
for future versions. V6 refers to the two-epoch candidate reproduced by
`& $py -m ml.finetune --extend`. It was never released.

| Set and model | Correct | Macro F1 | False alarms | Misses | Brier | Calibration error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original v5 | 524/566 | 94.13% | 31 | 11 | 0.0744 | 4.34% |
| Original v6 | 525/566 | 94.27% | 29 | 12 | 0.0718 | 3.91% |
| Original v7 | 525/566 | 94.28% | 28 | 13 | 0.0677 | 4.19% |
| Fresh v5 | 124/150 | 85.41% | 19 | 7 | 0.1531 | 8.25% |
| Fresh v6 | 125/150 | 85.95% | 19 | 6 | 0.1496 | 9.87% |
| Fresh v7 | 127/150 | 87.07% | 18 | 5 | 0.1466 | 7.54% |

V7 gained five correct labels on sessions but lost three on release and
one on desktop relative to v5. Desktop calibration error rose from 6.41%
to 11.77%. The lower endpoint of the paired task bootstrap interval for
the original macro F1 gain was negative (−0.72 points). The results do
not establish a consistent improvement. On the same 567 distinct strings,
median CPU encoding time was 37.59 ms for v5 and 41.44 ms for v7 in one
Windows run. Process peak reached 756 MiB. Each model uses the same
438 MB base and a single 28.4 MB replacement layer at runtime.

## Release evaluation

The main branch shipped v5. The starting point was v3 on GitHub's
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
& $py -m ml.finetune --v5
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
and v3 calibration as a reference. The bundled v5, v7, v8 and v9 heads each use their
corresponding tuned encoder. Calibration and personal benchmarks default to v12.

## Historical personal adjustments on v5

On windows_test, the bundled v5 classifier got 92.58% of 256 scored
windows right. In 20 seeded simulations per budget, the average after
24, 48 and 96 fit labels was 91.66%, 91.04% and 90.72%, respectively.
The simulations sample windows_fit, which also supplied the original
confidence fit. They do not represent an independent user's history.
Keep automatic activation off unless the local checks support a switch.
Exact-match reviews work without retraining.
