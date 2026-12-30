# Attune

Attune is a Windows app that helps you compare what you planned to do with how you spent your computer time. Choose a goal, start tracking and review which activities supported it.

Imagine watching **A weekend in Rome** on YouTube. While planning a trip, that video could be research. While paying bills, it could be a distraction. A screen-time report would count both as YouTube. Attune uses the goal you had at the time to tell them apart.

## What you can do

- **Overview** lets you change goals and compare the last seven days with the previous seven. Today is included so far.
- **Insights** breaks down time by app, goal and label for a day or week.
- **Activity** lets you search recent windows and correct suggestions. Attune remembers the same app, title and goal together.
- **Example** lets you try different goals and explore an illustrative week without recording anything. **Models** compares saved benchmark results.

## How it works

1. **Observe.** A separate tracker checks the foreground app and window title twice a second. Changes lasting three seconds are recorded from the first observation with the goal at that time.
2. **Classify.** An optional local worker compares the saved goal and title. It suggests useful or distracting and treats navigation as neutral. Missing goals or titles can leave time unlabeled.
3. **Review.** SQLite stores activity and corrections on your PC. Focused time means active time labeled useful. Two minutes without input counts as idle unless a supported foreground app reports playback.

Labels estimate relevance. A title alone cannot tell whether you were paying attention. Tracking still works if the classifier is unavailable.

**Privacy** — Tracking continues after you close the window. Choose **Stop tracking** on Overview to end it. Keep databases, logs, backups and exports private because they can contain titles and goals.

## Get started

### Windows app

Extract the full Windows ZIP to a writable folder. Keep `Attune.exe`, `_internal` and `engine` together. Open `Attune.exe` with WebView2 installed. Try **Example** first, then enter a goal on **Overview** and confirm **Start tracking**.

### Run from source

Use Windows 10 version 1809 or later, 64-bit Python 3.12, WebView2 and Node.js with npm.
Open PowerShell in the project folder. Use a fresh virtual environment for the first setup.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
npm.cmd --prefix app/ui ci --ignore-scripts
npm.cmd --prefix app/ui run build
python -m ml.setup_model
python dashboard.py
```

Model setup downloads the English encoder once for offline CPU predictions. Skip it for tracking alone. After UI edits, run `npm.cmd --prefix app/ui run build` from the repository root and restart. After model setup, `.\build-desktop.ps1` creates `dist/Attune-Windows.zip`.

## How well does it work?

The [historical challenge](ml/datasets/blind13b.csv) covers 30 tasks and 120
handwritten windows. It deliberately tests closely related distractions
and excludes neutral windows. These scores cannot estimate everyday accuracy.

| Model | Correct | Distractions caught | Useful windows flagged |
| --- | --- | --- | --- |
| V5 | 71/120 | 20/60 | 9/60 |
| V13 | 80/120 | 34/60 | 14/60 |
| v13 Tuned | 83/120 | 39/60 | 16/60 |

v13 Tuned fixed five predictions and broke two. Ten mistakes still showed
at least 90% confidence. BGE alone scored 76/120 and MiniLM alone 82/120
in the same scoring comparison. A broader improvement remains uncertain.

## If time appears as unlabeled

Auto-labeling needs a saved goal, a window title and a working local model.
Wait for **Auto-labeling on**. If loading fails, stop tracking and run the
requirements and model setup steps above in the same environment as the app.
Use the **Open Attune** task in VS Code and restart tracking with a goal.
Only new activity gets predictions after a failed run.

## Developer guide

| Area | Start here |
| --- | --- |
| Tracking | [Window detection](tracking/tracker.py), [activity log](tracking/activity_log.py), [database](tracking/database.py), [daily totals](tracking/insights.py) |
| Machine learning | [Predictions](ml/predictions.py), [classifier](ml/classifier.py), [reviews](ml/reviews.py), [training pipeline](ml/pipeline), [earlier experiments](ml/research) |
| Desktop | [React screens](app/ui), [WebView2 bridge](app/desktop.py), [launcher](run_attune.py), [timer](app/focus.py) |

<details>
<summary>Terminal tracking and personal training</summary>

Stop any existing tracker. Set a goal with `python set_task.py "Plan a trip"` and run `python attune.py --ml`. Omit `--ml` for tracking alone. Change goals from a second terminal or use `--show` and `--clear`. Press Ctrl+C to stop. For background use, `python run_attune.py` toggles tracking.

Use `python review.py list` and `python review.py 42 d` to review activity 42. Labels are `u`, `n` and `d`. In the tracker, use `help` for commands, `train on` for blind reviews, `status` for eligibility and `rollback` to restore the prior model.

Training and automatic activation both start off. Blind reviews ask for your
answer before revealing the prediction. The minimum is 60 eligible reviews
over five days, split into 24 for fitting, 12 for confidence calibration and
24 for evaluation. Task and label coverage also matter. A passing model runs
silently for at least seven days and 24 more fresh blind answers before it
can replace the active model. See [training controls](ml/training.py) and
[validation](ml/retraining.py) for the exact rules.

</details>

<details>
<summary>Train and evaluate candidates offline</summary>

Run these commands from the repository root after model setup. The default experiment uses the bundled encoders.
Only the explicit download command below fetches additional checkpoints.

```powershell
python -m ml.pipeline validate
python -m ml.pipeline benchmark --models raw clean tfidf pair context fusion
python -m ml.pipeline compare
```

[Dataset roles](ml/pipeline/data.py) preserve earlier CSV paths. The 576 [new synthetic examples](ml/datasets/contextual)
pair 48 everyday scenarios with opposing goals across 50 app names. Keep each scenario together.
Useful and distracting depend on the goal. A file picker can be neutral. An ambiguous chat can require review.

| Role | Rows | Purpose |
| --- | ---: | --- |
| Train | 14,013 | Fit scoring layers and the separate neutral and review experiment |
| Development | 96 | Compare design choices |
| Calibration | 384 | Estimate confidence from reserved tasks |
| Test | 144 | Check frozen decisions on 12 separate scenarios |
| Regression | 1,742 | Reproduce previously examined results |

The app and title stay fixed when a goal changes. A switch passes only if all decisions for that app and title are right.
Report binary scores separately from neutral and review detection. The synthetic cases repeat patterns and cannot estimate daily accuracy.
Earlier holdouts used in fitting count as training data. Do not select new models on the published test results.

```powershell
python -m ml.pipeline.models small l12
python -m ml.pipeline train --models small l12 l12-head
python -m ml.pipeline.onnx_model
python -m ml.pipeline benchmark --models float int8 int8-bge int8-pair
```

Use `--limit 640` for a quick comparison with whole legacy groups and all new training groups. The default uses the full split.
`train` and `benchmark` both fit applicable heads and evaluate them. These experiments keep encoder weights frozen.
Optional `modern`, `deberta`, `reranker` and `teacher` use separately downloaded checkpoints. The teacher is a Qwen feature probe.
The published test can be replayed with `--final`. Use the same flags for comparison.

Runs under `ml/data/pipeline/runs` store manifests, fitted heads, predictions, routing counts and comparison tables.
Re-run the same command to resume or use `--force` to refresh scores. Feature chunks are cached separately.
Load only trusted joblib files. Experiments never open activity history or promote a model automatically.

</details>

<details>
<summary>Model design, reproduction and tests</summary>

BGE encodes the goal and title separately. MiniLM reads the pair together. The scoring layer used development windows and 4,000 downweighted contrasts from 50 scenarios. Keep the shared [weights](ml/weights) together. v13 Tuned depends on earlier components.

After model setup, compare bundled versions or reproduce the final fit.

```powershell
python -m ml.research.compare_v8 --only-new
python -m ml.research.final13
```

For V6 run `python -m ml.research.finetune --extend --output ml/data/v6`
once and add `--v6 ml/data/v6` to the comparison. Run `python -m ml.demo`
to refresh research predictions. The everyday examples use illustrative labels. Rebuild the UI and run
`node app/ui/export-example.cjs` to export the standalone example.

Past scores and explicit reviews are preserved. Personal models trained
on earlier versions are incompatible with v13 Tuned. To try this version without
affecting a personal model, use a separate checkout with its own database.

**Tests**

```powershell
python -m unittest discover -s tests -v
```

After ML setup, set `$env:ATTUNE_TEST_MODEL = "1"` and rerun the same command
to include the offline prediction worker. The tests use temporary databases.
For a manual media check, play a video in a supported foreground browser,
leave the keyboard and mouse alone for two minutes, then pause playback
and wait for the idle threshold again.

</details>

<details>
<summary>Data export, upgrades and troubleshooting</summary>

Keep `attune.db`, `attune.log`, `attune.startup.log`, their backups and exported
CSVs private. They can contain window titles, task text or reviews. Check
`attune.startup.log` first if the background launcher fails.

```powershell
python ml\export_data.py
python ml\prepare_data.py inspect
```

The exporter reads completed rows into `ml/data/activities.csv`. Inspection
reports durations, idle time, app counts and data quality without printing
titles or tasks. Use `--db PATH` and `--output PATH` with the exporter or
`--input PATH` with the inspector.

**Upgrading from FocusCoach**
Stop the old tracker first. If only `focuscoach.db` exists, Attune copies it
to `attune.db` using SQLite backup. It keeps the original. If both exist,
Attune uses `attune.db` without merging them. The exporter can read the old
file before migration. If the first backup takes longer than the launcher
allows, run `python attune.py` once in the foreground.

</details>

## Credits

Attune’s pair scorer derives from [cross-encoder/ms-marco-MiniLM-L-6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2/tree/233902d25c440f23af6f7d6e94d2946bac0bee0a)
under the [Apache License 2.0](ml/weights/pair-v10/LICENSE). Attune fine-tuned all six layers
on task and title pairs and saved the parameters in half precision.
The local configuration omits the upstream training path. Inference
uses float32 on CPU and the tokenizer already installed with BGE.

V12 further fine-tunes the final transformer layer, pooler and classifier.
These updated parameters are stored separately in `ml/weights/block-v12.safetensors`.

The encoder is [BGE-base English v1.5](https://huggingface.co/BAAI/bge-base-en-v1.5) (MIT).
Examples include titles from the [Git reference](https://git-scm.com/docs)
and [Python library index](https://docs.python.org/3/library/index.html)
under the [Python documentation license](https://docs.python.org/3/license.html).
Contains public sector information licensed under the
[Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/).
