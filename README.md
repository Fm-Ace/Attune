# Attune

Attune is a Windows desktop App designed to improve Focus and Workflow that records the foreground app, window title, and idle status in a local SQLite database, For ML to decide if its a distracting activity, its neutral or its not. This project is complex and is still in the works, but the Final project will be worth it!

## Setup

On Windows 10 version 1809 or later, or Windows 11, with 64-bit Python 3.12 installed, run these commands in PowerShell from the repository:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

To keep supported foreground apps marked active while Windows reports they are playing media, also install the optional media bindings:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-media.txt
```

## Run

With Code Runner 0.12.2, open `attune.py` and click **Run Code**. The workspace runs `run_attune.py`, which starts the tracker in the background. Wait for the launcher to finish (the Output panel shows `[Done]` with Code Runner's default execution messages), then click **Run Code** again to request a graceful stop. Code Runner rejects clicks while the launcher command is still running. **Stop Code Run** controls that command and does not request tracker shutdown.

To use the same toggle directly from PowerShell:

```powershell
.\.venv\Scripts\python.exe run_attune.py
```

Run that command again to stop Attune. To run the tracker attached to the current terminal instead, use `attune.py` directly and press Ctrl+C to stop it.

Attune writes `attune.db`, `attune.log`, and `attune.startup.log` next to the script. If background startup fails, check `attune.startup.log` for errors that occurred before normal logging started. Both the activity database and the logs may contain sensitive application names and window titles. Keep them private.

## Upgrading from FocusCoach
cker is still running, launching Attune requests a graceful stop. Once the old tracker has exited, launch Attune again. Both versions share the Windows single-instance guard, so Attune only migrates the database after it starts as the sole tracker. On first start, if only `focuscoach.db` exists beside the scripts, Attune takes a SQLite backup into `attune.db` and leaves the original in place. If both exist, Attune uses the existing `attune.db` without merging or overwriting either file during migration. Previous logs remain in place. The exporter reads `attune.db` by default, or reads `focuscoach.db` if the new database has not been created yet. It does not migrate or modify either database. To select the old database explicitly, pass `--db focuscoach.db`.

If a large first backup exceeds the background launcher’s startup timeout, run `attune.py` directly to complete the migration, then stop it with Ctrl+C before using the launcher again.

## Set your current task

Run these commands in PowerShell from the repository:

```powershell
.\.venv\Scripts\python.exe set_task.py "Build Attune's ML classifier"
.\.venv\Scripts\python.exe set_task.py --show
.\.venv\Scripts\python.exe set_task.py --clear
```

The task persists across restarts. You can set or clear it while Attune is running.
A task change that lasts three seconds starts a new activity row at the time it was
first observed, even if the foreground window stays the same.

Each activity stores its own snapshot in the nullable SQLite column `task_context`.
Historical rows and rows recorded without a task have SQL NULL and export as blank
cells in the CSV field of the same name.

## Suggest activity labels locally

Attune uses BAAI's bge-base-en-v1.5. If you used Leaf or GTE-small, run
setup again to download BGE-base. Existing predictions keep their original
model revision. After creating the virtual environment, run:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-ml.txt
.\.venv\Scripts\python.exe -m ml.setup_model
```

Set a task, then start Attune in this PowerShell window:

```powershell
.\.venv\Scripts\python.exe set_task.py "Learn Python web scraping"
$env:ATTUNE_ML = "1"
.\.venv\Scripts\python.exe attune.py
```

In VS Code, **Terminal → Run Task → Run Attune with predictions** starts
the foreground tracker using the project's `.venv`. Stop any background
tracker first. Code Runner's **Run Code** toggle hides terminal output.

Match the activity ID to its prediction, even after switching apps:

```text
#42 [chrome.exe] Python web scraping tutorial
#42 Prediction: useful (~98% benchmark confidence)
```

Press Ctrl+C to stop. Remove the setting with `Remove-Item Env:ATTUNE_ML`.
The background worker compares each new window title with the task saved for that
row. It skips idle activity, empty titles and missing tasks. Once set up, predictions
run offline. If the model fails to load, tracking continues and logs the error.

### Correct a prediction

Wait for the prediction line, type a command in the same terminal and press Enter.
Use your own activity ID in place of 42. Tracking continues while you type.

| Command | Action |
| --- | --- |
| `recent` | List the last ten predictions with IDs and current labels |
| `42` | Check the window, saved task and original prediction |
| `42 u`, `42 n`, `42 d` | Mark useful, neutral or distracting |
| `42 ok` | Confirm the suggestion shown when #42 was predicted, including a personal suggestion |
| `42 undo` | Undo the last review for this ID |
| `help` | Show the shortcuts |

With the tracker stopped or in the background, run `python review.py recent`
or `python review.py 42 d` from the project folder. Reviews stay in the local
database. The latest explicit review wins on future exact matches of app,
title and task. Changing the task leaves other contexts alone. Undo the
review on its original ID to stop using it or restore a previous preference.
Past predictions stay as recorded. A prediction alone never creates a preference.

For example, after `42 d`, the next visit to the same tutorial might show

```text
#57 Prediction: distracting (personal, from #42) | model: useful (~98% benchmark confidence)
```

The percentage belongs to BGE's original guess. There is no percentage for a
personal decision, a neutral rule or an older prediction without a saved score.
Personalization works immediately without changing the model weights.

### How reliable are the scores?

The percentage estimates how often the classifier was correct on synthetic
windows at a similar distance from its decision threshold. Each of seven
groups was scored using weights fitted without that group's tasks or titles.
Run `python -m ml.calibrate` offline after model setup to reproduce the counts.

| Absolute margin | Terminal estimate | Cross-validation | Separate audit |
| --- | ---: | ---: | ---: |
| Under 0.2 | ~65% | 64/98 | 9/11 |
| 0.2 to under 0.5 | ~93% | 150/162 | 18/22 |
| 0.5 or higher | ~98% | 248/253 | 46/46 |

These are rough group averages. The lower two bands both scored about 82%
on the small audit sample. Check ambiguous suggestions yourself. Accuracy
on your own sessions is unknown. Recheck these bands when changing weights
or the decision threshold.

### Connect a Python UI

Use the same API as the terminal. Call it from a worker thread to keep the UI
responsive during database writes. Start Attune once to create the database.

```python
from reviews import Reviews

reviews = Reviews("attune.db")  # Use the absolute path if launched elsewhere.
rows = reviews.recent(50)
selected = reviews.get(42)
updated = reviews.save(42, "useful")  # Or "neutral", "distracting", "confirm"
restored = reviews.undo(42)
```

Render each dictionary by `id`. Replace the selected row with the result of save or undo. Show
ValueError messages inline and allow retry on sqlite3.Error.

| Field | UI use |
| --- | --- |
| `label`, `source` | Current label and its source (`model`, `personal` or `review`) |
| `confidence` | Fraction from 0 to 1 for the current model label. Hide when None |
| `suggestion`, `matched_activity_id` | Original suggestion and the activity it borrowed from, if any |
| `prediction`, `model_confidence`, `margin` | Underlying model label, estimated accuracy and signed classifier score relative to the threshold |
| `review`, `reviewed_at` | Explicit choice and UTC time, both None until reviewed |

To inspect original predictions in a SQLite viewer, run:

```sql
SELECT a.id, a.app, p.label, p.similarity
FROM activity_log AS a JOIN activity_predictions AS p ON a.id = p.activity_id
ORDER BY a.id DESC LIMIT 20;
```

Similarity measures how closely the title matches the task. It isn't a probability.
Navigation can be misclassified, so labels are suggestions only.

Attune uses BGE-base with the bundled activity-v1 classifier. Run
`python -m ml.experiment` after setup to reproduce the weights and compare
against similarity alone. On 100 synthetic audit cases the classifier got 93
right and caught 39 of 40 distractions. It flagged 6 of 40 useful windows.
Real activity may differ.

For the earlier similarity benchmarks, run `python -m ml.compare bge` in the activated environment. Replace `bge`
with any key below to compare models. Each command downloads that model
if needed. Use `--folder PATH` for an existing local model directory.

The benchmark chooses each threshold on 180 synthetic examples in workflows.csv.
It then scores 100 other examples across 20 tasks in holdout.csv. Each task
includes two useful windows, two distractions and one neutral window. The
navigation rules were refined during development, so these results are for
model selection, not an independent estimate of accuracy on personal data.

| Model | Key | Correct | Distractions caught | Useful windows flagged |
| --- | --- | ---: | ---: | ---: |
| BGE-base | bge | 84/100 | 25/40 | 1/40 |
| Leaf | leaf | 81/100 | 24/40 | 3/40 |
| GTE-small | gte | 77/100 | 18/40 | 1/40 |
| all-MiniLM-L6-v2 | mini | 77/100 | 19/40 | 2/40 |
| MS MARCO MiniLM L6 | marco6 | 69/100 | 33/40 | 23/40 |
| MS MARCO MiniLM L12 | marco12 | 68/100 | 34/40 | 25/40 |

Set `$env:ATTUNE_TEST_MODEL = "1"` before running the suite to include the offline
model test using a temporary activity database.

## Next steps for predictions

1. **Sample unreviewed activities.** Ask for confirmations as well as corrections
   on a random sample so accuracy estimates include correct predictions.
2. **Validate confidence locally.** Compare benchmark estimates with observed
   accuracy on randomly reviewed windows across separate days.
3. **Improve the classifier.** Train on earlier reviewed sessions. Reserve later
   sessions and unfamiliar tasks for evaluation. Track useful work flagged by
   mistake, distractions missed and neutral errors separately. Compare against
   the current version before switching. Keep CPU under 5% at five-second
   intervals and peak RAM under 1 GB. Keep the prior weights for rollback.

## Inspect your activity data

Run these commands locally from the repository in PowerShell:

```powershell
.\.venv\Scripts\python.exe ml\export_data.py
.\.venv\Scripts\python.exe ml\prepare_data.py inspect
```

The report summarizes the exported CSV: valid and invalid rows, duplicate IDs, missing fields
(including task context), idle counts, duration statistics, and the most frequent apps.
Later occurrences of an ID are excluded from valid statistics. The report omits window
titles and task text. Keep the raw export local because it can contain personal activity data.


## Test

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The Windows smoke tests check that a second process can use the launcher to request a graceful stop and import the optional media bindings if installed. For an interactive check, start Attune, switch between apps for at least three seconds each, and confirm the changes appear in `attune.log`. With the media bindings installed, leave a supported browser playing in the foreground past the two minute idle threshold, then pause playback and confirm the window is marked idle after the threshold and settle period.


<!-- /coderabbit-ai-generated:v1 -->
