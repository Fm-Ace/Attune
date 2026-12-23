# Attune

Attune records which app and window you use on your Windows PC. Set a task
and it can suggest which activities helped, which distracted you and which
were just navigation.

| Window | Current task | Example label |
| --- | --- | --- |
| Python web scraping tutorial | Learn Python web scraping | Useful |
| Python web scraping tutorial | Write a wedding speech | Distracting |
| Save As | Either task | Neutral |

## Run from source

Use Windows 10 version 1809 or later, 64-bit Python 3.12, WebView2 and Node.js with npm.
Open PowerShell in the project folder. Use a fresh virtual environment for the first setup.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
npm.cmd --prefix app/ui ci --ignore-scripts
npm.cmd --prefix app/ui run build
python dashboard.py
```

Activate the environment again in each new terminal. After editing a React screen,
repeat the last two commands. Python changes only require restarting the app.

Run `.\build-desktop.ps1` to create `dist/Attune-Windows.zip`. The build uses
the active Python environment and rebuilds the React interface. The portable
app includes saved example predictions. Live ML runs from Python.

## Windows desktop preview

Extract the entire **Attune-Windows.zip** into a writable folder and
double-click **Attune.exe**. Keep the _internal folder beside it. The app
uses Microsoft Edge WebView2. It stores attune.db and logs beside the
executable, so keep that folder when upgrading. A new copy in another
folder starts with a separate database.

1. Enter a goal, choose 5, 15, 25 or 50 minutes and select **Start focus**.
2. When time runs out, confirm the time you spent focusing or discard the
   session. Closing the window keeps the timer running, including during
   sleep. Your confirmation determines whether the time counts.
3. Each confirmed minute earns one XP. You start at level 1 and gain a
   level every 100 XP. There are no streak penalties. A session pays once.
4. **Start tracking** optionally records app names and window titles.
   Stop it explicitly when done, even if you close the dashboard.
   **Activity** shows the last 40 windows and lets you correct saved
   predictions. The portable preview ships without the optional ML runtime.

Starting a session replaces the tracker's current task. Ending it clears
that task unless you changed it elsewhere. Rewards never depend on labels.

## Track and predict

Use `python attune.py` for tracking alone. For live suggestions stop any running
tracker and run the following commands. The first command downloads the English
encoder once. Predictions then run offline on the CPU.

```powershell
python -m ml.setup_model
python set_task.py "Learn Python web scraping"
python attune.py --ml
```

Wait for `Predictions ready`. Change tasks from a second terminal with
`python set_task.py "New goal"`. Use `--show` or `--clear` instead of a goal
to inspect or clear it. Press Ctrl+C to stop. For background tracking
`python run_attune.py` toggles the tracker on or off.

## Reviews and personal training

A prediction can arrive after you switch windows. Match it by activity ID.
For example, type `42 d` to mark window 42 as distracting. A correction applies
to future matches of that exact app, title and task. Past scores stay recorded.
Outside the tracker use `python review.py list` or `python review.py 42 d`.

| Terminal command | Effect |
| --- | --- |
| `list` or `42` | Show recent predictions or inspect one |
| `42 u`, `42 n`, `42 d` | Choose useful, neutral or distracting |
| `42 ok`, `42 undo` | Confirm a suggestion or undo a review |
| `train on`, `samples`, `42 skip` | Enable blind reviews, list questions or skip one |
| `status`, `help` | Check eligibility or see all commands |
| `auto on`, `auto off` | Allow or block activation after validation |
| `rollback`, `train off` | Restore the previous model or return to bundled weights |

Training and automatic activation both start off. Blind reviews ask for your
answer before revealing the prediction. The minimum is 60 eligible reviews
over five days, split into 24 for fitting, 12 for confidence calibration and
24 for evaluation. Task and label coverage also matter. A passing model runs
silently for at least seven days and 24 more fresh blind answers before it
can replace the active model. See [training controls](ml/training.py) and
[validation](ml/retraining.py) for the exact rules.

## Find the code

Start with one path through the app. A click on **Start tracking** in
[`App.jsx`](app/ui/App.jsx) calls `Desktop.toggle` in [desktop.py](app/desktop.py).
[run_attune.py](run_attune.py) starts a separate Python process so closing
the window leaves tracking running.

| What you want to change | Where to start |
| --- | --- |
| Read the active app, title or idle time | [tracking/tracker.py](tracking/tracker.py) |
| Decide when to save a window | [tracking/activity_log.py](tracking/activity_log.py) → `ActivityLog.record` |
| Open the database or change its tables | [tracking/database.py](tracking/database.py) and [database_migration.py](tracking/database_migration.py) |
| Read or change the current goal | [tracking/task_state.py](tracking/task_state.py) |
| See how a saved window gets a prediction | [ml/predictions.py](ml/predictions.py) → `predict` |
| Change how the model decides | [ml/classifier.py](ml/classifier.py) → `decision` |
| Understand corrections and personal training | [ml/reviews.py](ml/reviews.py) and [ml/training.py](ml/training.py) |
| Change a screen or its colors | [app/ui](app/ui) → `App.jsx` for navigation and activity, `Focus.jsx` for the timer, `Example.jsx` and `Models.jsx` for the demos, `styles.css` for appearance |
| Change what a desktop button does in Python | [app/desktop.py](app/desktop.py) and [app/focus.py](app/focus.py) |

To follow one window through the code, open [attune.py](attune.py) at
`track_windows`. The tracker checks twice a second. A quick switch back
to the previous window creates no new row. After three seconds the log
accepts the change and saves the task. With ML enabled the worker gets
the row ID and looks up that saved task even if the user has since changed goals.

### Models and data

- [ml/datasets](ml/datasets) holds the shared examples. Private exports stay in the ignored `ml/data` folder.
- [ml/weights](ml/weights) holds learned parameters. V13 Final still loads parts from V9, V10 and V12. Keep those files together.
- [ml/research](ml/research) holds training and comparison scripts. For older commands change `python -m ml.compare_v8` to `python -m ml.research.compare_v8`. See [experiments](#model-experiments) for the other commands.
- [tests](tests) uses temporary databases. Run `python -m unittest discover -s tests` from the project root.

## How it works

```mermaid
flowchart LR
    A[Foreground window] --> B{Stable for 3 s?}
    B -->|Yes| C[(Local SQLite)]
    T[Saved task] --> C
    C -->|Active row with a task| D[Optional classifier]
    D --> E[Suggestion]
    R[Your earlier reviews] -->|Exact match| E
    E -->|Your correction| R
```

Attune checks the foreground window twice a second. A lasting change starts
a row at the first observation, even if only the task changes. Brief switches
are ignored. Each row keeps its own task. Two minutes without input counts
as idle unless a supported foreground app reports playback.

The prediction worker reads the saved task and title. It skips idle rows,
missing tasks and blank titles. Navigation screens get a neutral label.
For other windows BGE encodes the task and title separately. MiniLM reads
them together. Attune combines both scores to decide whether the window
helps with the task. The tracker keeps running if the model cannot load.

Benchmark confidence estimates how often similar decisions were correct on
synthetic examples. It rounds to five percentage points and tops out at 95%.
Neutral rules and personal choices have no confidence score. Ambiguous titles,
unfamiliar abbreviations and other languages can still lead to wrong labels.

## Model experiments

V13 Final combines BGE and MiniLM. We fitted the scoring layer with 4,000
weighted task and title combinations where a title can change labels with
the goal. Older sets helped select the model.

The [fresh challenge](ml/datasets/blind13b.csv) covers 30 tasks and 120
handwritten windows. It deliberately tests closely related distractions
and excludes neutral windows. These scores cannot estimate everyday accuracy.

| Model | Correct | Distractions caught | Useful windows flagged |
| --- | --- | --- | --- |
| V5 | 71/120 | 20/60 | 9/60 |
| V13 | 80/120 | 34/60 | 14/60 |
| V13 Final | 83/120 | 39/60 | 16/60 |

V13 Final fixed five predictions and broke two. Ten mistakes still showed
at least 90% confidence. BGE alone scored 76/120 and MiniLM alone 82/120
in the same scoring comparison. A broader improvement remains uncertain.

After model setup, compare bundled versions or reproduce the final fit.

```powershell
python -m ml.research.compare_v8 --only-new
python -m ml.research.final13
```

For V6 run `python -m ml.research.finetune --extend --output ml/data/v6`
once and add `--v6 ml/data/v6` to the comparison. Run `python -m ml.demo`
to refresh saved example predictions, rebuild the UI and run
`node app/ui/export-example.cjs` to export the standalone example.

Past scores and explicit reviews are preserved. Personal models trained
on earlier versions are incompatible with v13 final. To try this version without
affecting a personal model, use a separate checkout with its own database.

## Local files and export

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

## Tests

```powershell
python -m unittest discover -s tests -v
```

After ML setup, set `$env:ATTUNE_TEST_MODEL = "1"` and rerun the same command
to include the offline prediction worker. The tests use temporary databases.
For a manual media check, play a video in a supported foreground browser,
leave the keyboard and mouse alone for two minutes, then pause playback
and wait for the idle threshold again.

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
