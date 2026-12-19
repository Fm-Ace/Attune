# Attune

Attune keeps a local timeline of the windows you use on Windows. Set a task and
it can suggest which activities helped, which were distractions, and which were
just navigation.

| Window | Current task | Example label |
| --- | --- | --- |
| Python web scraping tutorial | Learn Python web scraping | Useful |
| Python web scraping tutorial | Write a wedding speech | Distracting |
| Save As | Either task | Neutral |

## Start tracking

Use PowerShell in the project folder on Windows 10 version 1809 or later,
or Windows 11. Install 64-bit Python 3.12 first.

```powershell
py -3.12 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
& $py set_task.py "Learn Python web scraping"
& $py attune.py
```

Switch to another app for at least three seconds. Its name and window title
should appear in the terminal. Press **Ctrl+C** to stop. In a new PowerShell
window, set `$py` again before using the commands below.

| To do this | Run |
| --- | --- |
| Change tasks while tracking | `& $py set_task.py "Write a wedding speech"` |
| Check the saved task | `& $py set_task.py --show` |
| Clear it | `& $py set_task.py --clear` |
| Start or stop background tracking | `& $py run_attune.py` |
| Keep supported foreground media active during playback | `& $py -m pip install -r requirements-media.txt`, then restart |

Only one tracker can run at a time. A second launch asks the running copy
to stop. In VS Code, **Run Code** on `attune.py` uses the background toggle.
Wait for the launcher to finish before clicking again. **Stop Code Run** only
stops the launcher.

## Suggest activity labels locally

Stop the tracker before changing modes. The first setup needs internet access
to download the Python packages and pinned English encoder. After that,
predictions run offline on the CPU.

```powershell
& $py -m pip install -r requirements-ml.txt
& $py -m ml.setup_model
& $py set_task.py "Learn Python web scraping"
& $py attune.py --ml
```

In VS Code you can also use **Terminal > Run Task > Run Attune with predictions**.
Wait for `Predictions ready`. A result may arrive after you switch windows.
Match it to the activity by number.

```text
#42 [Chrome] Python web scraping tutorial
#42 Prediction: useful (~95% benchmark confidence)
```

Type `42 d` and press Enter to mark that activity distracting. Use the ID
shown on your screen. The next time that exact app, title and task appear
together, your choice takes priority. Past predictions keep their original
model and score.

| Command | What it does |
| --- | --- |
| `list` or `42` | List recent predictions or inspect one window and its saved task |
| `42 u`, `42 n`, `42 d` | Mark it useful, neutral or distracting |
| `42 ok` or `42 undo` | Confirm the original suggestion or undo the latest review |
| `train on` | Start occasional blind reviews for optional personal training |
| `samples` or `42 skip` | See pending questions or skip one and reveal its prediction |
| `status` or `help` | See learning progress or all commands |

Outside the tracker, run `& $py review.py list` or `& $py review.py 42 d`.
A single review changes future exact matches. Learning across different
windows takes at least 60 eligible reviews over five days and a seven-day
silent trial with at least 24 fresh scored answers. Training and automatic
activation both start off. See [training and rollback](RETRAINING.md) for
eligibility, `auto on`, `rollback`, `train off` and the [Python API](RETRAINING.md#ui-integration).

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
For other windows the encoder turns each text into a vector. A small trained
classifier compares those vectors. The tracker keeps running if the model
cannot load.

Benchmark confidence estimates how often similar decisions were correct on
synthetic examples. It rounds to five percentage points and tops out at 95%.
Neutral rules and personal choices have no confidence score. Ambiguous titles,
unfamiliar abbreviations and other languages can still lead to wrong labels.

## Model results

Attune uses BGE-base with a fine-tuned final layer and a small classifier.
On 566 synthetic windows across 88 tasks, v5 made 42 mistakes, down from
59 for v3. These tests do not measure accuracy on your desktop.

| Measure | v3 | v5 |
| --- | ---: | ---: |
| Correct labels | 89.6% | 92.6% |
| Useful windows flagged as distracting | 45 / 239 | 31 / 239 |
| Distractions missed | 14 / 239 | 11 / 239 |
| Calibration error | 6.13% | 4.34% |

On the sessions set, v5 missed five distractions where v3 missed two.
See [training recipes and measurements](EXPERIMENTS.md) for the full comparison.

If you already have the pinned BGE encoder, the new weights come with the
project. Old predictions keep their scores. Personal models trained on v3
cannot be used with v5. Attune falls back to the bundled model when it
encounters incompatible weights. Your explicit reviews still apply.

## Local files and export

Keep `attune.db`, `attune.log`, `attune.startup.log`, their backups and exported
CSVs private. They can contain window titles, task text or reviews. Check
`attune.startup.log` first if the background launcher fails.

```powershell
& $py ml\export_data.py
& $py ml\prepare_data.py inspect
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
allows, run `& $py attune.py` once in the foreground.

## Tests

```powershell
& $py -m unittest discover -s tests -v
```

After ML setup, set `$env:ATTUNE_TEST_MODEL = "1"` and rerun the same command
to include the offline prediction worker. The tests use temporary databases.
For a manual media check, play a video in a supported foreground browser,
leave the keyboard and mouse alone for two minutes, then pause playback
and wait for the idle threshold again.
