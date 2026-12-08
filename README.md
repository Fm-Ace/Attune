<!-- coderabbit-ai-generated:v1 -->

<!-- coderabbit-ai-generated-section:v1:4b2d7123e4ab87bc6e3d8c9d514a21230841abe9e6cf26bb543764860cceae3f -->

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

<!-- coderabbit-ai-generated:v1 -->

<!-- coderabbit-ai-generated-section:v1:4fbce848d019ee69984cff37cd8a8ffbb957e43a82c4d2bf13883e9089645903 -->

<!-- coderabbit-ai-generated:v1 -->

<!-- coderabbit-ai-generated-section:v1:2ffd340a51d6254169924a5012d81aa791cabca3322441f1b913e1f14045651c -->

<!-- coderabbit-ai-generated:v1 -->

<!-- coderabbit-ai-generated-section:v1:e57b0456e8f09ecad4875bb41cb40b85192bbfea6e8e000e9bf0aba2260f296c -->

If the old tracker is still running, launching Attune requests a graceful stop. Once the old tracker has exited, launch Attune again. Both versions share the Windows single-instance guard, so Attune only migrates the database after it starts as the sole tracker. On first start, if only `focuscoach.db` exists beside the scripts, Attune takes a SQLite backup into `attune.db` and leaves the original in place. If both exist, Attune uses the existing `attune.db` without merging or overwriting either file during migration. Previous logs remain in place. The exporter reads `attune.db` by default, or reads `focuscoach.db` if the new database has not been created yet. It does not migrate or modify either database. To select the old database explicitly, pass `--db focuscoach.db`.

<!-- /coderabbit-ai-generated:v1 -->

<!-- /coderabbit-ai-generated:v1 -->

<!-- coderabbit-ai-generated:v1 -->

<!-- coderabbit-ai-generated-section:v1:1a2d5950c348cdc9b8c0c4cc6a22911900bc8a04f751c627abdb4f363fe1bd87 -->

If a large first backup exceeds the background launcher’s startup timeout, run `attune.py` directly to complete the migration, then stop it with Ctrl+C before using the launcher again.

<!-- /coderabbit-ai-generated:v1 -->

<!-- /coderabbit-ai-generated:v1 -->

<!-- coderabbit-ai-generated:v1 -->

<!-- coderabbit-ai-generated:v1 -->

<!-- coderabbit-ai-generated-section:v1:ed56ce5dcc1dee6f38f4bf488d585b45cf46efae003e7fe4b1d16b74495c3108 -->

## Set your current task

Run these commands in PowerShell from the repository:

```powershell
.\.venv\Scripts\python.exe set_task.py "Build Attune's ML classifier"
.\.venv\Scripts\python.exe set_task.py --show
.\.venv\Scripts\python.exe set_task.py --clear
```

The task persists across restarts. You can set or clear it while Attune is running.
A task change that lasts two seconds starts a new activity row at the time it was
first observed, even if the foreground window stays the same.

Each activity stores its own snapshot in the nullable SQLite column `task_context`.
Historical rows and rows recorded without a task have SQL NULL and export as blank
cells in the CSV field of the same name.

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

<!-- /coderabbit-ai-generated:v1 -->

<!-- /coderabbit-ai-generated:v1 -->

## Test

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The Windows smoke tests check that a second process can use the launcher to request a graceful stop and import the optional media bindings if installed. For an interactive check, start Attune, switch between apps for at least three seconds each, and confirm the changes appear in `attune.log`. With the media bindings installed, leave a supported browser playing in the foreground past the two minute idle threshold, then pause playback and confirm the window is marked idle after the threshold and settle period.


<!-- /coderabbit-ai-generated:v1 -->