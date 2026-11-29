# FocusCoach

FocusCoach is a Windows desktop App designed to improve Focus and Workflow that records the foreground app, window title, and idle status in a local SQLite database, For ML to decide if its a distracting activity, its neutral or its not. This project is complex and is still in the works, but the Final project will be worth it!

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

With Code Runner 0.12.2, open `focuscoach.py` and click **Run Code**. The workspace runs `run_focuscoach.py`, which starts the tracker in the background. Wait for the launcher to finish (the Output panel shows `[Done]` with Code Runner's default execution messages), then click **Run Code** again to request a graceful stop. Code Runner rejects clicks while the launcher command is still running. **Stop Code Run** controls that command and does not request tracker shutdown.

To use the same toggle directly from PowerShell:

```powershell
.\.venv\Scripts\python.exe run_focuscoach.py
```

Run that command again to stop FocusCoach. To run the tracker attached to the current terminal instead, use `focuscoach.py` directly and press Ctrl+C to stop it.

FocusCoach writes `focuscoach.db`, `focuscoach.log`, and `focuscoach.startup.log` next to the script. If background startup fails, check `focuscoach.startup.log` for errors that occurred before normal logging started. Both the activity database and the logs may contain sensitive application names and window titles. Keep them private.

## Test

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The Windows smoke tests check that a second process can use the launcher to request a graceful stop and import the optional media bindings if installed. For an interactive check, start FocusCoach, switch between apps for at least three seconds each, and confirm the changes appear in `focuscoach.log`. With the media bindings installed, leave a supported browser playing in the foreground past the two minute idle threshold, then pause playback and confirm the window is marked idle after the threshold and settle period.
