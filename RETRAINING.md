# Local retraining design

**Ready to implement in stages. Disabled until implemented and validated.**
The first milestone is collecting representative labels. There is no need to wait for
a training run to benefit from exact-match personalization.

## What changes

A review already fixes an exact repeat. Retraining would use many reviews to improve
predictions on *new* titles. Keep the BGE encoder, tokenizer, feature order, neutral
rules and decision cutoff frozen. Fit only a small adjustment to the bundled ridge
classifier. Keep explicit choices above all model output. Never feed an unreviewed
prediction, a confidence estimate or a remembered label back as a target.

    Reviews.save / undo -> SQLite review history + sample provenance
                                     |
                       scheduler -> immutable snapshot
                                     |
                 chronological split and overlap removal
                        |            |             |
                   fit adjustment  calibrate   final comparison
                        |            |             |
                        +------ candidate ---------+
                                     |
                         quality and resource gates
                                     |
                    shadow trial -> activate or discard
                                     |
    live BGE features -> active weights + calibration -> personal match -> review

## 1. Collect and protect the evidence

- Default to off. Opting in enables random review requests, training and shadow
  evaluation. Enable automatic activation separately. Keep every operation local.
  No uploads, new model downloads, background service or database export.
- Add a versioned, additive migration under the existing startup lock.
  Store sample invitations in review_samples(activity_id PRIMARY KEY, selected_at,
  selection_probability, status, answered_review_id). A random draw on each eligible
  new activity happens before looking at confidence or correctness. Start at 10%.
  Offer pending items via a terminal command, hide the suggestion until answered,
  allow skip, and record skips. Require an explicit label for blind samples.
  Tie answers to review IDs with ON DELETE SET NULL. Clear the answer link on undo
  or a subsequent edit. Use non-reusable review identities for new references.
- Keep existing reviews for fitting only. Use the latest explicit answer per activity.
  Drop idle, missing task/title, missing prediction and superseded rows. Collapse
  repeated normalized (app, title, task) triples to one vote. Exclude conflicting
  labels on identical triples until resolved. Never interpret silence as acceptance.
- Use only blind random responses for calibration, final testing and shadow checks.
  Report response rate and class balance. Skips can still bias the result.
  Keep neutral responses in end-to-end evaluation. Exclude neutral targets and
  rule-routed inputs from binary fitting. Count neutral mistakes separately.
- A monotonic review generation in SQLite advances on save, undo and deletion.
  Read a consistent snapshot in one short transaction. Store only run membership
  IDs and label hashes keyed locally in the database, never raw text in manifests or
  logs. Invalidate affected candidates on changes. For an active model affected by
  undo, deletion or a changed training label, revert to bundled weights and purge
  derived artifacts before rebuilding. Forgetting the model leaves reviews intact.
  A separate delete-data operation removes reviews, samples and derived artifacts.

## 2. Schedule and split

Proposed initial minimums are conservative release gates, subject to validation.
A shortfall returns a reason and counts. Keep the working model indefinitely.

1. Check counts once a week or on explicit request. Allow one run at a time using a
   process lock. Require 50 changed eligible examples since the last attempt.
   Start only on AC power after five idle minutes. Pause on user activity, low
   memory, battery, queued live work or shutdown. Back off after failure.
2. Sort by activity start day in UTC. Split whole days chronologically, oldest
   60% for fitting, next 20% for calibration, latest 20% for evaluation. Freeze
   boundaries before fitting. Reject labels reviewed after the relevant cutoff
   for historical training and calibration. Normalize whitespace and case, then
   remove earlier rows sharing a task or title with a later split. Check disjointness
   after filtering. Exclude previously used evaluation IDs from future test sets.
3. After filtering, require at least 150 training examples across ten days with
   50 per binary class, 100 scored calibration examples and 150 fresh scored
   test examples with 40 of each binary truth and at least 15 distinct test tasks.
   Each later split needs three or more days and both prediction directions.
   Collect more data if any check fails. Never fill gaps with synthetic labels.
   For sparse users, exact-match memory may remain the only personalization.

## 3. Train and calibrate

- A proposed ml/retraining.py coordinator requests one feature vector at a time
  through the existing prediction worker at low priority. Reuse its one BGE
  instance. No second encoder. Set BLAS and Torch to one thread. Keep at most
  512 distinct fit rows, sampled deterministically across days and classes.
  Retain features only in memory. Restart interrupted work from a clean snapshot.
- Reuse ml.classifier.features. For matrix X and targets y in {-1,+1}, compute
  residuals y - X @ bundled_weights. Fit a ridge correction using the dual solve
  in ml.experiment.fit with residuals in place of y. Start with fixed penalty 10.
  Add the correction to the bundled weights each time to avoid cumulative drift.
  Reject wrong shapes, NaN and infinity. Freeze this recipe before the final test.
- Fit ml.calibrate.fit_confidence on candidate margins and correctness from the
  calibration split only. Require the estimated probability to increase with
  distance on both sides. Reject unstable fits or confidence below chance at
  the boundary. Store coefficients with weights. Never borrow another model's
  calibration. Apply the same rounding and cap as the live implementation.
- Evaluate the exact serialized candidate, current active model and bundled model
  on identical untouched rows, with exact-match memory disabled. Also replay the
  complete pipeline with only reviews available before each prediction. Separate
  model and memory results. Record confusion matrices, macro F1, useful windows
  flagged distracting, distraction recall, neutral errors, Brier score and ten-bin
  calibration error on the common scored subset. Include counts and exclusions.

## 4. Promotion and rollback

- Require at least two percentage points higher macro F1 than active, no worse
  than bundled, and a positive lower bound on the paired improvement over active
  across 2,000 task-block bootstrap resamples at 95% confidence. Do not worsen
  useful-to-distracting rate, distraction recall, neutral error rate or Brier
  score against active. Require calibration error at most 5 percentage points.
  Fail closed on missing classes, metrics or inconclusive evidence. Use the
  checked-in synthetic suites as regression checks only, never as personal evidence.
- Measure combined Attune CPU as process CPU time divided by wall time and logical
  processor count over five-second intervals. Require under 5% per interval and
  peak working set below 1,000,000,000 bytes for tracking plus training. Sample
  memory during the run, pause before exhaustion and discard on a breach.
  Check foreground prediction latency against the active baseline on the same PC.
  Block release on dropped rows or over 10% slower p95. Validate on laptop and PC.
- Run a passing candidate silently on shared features for at least seven days and
  100 additional blind responses with both classes. Keep showing the active model.
  Recheck metrics on this fresh batch, requiring no regression in macro F1 or
  safety metrics. Do not tune against failures and retry on the same test data.
- Keep immutable per-run files in the local user app-data directory outside the
  repository, scoped to a database UUID. Write a temporary directory, flush and
  verify, then rename on the same volume. Use NumPy with allow_pickle=False and a
  JSON manifest with schema, encoder revision, bundled digest, feature version,
  cutoff, calibration, sample counts, metrics and SHA-256 of the weights.
- Store training_runs(run_id, state, timestamps, snapshot_generation, metrics,
  reason), run_examples(run_id, activity_id, split, review_identity), and a
  singleton active/previous pointer in SQLite. Activate in one transaction
  after checking snapshot validity. Swap immutable predictors between rows.
  Persist the run ID and calibration version with each new prediction. Never
  change historical labels or scores. Keep the previous valid run and bundled
  fallback. On corruption, revision mismatch, load failure or inference failure,
  fall back to bundled, retry the row once, disable promotion and record a reason.
- Continued monitoring uses fresh blind samples. Revert on the same safety
  regressions over a new 100-response window. Manual rollback disables automatic
  activation until explicitly re-enabled. Clean orphan files on startup.

## 5. Implementation order and acceptance

| Stage | Deliverable | Required checks before advancing |
| --- | --- | --- |
| 1 | Sampling, consent, migrations, counts and review invalidation | Upgrade an old DB, skip, undo, duplicates, concurrent writes, restart, delete |
| 2 | Offline snapshot, split, fit and report with no activation path | Time leakage, repeated tasks, insufficient data, determinism, corrupted inputs, no network |
| 3 | Idle scheduler and shadow mode | Live queue priority, pause/resume, crash recovery, power and resource limits, no visible label changes |
| 4 | Opt-in activation, monitoring, rollback and purge | Interrupted writes, stale generation, bad hash, model mismatch, rollback during inference, restart and history preservation |

Expose a small TrainingService with status(), configure(), request_run(), cancel(),
rollback() and forget_model(). Return plain dictionaries with state, counts, blockers,
last comparison, active revision and next check time. The terminal and eventual UI
call this same service. No UI dependency belongs in the worker. Suggested commands
are training status, training on, training off, training evaluate, training cancel,
training auto on, training rollback and training forget. Turning training off cancels
pending work and restores the bundled model. These commands are planned only.
