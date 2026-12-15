# Local retraining

Training and automatic activation are separate opt-ins. Existing exact-match
personalization still works with both off. All state belongs to the local
attune.db. Switching PCs with Git transfers code, not personal training data.

## Terminal

In the prediction terminal, type `training on`. To also allow a passing candidate
to become active, type `training auto on`. Both settings persist across restarts.
The tracker must be running with predictions enabled to do background work.
Outside the tracker, use the same commands after `python review.py`.

| Command | Effect |
| --- | --- |
| `training` | See the current model, review counts, last comparison and reason for waiting |
| `samples` | List the ten oldest unanswered blind reviews |
| `42 u`, `42 n`, `42 d` | Answer useful, neutral or distracting for activity 42 |
| `42 skip` | Reveal the suggestion without contributing a blind answer |
| `training evaluate` | Request a check at the next idle period, with all eligibility checks intact |
| `training cancel` | Cancel a queued check, current evaluation or silent trial |
| `training auto off` | Keep the current model and block future activations |
| `training rollback` | Switch to the previous model or bundled fallback and disable activation |
| `training off` | End sampling, cancel pending work, release pending questions and use bundled weights |
| `training forget` | Discard learned models and comparisons, retain reviews and the sampling setting |
| `training clear confirm` | Permanently remove reviews, remembered choices and training data. Keep original predictions and activity logs |
| `training help` | Show the shortcuts |

## UI integration

Use the same objects as the terminal. Run synchronous database calls on a worker
thread and refresh the selected row after each answer. Only render the fields
returned by Reviews. The raw database contains the model's hidden suggestion.

```python
from reviews import Reviews

reviews = Reviews("attune.db")
training = reviews.training
status = training.status()
pending = training.pending(limit=10)

# Call from the corresponding button handlers.
def enable_training():
    return training.configure(enabled=True)

def allow_activation():
    return training.configure(automatic=True)

def answer(activity_id, label):
    return reviews.save(activity_id, label)

def skip(activity_id):
    training.skip(activity_id)
    return reviews.get(activity_id)
```

The service also exposes request_run(), cancel(), rollback(), forget_model() and
clear_reviews(confirm=True). All control methods return a status dictionary.
Show ValueError messages inline. Retry transient sqlite3.Error failures.
Use enabled and automatic for toggles, active and trial for run IDs (None means
bundled or no trial), reviewed, class_counts, samples, response_rate, changes,
trial_answers and reason for progress. next_check is the next scheduled eligibility
check as Unix seconds, subject to power and activity. comparison contains the latest
completed evaluation and any trial metrics. Its matrices use useful, distracting,
neutral in that order, with actual classes on rows and predictions on columns.

When pending is true, Reviews.get and recent hide prediction, label, source,
margin and confidence. Offer three choices and skip. Do not offer confirm.
After answering, refresh from Reviews. Use model_revision to distinguish local
runs (suffix /local-N) from the bundled model. Percentages describe the model,
even when a human or remembered choice overrides its suggestion.

## Data flow and selection

1. The prediction worker draws a 10% sample before scoring. A blind answer
   must be explicit. A later edit or undo invalidates blind provenance.
   Other explicit reviews can train the head. Model guesses never become targets.
2. The scheduler checks weekly for at least 50 review changes since the last
   completed comparison. The existing tracker mutex ensures a single worker.
   It yields to queued predictions between feature vectors. It needs five minutes
   idle and AC power. Resuming desktop use pauses work. Shutdown drops transient
   vectors and the next eligible check can restart from a fresh snapshot.
3. The snapshot uses the latest explicit review per activity, removes conflicts
   and collapses repeated normalized app/title/task triples. Split whole UTC
   activity days chronologically into roughly 60% fit, 20% calibration and 20%
   evaluation. Exclude earlier rows sharing tasks or titles with later groups,
   late reviews past the split cutoff and previously used evaluation IDs.
4. Require ten fit days, 150 binary training rows and 50 of each class. Use
   at least 100 blind calibration rows and 150 fresh scored blind test rows,
   with at least three days in each later group, 40 per binary test class and
   15 test tasks. Require both prediction directions. **400 is a lower bound**.
   Filtering, task repetition and the date split can require many more reviews.
   If evidence stays sparse, exact matches remain the only personalization.
5. Reuse the loaded BGE encoder. Fit a ridge correction to the bundled weights
   with penalty 10 and up to 256 rows per class. Neutral rules stay fixed.
   Fit separate confidence coefficients on calibration rows. Reject invalid
   coefficients. The public synthetic audit is a regression check only.

## Release checks

- Compare candidate, active and bundled heads on identical later windows.
  Require macro F1 improvement of 0.02 over active, no loss versus bundled and
  a positive lower 95% bound from 2,000 paired task bootstrap samples. Require
  no worse useful-work false alarms, distraction recall, neutral errors or
  Brier score, and calibration error at most five points. Replay prior exact
  matches separately and reject fewer correct answers. Require no loss on the
  bundled audit. Rejected comparisons consume their evaluation IDs.
- A passing candidate stays hidden for at least seven days and 100 additional
  distinct scored blind answers covering both classes. The worker uses the same
  vector for both heads. Compare quality again and reject a p95 slowdown over
  10% using common encoder time plus each head's decision time. This estimate
  excludes UI rendering and database writes. Only activate with automatic
  activation enabled. Check fresh batches against the previous model afterward
  and roll back on regression. During a silent trial the active model serves
  as the comparison baseline.
- Training uses one BLAS thread. The scheduler samples process working set
  and CPU time normalized by logical processor count over five-second intervals.
  Throttle before 5% CPU, pause above 950 MB or below 500 MB available, abort
  at 1 GB or a measured CPU breach. These are sampled safeguards, not hard OS
  quotas. Benchmark on each target device. A missed prediction cancels a trial.
- SQLite stores little-endian float arrays, calibration, revision, digest,
  aggregate metrics, example IDs and model pointers together. A single transaction
  publishes a run only if settings and review generation still match. Inference
  checks the bundled digest, encoder version, shape, calibration and checksum.
  Corrupt models fall back to bundled. Editing a contributing review invalidates
  the affected weights and reverts dependent live state. Earlier scores stay
  recorded. Deleting learning data does not erase the original activity log.

## Reproduction

Run the README test suite in the ML environment. tests/test_training.py uses a
temporary database, controlled vectors and an advanced trial timestamp to test
acceptance, rejection, monitoring, corruption, cancellation and undo. These
fixtures verify control flow. Real improvements require representative reviews
on the device and completion of the actual silent trial.
