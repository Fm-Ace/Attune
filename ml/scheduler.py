"""Run bounded work only when the live prediction queue is empty"""

import logging
import time

import psutil

from ml.policy import MIN_CHANGES, MIN_REVIEWS
from ml.training import WEEK, state

logger = logging.getLogger(__name__)


def idle_on_ac():
    from tracking.tracker import get_idle_seconds

    battery = psutil.sensors_battery()
    return (battery is None or battery.power_plugged) and get_idle_seconds() >= 300


class Scheduler:
    """One per tracker process, protected by Attune's single-instance mutex."""

    def __init__(self, db, classifier):
        self.db = db
        self.classifier = classifier
        self.job = None
        self.check_after = 0
        self.trial_check = 0
        self.process = psutil.Process()
        self.started = time.monotonic()
        self.cpu = time.process_time()

    def stop_job(self):
        """Drop transient vectors on cancellation, shutdown or a changed snapshot."""
        if self.job is not None:
            self.job.close()
            self.job = None
            self.limits.restore_original_limits()

    def defer(self, reason, delay=WEEK):
        self.stop_job()
        with self.db:
            self.db.execute(
                "UPDATE training_state SET reason=?,requested=0,next_check=?",
                (reason, time.time() + delay),
            )

    def resources(self):
        """Account for all threads in this process, including live inference."""
        info = self.process.memory_info()
        if info.rss >= 1_000_000_000:
            raise MemoryError
        elapsed = time.monotonic() - self.started
        cpu = (time.process_time() - self.cpu) / (psutil.cpu_count() or 1)
        if elapsed >= 5:
            if cpu / elapsed >= 0.05:
                raise MemoryError
            self.started = time.monotonic()
            self.cpu = time.process_time()
        if info.rss >= 950_000_000 or psutil.virtual_memory().available <= 500_000_000:
            self.check_after = time.monotonic() + 30
            return False
        # Pause at 4% of total CPU capacity to leave room for live predictions.
        return cpu < 0.20

    def tick(self):
        """A failed experiment must not disable activity predictions."""
        if time.monotonic() < self.check_after:
            return
        try:
            self.step()
        except MemoryError:
            with self.db:
                self.db.execute("UPDATE training_state SET trial=NULL WHERE trial IS NOT NULL")
            self.defer("Training stopped at the CPU or RAM limit.")
        except Exception as error:
            from ml.evaluation import Blocked

            if isinstance(error, Blocked):
                self.defer(str(error))
            else:
                logger.exception("Training check failed")
                self.defer("Training check failed. See local log.", 3600)

    def step(self):
        """Resume the current snapshot only while its settings and reviews are unchanged."""
        settings = state(self.db)
        if self.job is not None and settings != self.settings:
            self.stop_job()
        if self.job is None:
            self.check_after = time.monotonic() + 5
        if not settings["enabled"]:
            return
        if settings["trial"] and not self.resources():
            return
        if not idle_on_ac():
            if self.job is not None:
                self.check_after = time.monotonic() + 5
            return
        from ml.retraining import check_trial, experiment, publish

        if settings["trial"] or settings["active"]:
            if time.monotonic() >= self.trial_check and self.job is None:
                self.trial_check = time.monotonic() + 60
                check_trial(self.db, settings, self.classifier.weights)
                settings = state(self.db)
            if settings["trial"]:
                return
        if settings["next_check"] > time.time():
            return
        if self.job is None:
            count = self.db.execute(
                "SELECT COUNT(DISTINCT activity_id) FROM activity_reviews"
            ).fetchone()[0]
            if count < MIN_REVIEWS:
                self.defer("Collecting reviews. Type samples to answer.")
                return
            if settings["generation"] - settings["last_generation"] < MIN_CHANGES:
                self.defer(f"Collecting reviews. Need {MIN_CHANGES} changes since the last evaluation.")
                return
            with self.db:
                self.db.execute(
                    "UPDATE training_state SET reason='Evaluating locally during idle time.'"
                )
                settings = state(self.db)
            if not settings["enabled"] or settings["next_check"] > time.time():
                return
            from threadpoolctl import threadpool_limits

            # NumPy can otherwise use every core for a single matrix solve.
            self.limits = threadpool_limits(limits=1, user_api="blas")
            self.settings = settings
            self.started = time.monotonic()
            self.cpu = time.process_time()
            self.job = experiment(self.db, self.classifier, settings)
            self.check_after = 0
        if self.resources():
            try:
                next(self.job)
            except StopIteration as result:
                self.resources()
                self.stop_job()
                publish(self.db, settings, result.value)
