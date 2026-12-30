"""Train personal weights and check them against fresh reviews"""

import hashlib
import json
import time

import numpy as np

from ml.classifier import USEFUL_CUTOFF, decision
from ml.confidence import BUNDLED_CONFIDENCE, model_confidence
from ml.window_text import window_vector
from ml.evaluation import (
    check_counts,
    lower_bound,
    metrics,
    normalize,
    regressions,
    replay,
    require,
    snapshot,
    split,
)
from ml.fitting import adjust, calibrate_local
from ml.policy import MIN_PER_CLASS, MIN_TASKS, TRIAL_ROWS, model_revision
from ml.training import WEEK, rollback, state


def revision(base):
    """Reject a saved adjustment if its original weights or decision threshold changed."""
    return f"{model_revision()}/{USEFUL_CUTOFF}/" + hashlib.sha256(base.tobytes()).hexdigest()


def pack(base, weights, coefficients):
    """Keep the raw floats and calibration in the same SQLite transaction as the pointer."""
    data = np.asarray(weights, dtype="<f8").tobytes()
    calibration = json.dumps(list(map(float, coefficients)), allow_nan=False)
    version = revision(base)
    digest = hashlib.sha256(data + (version + calibration).encode()).hexdigest()
    return version, data, calibration, digest


def unpack(base, record):
    """Validate the model and its confidence curve before allowing live predictions."""
    require(record and record[1], "Missing local weights.")
    version, data, calibration, digest = record
    require(version == revision(base) and len(data) == base.size * 8, "Model version changed.")
    require(
        hashlib.sha256(data + (version + calibration).encode()).hexdigest() == digest,
        "Model failed integrity check.",
    )
    weights = np.frombuffer(data, dtype="<f8")
    coef = json.loads(calibration)
    require(
        np.isfinite(weights).all()
        and len(coef) == 3
        and np.isfinite(coef).all()
        and coef[1] > 0
        and min(coef[0], coef[0] + coef[2]) >= 0,
        "Unstable calibration.",
    )
    return weights, coef


def load(db, base, run):
    if not run:
        return base, BUNDLED_CONFIDENCE
    return unpack(
        base,
        db.execute(
            """SELECT revision,weights,calibration,digest
        FROM training_runs WHERE id=?""",
            (run,),
        ).fetchone(),
    )


def score(model, app, title, vector):
    weights, calibration = model
    guess, margin = decision(app, title, vector, weights)
    require(margin is None or np.isfinite(margin), "Invalid classifier output.")
    return guess, model_confidence(margin, calibration), margin


def live(db, settings, base, vector, app, title, row_id, sampled, shared_ms=0):
    """Share one vector across models. Shadow output is never shown to the user."""
    active = settings["active"]
    trial = settings["trial"]
    try:
        current = load(db, base, active)
        result = score(current, app, title, vector)
    except (ValueError, TypeError, OverflowError, FloatingPointError):
        db.execute("UPDATE training_state SET previous=NULL")
        rollback(db, "Invalid local model. Restored bundled weights.")
        return *score(load(db, base, None), app, title, vector), None

    if sampled and (trial or active):
        try:
            candidate = load(db, base, trial) if trial else current
            reference = current if trial else load(db, base, settings["previous"])
            # Compare the two heads with the common encoder cost added by the caller.
            start = time.perf_counter()
            old = score(reference, app, title, vector)
            middle = time.perf_counter()
            new = score(candidate, app, title, vector)
            end = time.perf_counter()
        except (ValueError, TypeError, OverflowError, FloatingPointError):
            # A broken comparison must not replace a valid live prediction.
            if trial:
                db.execute("""UPDATE training_state SET trial=NULL, automatic=0,
                    reason='Trial model unavailable. Kept the current model.'""")
            else:
                # Do not pool measurements taken against different baselines.
                db.execute(
                    "UPDATE training_trials SET consumed=1 WHERE run=? AND phase='monitor'", (active,)
                )
                db.execute("""UPDATE training_state SET previous=NULL, automatic=0,
                    reason='Previous model unavailable. Monitoring against bundled weights.'""")
            return *result, active
        db.execute(
            """INSERT OR IGNORE INTO training_trials
            VALUES (?,?,?,?,?,?,?,?,?,0)""",
            (
                row_id,
                trial or active,
                "shadow" if trial else "monitor",
                new[0],
                old[0],
                new[1],
                old[1],
                shared_ms + (end - middle) * 1000,
                shared_ms + (middle - start) * 1000,
            ),
        )
    return *result, active


def experiment(db, classifier, settings):
    """Yield after each encoding so live work always gets the next turn."""
    base = classifier.weights
    groups = split(snapshot(db))
    check_counts(groups)
    vectors = {}
    for name, rows in groups.items():
        eligible = []
        for row in rows:
            if name == "fit" and row.label == "neutral":
                continue
            vector = window_vector(classifier, row.task, row.title)
            if name == "test" or decision(row.app, row.title, vector, base)[1] is not None:
                vectors[row.id] = vector
                eligible.append(row)
            yield
        groups[name] = eligible
    check_counts(groups)
    if len(groups["fit"]) > 256:
        # Deterministic spread over the available days within each class.
        selected = []
        for label in ("useful", "distracting"):
            rows = [r for r in groups["fit"] if r.label == label]
            selected.extend(
                rows[i] for i in np.linspace(0, len(rows) - 1, min(256, len(rows)), dtype=int)
            )
        groups["fit"] = selected
    weights = adjust(
        base,
        np.stack([vectors[r.id] for r in groups["fit"]]),
        [r.label == "useful" for r in groups["fit"]],
    )
    yield
    cal = groups["calibration"]
    outputs = [decision(r.app, r.title, vectors[r.id], weights) for r in cal]
    require(len({guess for guess, _ in outputs}) == 2, "Need both calibration directions.")
    coefficients = calibrate_local(
        np.array([m for _, m in outputs]),
        np.array([guess == r.label for r, (guess, _) in zip(cal, outputs, strict=True)]),
    )
    record = pack(base, weights, coefficients)
    candidate = unpack(base, record)
    active = load(db, base, settings["active"])
    bundled = load(db, base, None)
    rows = groups["test"]
    results = {}
    guesses = {}
    for name, model in (("candidate", candidate), ("active", active), ("bundled", bundled)):
        guesses[name] = [score(model, r.app, r.title, vectors[r.id])[:2] for r in rows]
        results[name] = metrics(rows, guesses[name])
        yield
    scored = [r for r, (_, conf) in zip(rows, guesses["candidate"], strict=True) if conf is not None]
    check_counts({**groups, "test": scored})
    require(
        len({g for g, c in guesses["candidate"] if c is not None}) == 2,
        "Need both test prediction directions.",
    )
    results["replay"] = {name: replay(db, rows, guesses[name]) for name in ("candidate", "active")}
    results["lower_bound"] = lower_bound(rows, guesses["candidate"], guesses["active"])
    results["counts"] = {k: len(v) for k, v in groups.items()}
    new, old = results["candidate"], results["active"]
    blockers = regressions(new, old)
    if results["replay"]["candidate"]["correct"] < results["replay"]["active"]["correct"]:
        blockers.append("worse with saved choices")
    if new["f1"] < old["f1"] + 0.02:
        blockers.append("F1 gain below two points")
    if new["f1"] < results["bundled"]["f1"]:
        blockers.append("below bundled F1")
    if results["lower_bound"] <= 0:
        blockers.append("inconclusive across tasks")
    if not blockers:
        # Never use the public audit to fit or calibrate a personal head.
        correct = [0, 0]
        for example in classifier.audit():
            vector = window_vector(classifier, example["task"], example["title"])
            for i, model in enumerate((candidate, bundled)):
                label = score(model, example["app"], example["title"], vector)[0]
                correct[i] += label == example["expected"]
            yield
        results["synthetic_correct"] = correct
        if correct[0] < correct[1]:
            blockers.append("lower audit accuracy")
    results["blockers"] = blockers
    return groups, record, results, not blockers


def publish(db, settings, experiment_result):
    """Consume the held-out rows even for rejected candidates."""
    groups, record, results, passed = experiment_result
    with db:
        db.execute("BEGIN IMMEDIATE")
        current = state(db)
        require(current == settings, "Reviews or settings changed. Retry evaluation.")
        run = db.execute(
            """INSERT INTO training_runs
            (created,generation,revision,weights,calibration,digest,metrics)
            VALUES (?,?,?,?,?,?,?)""",
            (
                time.time(),
                settings["generation"],
                *(record if passed else (None,) * 4),
                json.dumps(results, allow_nan=False),
            ),
        ).lastrowid
        db.executemany(
            "INSERT INTO run_examples VALUES (?,?,?)",
            ((r.id, run, name) for name, rows in groups.items() for r in rows),
        )
        reason = (
            "Silent trial. Answer fresh samples."
            if passed
            else "Candidate failed: " + ", ".join(results["blockers"]) + "."
        )
        db.execute(
            """UPDATE training_state SET trial=?, requested=0, next_check=?,
            last_generation=generation,reason=?""",
            (run if passed else None, time.time() + WEEK, reason),
        )


def check_trial(db, settings, base):
    """Review a fresh batch after seven days, or monitor an already active model."""
    # Before activation compare against the current head. Afterward compare
    # against the previous one so a regression can trigger rollback.
    trial = settings["trial"]
    run = trial or settings["active"]
    if trial:
        record = db.execute("SELECT created FROM training_runs WHERE id=?", (trial,)).fetchone()
        if not record or time.time() - record[0] < WEEK:
            return
    phase = "shadow" if trial else "monitor"
    entries = db.execute(
        """SELECT t.activity_id,t.candidate,t.baseline,t.candidate_conf,
        t.baseline_conf,t.candidate_ms,t.baseline_ms
        FROM training_trials t JOIN review_samples s USING(activity_id)
        WHERE t.run=? AND t.phase=? AND t.consumed=0 AND s.status='answered'
        ORDER BY t.activity_id""",
        (run, phase),
    ).fetchall()
    if len(entries) < TRIAL_ROWS:
        return
    by_id = {r.id: r for r in snapshot(db) if r.blind and not r.used}
    # Repeated answers to the same question must count as one vote.
    chosen = {}
    for entry in entries:
        if entry[0] in by_id:
            chosen[by_id[entry[0]].key] = entry
    entries = list(chosen.values())
    scored = [by_id[e[0]] for e in entries if e[3] is not None]
    if len(scored) < TRIAL_ROWS:
        return
    rows = [by_id[e[0]] for e in entries]
    # A burst of reviews for one task is poor evidence for a global change.
    labels = [r.label for r in scored]
    if (
        min(labels.count("useful"), labels.count("distracting")) < MIN_PER_CLASS
        or len({normalize(r.task) for r in scored}) < MIN_TASKS
    ):
        with db:
            db.execute(
                "UPDATE training_state SET reason=? WHERE coalesce(trial,active)=?",
                (f"Need {MIN_TASKS} trial tasks and {MIN_PER_CLASS} examples per binary class.", run),
            )
        return
    new = metrics(rows, [(e[1], e[3]) for e in entries])
    old = metrics(rows, [(e[2], e[4]) for e in entries])
    latency = np.percentile([e[5] for e in entries], 95) / max(
        1e-9, np.percentile([e[6] for e in entries], 95)
    )
    blockers = regressions(new, old)
    if latency > 1.1:
        blockers.append("prediction latency increased over 10%")
    passed = not blockers
    with db:
        db.execute("BEGIN IMMEDIATE")
        if state(db) != settings:
            return
        report = json.loads(
            db.execute("SELECT metrics FROM training_runs WHERE id=?", (run,)).fetchone()[0]
        )
        report[phase] = dict(
            candidate=new, baseline=old, latency_ratio=float(latency), blockers=blockers
        )
        db.execute("UPDATE training_runs SET metrics=? WHERE id=?", (json.dumps(report), run))
        if trial and passed and not settings["automatic"]:
            db.execute("UPDATE training_state SET reason='Trial passed. Use auto on to activate.'")
            return
        db.executemany(
            "UPDATE training_trials SET consumed=1 WHERE activity_id=?", ((r.id,) for r in rows)
        )
        db.executemany(
            "INSERT OR IGNORE INTO run_examples VALUES (?,?,?)", ((r.id, run, phase) for r in rows)
        )
        if not passed:
            if trial:
                db.execute(
                    "UPDATE training_state SET trial=NULL, reason=?",
                    ("Trial failed: " + ", ".join(blockers),),
                )
            else:
                rollback(db, "Monitoring detected a regression. Reverted.")
        elif trial:
            load(db, base, trial)
            db.execute(
                """UPDATE training_state SET previous=active,active=trial,trial=NULL,
                reason='Personal model activated',next_check=?""",
                (time.time() + WEEK,),
            )
