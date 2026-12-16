"""Add prediction and review tables to an existing activity database.

The prediction worker and standalone review commands can start in either order.
Create all dependent tables together under the caller's transaction.
"""


def prepare(db):
    """Keep predictions separate so older activity logs still work."""
    if not db.in_transaction:
        db.execute("BEGIN IMMEDIATE")
    db.execute("""
        CREATE TABLE IF NOT EXISTS activity_predictions (
            activity_id INTEGER PRIMARY KEY REFERENCES activity_log(id) ON DELETE CASCADE,
            label TEXT NOT NULL,
            similarity REAL NOT NULL,
            model_revision TEXT NOT NULL
        )
    """)
    db.execute("""
        CREATE TABLE IF NOT EXISTS activity_reviews (
            id INTEGER PRIMARY KEY,
            activity_id INTEGER NOT NULL REFERENCES activity_predictions(activity_id),
            label TEXT NOT NULL CHECK(label IN ('useful','neutral','distracting')),
            reviewed_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        )
    """)
    db.execute("CREATE INDEX IF NOT EXISTS reviews_by_activity ON activity_reviews(activity_id, id)")

    db.execute("""
        CREATE TABLE IF NOT EXISTS prediction_details (
            activity_id INTEGER PRIMARY KEY REFERENCES activity_predictions(activity_id) ON DELETE CASCADE,
            margin REAL,
            model_confidence REAL,
            personal_label TEXT,
            matched_activity_id INTEGER
        )
    """)
    _prepare_training(db)


def _prepare_training(db):
    """Add training state atomically alongside the existing prediction tables."""
    db.execute("""CREATE TABLE IF NOT EXISTS training_state (
        id INTEGER PRIMARY KEY CHECK(id=1), enabled INTEGER DEFAULT 0,
        automatic INTEGER DEFAULT 0, active INTEGER, previous INTEGER, trial INTEGER,
        generation INTEGER DEFAULT 0, last_generation INTEGER DEFAULT 0,
        next_check REAL DEFAULT 0, requested INTEGER DEFAULT 0,
        reason TEXT DEFAULT 'Training is off')""")
    db.execute("INSERT OR IGNORE INTO training_state(id) VALUES (1)")
    db.execute("CREATE INDEX IF NOT EXISTS reviews_by_time ON activity_reviews(reviewed_at)")
    db.execute("""CREATE TABLE IF NOT EXISTS review_samples (
        activity_id INTEGER PRIMARY KEY REFERENCES activity_predictions(activity_id) ON DELETE CASCADE,
        selected_at REAL, probability REAL, status TEXT, answer INTEGER REFERENCES activity_reviews(id)
        ON DELETE SET NULL)""")
    db.execute("CREATE INDEX IF NOT EXISTS pending_samples ON review_samples(status, activity_id)")
    db.execute("""CREATE TABLE IF NOT EXISTS training_runs (
        id INTEGER PRIMARY KEY AUTOINCREMENT, created REAL, generation INTEGER,
        revision TEXT, weights BLOB, calibration TEXT, digest TEXT, metrics TEXT)""")
    db.execute("""CREATE TABLE IF NOT EXISTS run_examples (
        activity_id INTEGER, run INTEGER, split TEXT, PRIMARY KEY(activity_id, run))""")
    db.execute("""CREATE TABLE IF NOT EXISTS training_trials (
        activity_id INTEGER PRIMARY KEY, run INTEGER, phase TEXT, candidate TEXT,
        baseline TEXT, candidate_conf REAL, baseline_conf REAL,
        candidate_ms REAL, baseline_ms REAL, consumed INTEGER DEFAULT 0)""")
    # Review IDs can be reused after undo. Clear provenance before another answer can use it.
    for operation, row in (("INSERT", "NEW"), ("DELETE", "OLD"), ("UPDATE", "OLD")):
        db.execute(f"""CREATE TRIGGER IF NOT EXISTS review_change_{operation}
            AFTER {operation} ON activity_reviews BEGIN
            UPDATE training_state SET generation=generation+1;
            UPDATE review_samples SET status='edited', answer=NULL
                WHERE activity_id={row}.activity_id;
            UPDATE training_state SET active=NULL, previous=NULL, trial=NULL, automatic=0,
                requested=0, reason='Review changed. Reverted to bundled model.'
                WHERE EXISTS (SELECT 1 FROM run_examples WHERE activity_id={row}.activity_id
                AND run IN (active,previous,trial));
            UPDATE training_runs SET weights=NULL, calibration=NULL, digest=NULL
                WHERE id IN (SELECT run FROM run_examples WHERE activity_id={row}.activity_id);
            END""")
