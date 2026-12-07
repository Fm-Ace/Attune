import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from database_migration import migrate_database


class MigrationTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.old = self.root / "focuscoach.db"
        self.new = self.root / "attune.db"

    def test_no_legacy_database(self):
        migrate_database(self.new)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_existing_destination_takes_precedence(self):
        self.old.write_bytes(b"leave legacy file alone")
        self.new.write_bytes(b"leave existing file alone")
        migrate_database(self.new)
        self.assertEqual(self.new.read_bytes(), b"leave existing file alone")
        self.assertEqual(self.old.read_bytes(), b"leave legacy file alone")

    def test_migration_includes_committed_wal_records_and_keeps_source(self):
        with closing(sqlite3.connect(self.old)) as old:
            old.execute("PRAGMA journal_mode=WAL")
            old.execute("PRAGMA wal_autocheckpoint=0")  # Leave the committed row in the WAL
            old.execute("CREATE TABLE activity_log (id INTEGER PRIMARY KEY, title TEXT)")
            old.execute("INSERT INTO activity_log VALUES (7, 'Synthetic')")
            old.commit()
            source_files = [self.old, self.root / "focuscoach.db-wal"]
            before = [path.read_bytes() for path in source_files]  # Verify that neither source file changes
            migrate_database(self.new)
            self.assertEqual([path.read_bytes() for path in source_files], before)

        with closing(sqlite3.connect(self.new)) as new:
            self.assertEqual(new.execute("SELECT * FROM activity_log").fetchall(), [(7, "Synthetic")])
            new.execute("DELETE FROM activity_log")
            new.commit()  # A later migration must not restore data removed from the new database
            migrate_database(self.new)
            self.assertEqual(new.execute("SELECT * FROM activity_log").fetchall(), [])

        with closing(sqlite3.connect(self.old)) as old:
            self.assertEqual(old.execute("SELECT * FROM activity_log").fetchall(), [(7, "Synthetic")])

    def test_failed_backup_leaves_no_destination(self):
        self.old.write_bytes(b"invalid database")
        with self.assertRaises(sqlite3.DatabaseError):
            migrate_database(self.new)
        self.assertEqual(list(self.root.iterdir()), [self.old])
        self.assertEqual(self.old.read_bytes(), b"invalid database")
