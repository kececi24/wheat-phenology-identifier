"""Local durable queue for image audits."""
from contextlib import closing, contextmanager
import secrets
import sqlite3

from .review_store import timestamp


class AuditJobs:
    def __init__(self, settings):
        if not settings.audit.get("model_url") or not settings.audit.get("model"):
            raise ValueError("Set audit.model_url and audit.model to enable AI audits")
        self.settings = settings
        directory = settings.state / "audit"
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.database = directory / "jobs.sqlite3"
        self.database.touch(mode=0o600, exist_ok=True)
        self.worker_lock = directory / "worker.sqlite3"
        with self.connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS audit_dataset (
                    id INTEGER PRIMARY KEY CHECK(id = 1), root TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY, folder TEXT NOT NULL, mode TEXT NOT NULL, model TEXT NOT NULL,
                    image_limit INTEGER NOT NULL, created_at TEXT NOT NULL, status TEXT NOT NULL,
                    total INTEGER, error TEXT);
                CREATE TABLE IF NOT EXISTS items (
                    job_id TEXT NOT NULL, path TEXT NOT NULL, result TEXT, action TEXT, reason TEXT,
                    sha256 TEXT, PRIMARY KEY(job_id, path));
                CREATE INDEX IF NOT EXISTS audit_unprocessed ON items(job_id, result, path);
                CREATE INDEX IF NOT EXISTS audit_flags ON items(job_id, path) WHERE action IS NOT NULL;
            """)
            db.execute("INSERT OR IGNORE INTO audit_dataset VALUES (1, ?)", (str(settings.root),))
            if db.execute("SELECT root FROM audit_dataset").fetchone()["root"] != str(settings.root):
                raise ValueError("Audit state belongs to a different dataset root. Archive it before cutover.")

    @contextmanager
    def connect(self):
        with closing(sqlite3.connect(self.database, timeout=15)) as db, db:
            db.row_factory = sqlite3.Row
            yield db

    @contextmanager
    def exclusive_worker(self):
        self.worker_lock.touch(mode=0o600, exist_ok=True)
        with closing(sqlite3.connect(self.worker_lock, timeout=0)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            yield

    def create(self, folder, limit, mode):
        from .image_viewer import Viewer
        maximum = self.settings.audit.get("max_images", 300000)
        if type(limit) is not int or not 1 <= limit <= maximum or mode not in {"triage", "all"}:
            raise ValueError(f"Use 1–{maximum} images and mode triage or all")
        selected = Viewer(self.settings.root, self.settings.mount).selected_folder(folder)
        job_id = secrets.token_urlsafe(18)
        with self.connect() as db:
            db.execute("INSERT INTO jobs VALUES (?, ?, ?, ?, ?, ?, 'queued', NULL, NULL)",
                       (job_id, selected.relative_to(self.settings.root).as_posix(), mode,
                        self.settings.audit["model"], limit, timestamp()))
        return self.status(job_id)

    def status(self, job_id):
        with self.connect() as db:
            job = db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
            if job is None:
                raise ValueError("Unknown audit job")
            counts = db.execute("""SELECT COUNT(result), COUNT(action),
                COUNT(CASE WHEN result='uncertain' THEN 1 END) FROM items WHERE job_id=?""",
                                (job_id,)).fetchone()
            return {**dict(job), "processed": counts[0], "flags": counts[1], "uncertain": counts[2]}

    def jobs(self):
        with self.connect() as db:
            return [dict(row) for row in db.execute("SELECT * FROM jobs ORDER BY created_at DESC LIMIT 100")]

    def flags(self, job_id, after="", limit=100):
        if type(limit) is not int or not 1 <= limit <= 200:
            raise ValueError("Flag page size must be between 1 and 200")
        with self.connect() as db:
            return [dict(row) for row in db.execute("""SELECT items.*, jobs.model FROM items
                JOIN jobs ON jobs.id = items.job_id WHERE job_id=? AND action IS NOT NULL AND path>?
                ORDER BY path LIMIT ?""", (job_id, after, limit))]

    def flag(self, job_id, path):
        with self.connect() as db:
            row = db.execute("""SELECT items.*, jobs.model FROM items JOIN jobs ON jobs.id = items.job_id
                WHERE job_id=? AND path=? AND action IS NOT NULL""", (job_id, path)).fetchone()
            if row is None:
                raise ValueError("Unknown audit flag")
            return dict(row)

    def next_job(self):
        with self.connect() as db:
            return db.execute("SELECT * FROM jobs WHERE status IN ('running','queued') ORDER BY created_at LIMIT 1").fetchone()

    def set_status(self, job_id, status, error=None):
        with self.connect() as db:
            db.execute("UPDATE jobs SET status=?, error=? WHERE id=?", (status, error, job_id))

    def resume(self, job_id):
        with self.connect() as db:
            if not db.execute("UPDATE jobs SET status='queued', error=NULL WHERE id=? AND status='paused'",
                              (job_id,)).rowcount:
                raise ValueError("Only a paused audit can be resumed")
        return self.status(job_id)

    def save_manifest(self, job_id, paths):
        with self.connect() as db:
            db.executemany("INSERT INTO items (job_id, path) VALUES (?, ?)", ((job_id, path) for path in paths))
            db.execute("UPDATE jobs SET total=? WHERE id=?", (len(paths), job_id))

    def pending(self, job_id):
        with self.connect() as db:
            return [row["path"] for row in db.execute("""SELECT path FROM items WHERE job_id=?
                AND result IS NULL ORDER BY path LIMIT 128""", (job_id,))]

    def record(self, job_id, path, result, action=None, reason="", digest=None):
        with self.connect() as db:
            db.execute("""UPDATE items SET result=?, action=?, reason=?, sha256=?
                WHERE job_id=? AND path=? AND result IS NULL""",
                       (result, action, reason, digest, job_id, path))
