"""Phenology labels, resume positions, and per-labeler CSV exports."""

import csv
import hashlib
import json
import os
import re
from tempfile import NamedTemporaryFile
from threading import Lock

from dataset_files import images_in_station, station_folders

from .review_store import timestamp

QUALITIES = ("bad", "irrelevant", "good", "unsure")
# A stage cannot be observed when the field is hidden or out of frame, so these may omit it.
STAGELESS_QUALITIES = {"bad", "irrelevant"}
MAGNIFICATIONS = ("1X", "10X")
GALLERY_SIZE = 8
CSV_COLUMNS = ("image_id", "path", "station", "quality", "magnification", "stages", "labeled_at")


def image_id(relative):
    """Return a stable dataset-scoped identifier for a path relative to the dataset root."""
    return hashlib.sha256(relative.encode("utf-8")).hexdigest()[:32]


def validate_label(payload):
    """Return (image_id, quality, magnification, stages) or raise ValueError."""
    identifier = payload.get("image_id")
    quality = payload.get("quality")
    magnification = payload.get("magnification")
    stages = payload.get("stages")
    if not isinstance(identifier, str) or not identifier:
        raise ValueError("Expected an image ID")
    if quality not in QUALITIES:
        raise ValueError("Quality must be bad, irrelevant, good, or unsure")
    if magnification not in MAGNIFICATIONS:
        raise ValueError("Magnification must be 1X or 10X")
    if not isinstance(stages, list) or any(type(stage) is not int or not 1 <= stage <= 7 for stage in stages):
        raise ValueError("Stages must be integers from 1 to 7")
    if not stages:
        if quality not in STAGELESS_QUALITIES:
            raise ValueError("Choose one stage or two consecutive stages")
    elif len(stages) > 2 or (len(stages) == 2 and stages[1] - stages[0] != 1):
        raise ValueError("Choose one stage or two consecutive stages in ascending order")
    return identifier, quality, magnification, stages


class Labeling:
    def __init__(self, store, viewer, leases):
        self.store = store
        self.viewer = viewer
        self.leases = leases
        self.directory = store.directory / "labels"
        self.directory.mkdir(mode=0o700, exist_ok=True)
        self.lock = Lock()
        self.names = None
        self.stations = {}
        self.csv_locks = {}

    # Dataset order. Folder scans can be slow on the network share, so they run without
    # holding the database transaction or self.lock; only the cached results are swapped in.

    def station_names(self, refresh=False):
        with self.lock:
            names = self.names
        if refresh or names is None:
            self.viewer.check_storage()
            names = [station.relative_to(self.viewer.root).as_posix()
                     for station in station_folders(self.viewer.root)]
            with self.lock:
                self.names = names
        return names

    def images(self, station, refresh=False):
        """Return the station's images as an ordered list of (image_id, relative path)."""
        with self.lock:
            entries = self.stations.get(station)
        if refresh or entries is None:
            if station not in self.station_names():
                raise ValueError("Unknown station")
            folder = self.viewer.selected_folder(station)
            relatives = sorted(path.relative_to(self.viewer.root).as_posix()
                               for path in images_in_station(folder))
            entries = [(image_id(relative), relative) for relative in relatives]
            with self.lock:
                self.stations[station] = entries
        return entries

    def prepare_open(self, user, station):
        """Rescan the folders an open request needs, before its write transaction starts."""
        self.station_names(refresh=True)
        if station is None:
            with self.store.transaction(write=False) as db:
                bookmark = db.execute("SELECT station FROM bookmarks WHERE user_id=?", (user["id"],)).fetchone()
            station = bookmark["station"] if bookmark else None
        if isinstance(station, str) and station in self.station_names():
            self.images(station, refresh=True)

    def locate(self, station, identifier):
        for index, (candidate, relative) in enumerate(self.images(station)):
            if candidate == identifier:
                return index, relative
        raise ValueError("Image is no longer in this station. Open the station again.")

    # Work responses

    def label(self, db, user, identifier):
        row = db.execute("SELECT quality, magnification, stages FROM labels WHERE user_id=? AND image_id=?",
                         (user["id"], identifier)).fetchone()
        if row is None:
            return None
        return {"quality": row["quality"], "magnification": row["magnification"],
                "stages": json.loads(row["stages"])}

    def work(self, db, user, station, index):
        entries = self.images(station) if station else []
        images = []
        for position, (identifier, relative) in enumerate(entries[index:index + GALLERY_SIZE], index + 1):
            images.append({"image_id": identifier, "path": relative,
                           "preview_url": "/api/labeling/preview?id=" + identifier,
                           "position": position, "label": self.label(db, user, identifier)})
        current = images[0] if images else None
        if station:
            identifier = current["image_id"] if current else None
            db.execute("INSERT OR REPLACE INTO bookmarks VALUES (?, ?, ?)", (user["id"], station, identifier))
        return {
            "station": station,
            "position": current["position"] if current else len(entries),
            "total": len(entries),
            "image": {key: current[key] for key in ("image_id", "path", "preview_url")} if current else None,
            "label": current["label"] if current else None,
            "images": images,
        }

    def open(self, db, user, token, station):
        """Resume the bookmark or open a station at the reviewer's first unlabeled image."""
        bookmark = db.execute("SELECT station, image_id FROM bookmarks WHERE user_id=?", (user["id"],)).fetchone()
        stations = self.station_names()
        unselected = {"stations": stations, "station": None, "position": 0, "total": 0,
                      "image": None, "label": None, "images": []}
        if station is None:
            if bookmark is None or bookmark["station"] not in stations:
                return unselected
            station = bookmark["station"]
            if self.leases.enabled(user):
                try:
                    self.leases.claim(db, user, token, station)
                except ValueError:
                    # Another session holds the station; let the reviewer choose again.
                    return unselected
        elif not isinstance(station, str) or station not in stations:
            raise ValueError("Choose a station from the list")
        elif self.leases.enabled(user):
            self.leases.claim(db, user, token, station)
        entries = self.images(station)
        index = None
        if bookmark and bookmark["station"] == station and bookmark["image_id"] is not None:
            index = next((i for i, (identifier, _) in enumerate(entries)
                          if identifier == bookmark["image_id"]), None)
        if index is None:
            # Also covers a finished station, so images added to it later are offered.
            labeled = {row["image_id"] for row in db.execute(
                "SELECT image_id FROM labels WHERE user_id=? AND station=?", (user["id"], station))}
            index = next((i for i, (identifier, _) in enumerate(entries) if identifier not in labeled),
                         len(entries))
        return {"stations": stations, **self.work(db, user, station, index)}

    def save(self, db, user, token, payload):
        """Store the label and advance the bookmark in the caller's transaction."""
        identifier, quality, magnification, stages = validate_label(payload)
        bookmark = db.execute("SELECT station, image_id FROM bookmarks WHERE user_id=?", (user["id"],)).fetchone()
        if bookmark is None or bookmark["image_id"] is None:
            raise ValueError("This image is no longer in your current gallery. Open the station again.")
        station = bookmark["station"]
        self.leases.require(db, user, token, station)
        first_index, _ = self.locate(station, bookmark["image_id"])
        entries = self.images(station)
        gallery = dict(entries[first_index:first_index + GALLERY_SIZE])
        if identifier not in gallery:
            raise ValueError("This image is no longer in your current gallery. Open the station again.")
        relative = gallery[identifier]
        if not (self.viewer.root / relative).is_file():
            raise ValueError("This image was moved or removed. Open the station again.")
        db.execute("""INSERT INTO labels VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(user_id, image_id) DO UPDATE SET station=excluded.station, path=excluded.path,
            quality=excluded.quality, magnification=excluded.magnification, stages=excluded.stages,
            labeled_at=excluded.labeled_at""",
            (user["id"], identifier, station, relative, quality, magnification, json.dumps(stages), timestamp()))
        # Saving ahead must preserve the first unfinished image as the resume point.
        if identifier == bookmark["image_id"]:
            first_index += 1
            while first_index < len(entries) and self.label(db, user, entries[first_index][0]) is not None:
                first_index += 1
        return self.work(db, user, station, first_index)

    def preview_path(self, db, user, token, identifier):
        bookmark = db.execute("SELECT station FROM bookmarks WHERE user_id=?", (user["id"],)).fetchone()
        if bookmark is None:
            raise ValueError("Open a station first")
        self.leases.require(db, user, token, bookmark["station"])
        _, relative = self.locate(bookmark["station"], identifier)
        return relative

    # Accounts and exports

    @staticmethod
    def reviewers(db):
        rows = db.execute("""SELECT username, display_name FROM users
            WHERE role='labeler' AND enabled=1 ORDER BY display_name, username""")
        return [{"username": row["username"], "display_name": row["display_name"] or row["username"]}
                for row in rows]

    @staticmethod
    def summary(db):
        total = db.execute("SELECT COUNT(*) FROM users WHERE enabled=1").fetchone()[0]
        rows = db.execute("""SELECT users.id, username, display_name, COUNT(labels.image_id) AS labeled_count
            FROM users LEFT JOIN labels ON labels.user_id = users.id
            WHERE role='labeler' GROUP BY users.id ORDER BY display_name, username""")
        return {"total_users": total, "reviewers": [
            {"id": row["id"], "username": row["username"],
             "display_name": row["display_name"] or row["username"], "labeled_count": row["labeled_count"]}
            for row in rows]}

    def create_labeler(self, username, display_name, password):
        if not isinstance(display_name, str):
            raise ValueError("Expected a display name")
        display_name = display_name.strip()
        if len(display_name) > 80 or re.search(r"[\x00-\x1f\x7f]", display_name):
            raise ValueError("Use a display name of at most 80 printable characters")
        self.store.create_user(username, "labeler", password, display_name)

    def csv_path(self, user_id):
        return self.directory / f"{int(user_id)}.csv"

    def write_csv(self, user_id):
        """Rewrite the labeler's CSV from SQLite. Safe to retry after any failure."""
        with self.lock:
            user_lock = self.csv_locks.setdefault(int(user_id), Lock())
        # One writer per labeler, so an older snapshot can never replace a newer file.
        with user_lock:
            self._write_csv(user_id)

    def _write_csv(self, user_id):
        with self.store.transaction(write=False) as db:
            rows = db.execute("""SELECT image_id, path, station, quality, magnification, stages, labeled_at
                FROM labels WHERE user_id=? ORDER BY station, path""", (user_id,)).fetchall()
        with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=self.directory,
                                suffix=".csv", delete=False) as stream:
            temporary = stream.name
            try:
                writer = csv.writer(stream)
                writer.writerow(CSV_COLUMNS)
                for row in rows:
                    stages = ";".join(str(stage) for stage in json.loads(row["stages"]))
                    writer.writerow([row["image_id"], row["path"], row["station"], row["quality"],
                                     row["magnification"], stages, row["labeled_at"]])
                stream.flush()
                os.fsync(stream.fileno())
                stream.close()
                os.replace(temporary, self.csv_path(user_id))
            finally:
                stream.close()
                if os.path.exists(temporary):
                    os.unlink(temporary)

    def export(self, user_id):
        with self.store.transaction(write=False) as db:
            row = db.execute("SELECT username FROM users WHERE id=? AND role='labeler'", (user_id,)).fetchone()
        if row is None:
            raise ValueError("Unknown labeling account")
        self.write_csv(user_id)
        return row["username"], self.csv_path(user_id).read_bytes()
