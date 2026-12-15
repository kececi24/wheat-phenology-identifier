"""Expiring station ownership shared by all browser sessions."""
import time


class StationLeases:
    def __init__(self, seconds):
        self.seconds = seconds

    def enabled(self, user):
        return bool(self.seconds and user["role"] in {"reviewer", "labeler"})

    def claim(self, db, user, token, station):
        now = int(time.time())
        db.execute("DELETE FROM station_leases WHERE expires <= ?", (now,))
        current = db.execute("SELECT session FROM station_leases WHERE station = ?", (station,)).fetchone()
        if current and current["session"] != token:
            raise ValueError("Another review session has this station. Choose another station or try again later.")
        self.release(db, token)
        db.execute("INSERT INTO station_leases VALUES (?, ?, ?, ?)",
                   (station, token, user["id"], now + self.seconds))

    def require(self, db, user, token, station):
        if self.enabled(user):
            row = db.execute("SELECT 1 FROM station_leases WHERE station=? AND session=? AND expires>?",
                             (station, token, int(time.time()))).fetchone()
            if row is None:
                raise ValueError("Station lease expired or belongs to another reviewer. Load the folder again.")

    def renew(self, db, user, token, station):
        self.require(db, user, token, station)
        db.execute("UPDATE station_leases SET expires=? WHERE station=? AND session=?",
                   (int(time.time()) + self.seconds, station, token))

    @staticmethod
    def release(db, token):
        db.execute("DELETE FROM station_leases WHERE session = ?", (token,))
