"""HTTP tests for the labeling backend (issue #7). Needs only Python and Pillow."""

import csv
import io
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from unittest import mock
from urllib.error import HTTPError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PIL import Image  # noqa: E402

from dataset_review.actions import ActionQueue  # noqa: E402
from dataset_review.image_viewer import Viewer, ViewerHandler  # noqa: E402
from dataset_review.labeling import Labeling, image_id  # noqa: E402
from dataset_review.review_store import ReviewStore  # noqa: E402
from dataset_review.settings import Settings  # noqa: E402
from dataset_review.station_leases import StationLeases  # noqa: E402

PASSWORD = "correct horse battery"


def make_dataset(root):
    for station in ("01.01", "02.03"):
        for day in range(1, 4):
            for zoom in ("1X", "10X"):
                path = root / station / "2015" / "K1" / zoom / f"{station}-2015_05_0{day}-{zoom}.jpeg"
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (32, 24), (40 * day, 120, 60)).save(path)


class Client:
    def __init__(self, base):
        self.base = base
        self.cookie = ""
        self.csrf = ""

    def call(self, path, payload=None):
        headers = {"Host": self.base.split("//")[1]}
        if self.cookie:
            headers["Cookie"] = self.cookie
        data = None
        if payload is not None:
            data = json.dumps(payload).encode()
            headers.update({"Content-Type": "application/json", "Origin": self.base,
                            "X-Viewer-Token": self.csrf})
        try:
            with urlopen(Request(self.base + path, data=data, headers=headers)) as response:
                body, status, kind = response.read(), response.status, response.headers.get_content_type()
                cookie = response.headers.get("Set-Cookie")
        except HTTPError as error:
            body, status, kind, cookie = error.read(), error.code, error.headers.get_content_type(), None
        if cookie:
            self.cookie = cookie.split(";", 1)[0]
        return status, json.loads(body) if kind == "application/json" else body

    def login(self, username):
        status, _ = self.call("/api/login", {"username": username, "password": PASSWORD})
        assert status == 200, status
        self.csrf = self.call("/api/session")[1]["csrf"]

    def logout(self):
        assert self.call("/api/logout", {})[0] == 200
        self.cookie = self.csrf = ""

    def save(self, work, quality="good", magnification="1X", stages=(4,)):
        return self.call("/api/labeling/labels", {"image_id": work["image"]["image_id"], "quality": quality,
                                                  "magnification": magnification, "stages": list(stages)})


class LabelingBackendTest(unittest.TestCase):
    lease_seconds = 0

    def setUp(self):
        # Every test gets its own dataset, accounts, and state directory.
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name) / "data"
        self.state = Path(folder.name) / "state"
        make_dataset(self.root)
        store = ReviewStore(self.state, self.root.resolve())
        store.create_user("admin", "admin", PASSWORD)
        store.create_user("reviewer", "reviewer", PASSWORD)
        store.create_user("ayse", "labeler", PASSWORD, "Ayşe")
        store.create_user("can", "labeler", PASSWORD, "Can")
        self.start()
        self.addCleanup(self.stop)

    def start(self):
        root = self.root.resolve()
        store = ReviewStore(self.state, root)
        server = ThreadingHTTPServer(("127.0.0.1", 0), ViewerHandler)
        server.viewer = Viewer(root)
        server.store = store
        server.queue = ActionQueue(store, root)
        server.settings = Settings(root, self.state, lease_seconds=self.lease_seconds)
        server.leases = StationLeases(self.lease_seconds)
        server.labeling = Labeling(store, server.viewer, server.leases)
        server.audit_jobs = None
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.server = server
        self.base = f"http://127.0.0.1:{server.server_address[1]}"

    def stop(self):
        self.server.shutdown()
        self.server.server_close()

    def client(self, username=None):
        client = Client(self.base)
        if username:
            client.login(username)
        return client

    def database(self):
        connection = sqlite3.connect(self.state / "accounts.sqlite3")
        self.addCleanup(connection.close)
        return connection

    def labeler_id(self, username):
        return self.database().execute("SELECT id FROM users WHERE username=?", (username,)).fetchone()[0]

    def csv_rows(self, username):
        path = self.state / "labels" / f"{self.labeler_id(username)}.csv"
        return list(csv.DictReader(io.StringIO(path.read_text(encoding="utf-8")))) if path.exists() else None


class AccountsAndResumeTest(LabelingBackendTest):
    def test_picker_lists_only_active_labelers(self):
        status, body = self.client().call("/api/labeling/reviewers")
        self.assertEqual(status, 200)
        self.assertEqual(body["reviewers"], [{"username": "ayse", "display_name": "Ayşe"},
                                             {"username": "can", "display_name": "Can"}])

    def test_two_labelers_on_one_computer_keep_separate_labels_and_positions(self):
        browser = self.client("ayse")
        work = browser.call("/api/labeling/open", {"station": "01.01"})[1]
        for _ in range(2):
            status, work = browser.save(work)
            self.assertEqual(status, 200)
        browser.logout()

        browser.login("can")
        status, work = browser.call("/api/labeling/open", {"station": None})
        self.assertIsNone(work["image"])
        work = browser.call("/api/labeling/open", {"station": "01.01"})[1]
        self.assertEqual(work["position"], 1)
        self.assertEqual(browser.save(work, quality="bad", stages=())[0], 200)
        browser.logout()

        self.stop()
        self.start()  # identities and bookmarks survive a restart
        browser = self.client("ayse")
        work = browser.call("/api/labeling/open", {"station": None})[1]
        self.assertEqual((work["station"], work["position"], work["total"]), ("01.01", 3, 6))
        browser.logout()
        browser.login("can")
        self.assertEqual(browser.call("/api/labeling/open", {"station": None})[1]["position"], 2)
        self.assertEqual(len(self.csv_rows("ayse")), 2)
        self.assertEqual([row["quality"] for row in self.csv_rows("can")], ["bad"])

    def test_admin_creates_labeler_and_sees_counts(self):
        admin = self.client("admin")
        status, _ = admin.call("/api/labeling/admin/reviewers",
                               {"username": "deniz", "display_name": "Deniz", "password": PASSWORD})
        self.assertEqual(status, 200)
        status, body = admin.call("/api/labeling/admin/reviewers",
                                  {"username": "deniz", "display_name": "Deniz", "password": PASSWORD})
        self.assertEqual(status, 409)
        status, summary = admin.call("/api/labeling/admin/reviewers")
        self.assertEqual(summary["total_users"], 5)
        self.server.store.update_user("reviewer", "disable")
        self.assertEqual(admin.call("/api/labeling/admin/reviewers")[1]["total_users"], 4)
        self.assertIn({"id": self.labeler_id("deniz"), "username": "deniz", "display_name": "Deniz",
                       "labeled_count": 0}, summary["reviewers"])
        status, body = admin.call(f"/api/labeling/admin/csv?user_id={self.labeler_id('deniz')}")
        self.assertEqual((status, body.decode().splitlines()[0]),
                         (200, "image_id,path,station,quality,magnification,stages,labeled_at"))


class SaveValidationTest(LabelingBackendTest):
    def test_stage_rules_and_invalid_saves_leave_progress_and_csv_intact(self):
        browser = self.client("ayse")
        work = browser.call("/api/labeling/open", {"station": "02.03"})[1]
        status, work = browser.save(work, stages=(4, 5))
        self.assertEqual(status, 200)
        before = (self.state / "labels" / f"{self.labeler_id('ayse')}.csv").read_bytes()
        for quality, stages in [("good", (4, 7)), ("good", ()), ("good", (3, 4, 5)), ("unsure", ()),
                                ("good", (5, 4)), ("good", (0,)), ("perfect", (2,))]:
            status, body = browser.save(work, quality=quality, stages=stages)
            self.assertEqual(status, 409, (quality, stages))
            self.assertIn("error", body)
        status, again = browser.call("/api/labeling/open", {"station": None})
        self.assertEqual(again["image"]["image_id"], work["image"]["image_id"])
        self.assertEqual((self.state / "labels" / f"{self.labeler_id('ayse')}.csv").read_bytes(), before)
        for quality in ("bad", "irrelevant"):
            status, work = browser.save(work, quality=quality, stages=())
            self.assertEqual(status, 200)
        self.assertEqual([row["stages"] for row in self.csv_rows("ayse")], ["4;5", "", ""])

    def test_resave_updates_the_record_and_keeps_the_count(self):
        browser = self.client("can")
        work = browser.call("/api/labeling/open", {"station": "02.03"})[1]
        first = work["image"]["image_id"]
        browser.save(work, stages=(2,))
        # Return to the labeled image, as a resumed bookmark would.
        with self.database() as db:
            db.execute("UPDATE bookmarks SET image_id=? WHERE user_id=?", (first, self.labeler_id("can")))
        work = browser.call("/api/labeling/open", {"station": None})[1]
        self.assertEqual(work["label"], {"quality": "good", "magnification": "1X", "stages": [2]})
        status, _ = browser.save(work, magnification="10X", stages=(2, 3))
        self.assertEqual(status, 200)
        rows = self.csv_rows("can")
        self.assertEqual([(row["image_id"], row["magnification"], row["stages"]) for row in rows],
                         [(first, "10X", "2;3")])
        summary = self.client("admin").call("/api/labeling/admin/reviewers")[1]
        self.assertEqual({r["username"]: r["labeled_count"] for r in summary["reviewers"]}["can"], 1)

    def test_stale_save_is_rejected(self):
        browser = self.client("ayse")
        work = browser.call("/api/labeling/open", {"station": "01.01"})[1]
        self.assertEqual(browser.save(work)[0], 200)
        self.assertEqual(browser.save(work)[0], 409)

    def test_gallery_saves_out_of_order_without_skipping_unfinished_images(self):
        for day in range(4, 6):
            for zoom in ("1X", "10X"):
                path = self.root / "01.01" / "2015" / "K1" / zoom / f"01.01-2015_05_0{day}-{zoom}.jpeg"
                Image.new("RGB", (32, 24)).save(path)

        browser = self.client("ayse")
        status, work = browser.call("/api/labeling/open", {"station": "01.01"})
        self.assertEqual(status, 200)
        self.assertEqual(work["total"], 10)
        self.assertEqual([image["position"] for image in work["images"]], list(range(1, 9)))
        gallery = work["images"]
        outside = image_id("01.01/2015/K1/1X/01.01-2015_05_04-1X.jpeg")
        self.assertEqual(browser.save({"image": {"image_id": outside}})[0], 409)

        status, after = browser.save({"image": gallery[2]}, stages=(3, 4))
        self.assertEqual(status, 200)
        self.assertEqual(after["image"], work["image"])
        self.assertEqual(after["images"][2]["label"]["stages"], [3, 4])
        resumed = browser.call("/api/labeling/open", {"station": None})[1]
        self.assertEqual(resumed["image"], work["image"])
        for expected_position in (2, 4):
            status, resumed = browser.save(resumed)
            self.assertEqual(status, 200)
            self.assertEqual(resumed["position"], expected_position)
        self.assertEqual(len(resumed["images"]), 7)
        self.assertEqual({row["image_id"] for row in self.csv_rows("ayse")},
                         {image["image_id"] for image in gallery[:3]})

    def test_guide_examples_load_without_a_dataset_session(self):
        browser = self.client()
        for stage in range(1, 8):
            status, body = browser.call(f"/labeling/examples/{stage}.jpg")
            self.assertEqual((status, body[:2]), (200, b"\xff\xd8"))
        self.assertNotEqual(browser.call("/labeling/examples/8.jpg")[0], 200)

    def test_failed_csv_refresh_is_retried(self):
        browser = self.client("can")
        work = browser.call("/api/labeling/open", {"station": "01.01"})[1]
        with mock.patch.object(Labeling, "write_csv", side_effect=OSError("disk full")):
            status, body = browser.save(work, stages=(6,))
        self.assertEqual((status, body["csv_pending"]), (200, True))
        status, csv_body = self.client("admin").call(f"/api/labeling/admin/csv?user_id={self.labeler_id('can')}")
        self.assertEqual(status, 200)
        self.assertIn(work["image"]["image_id"], csv_body.decode())

    def test_image_ids_are_stable_and_previews_work(self):
        browser = self.client("ayse")
        work = browser.call("/api/labeling/open", {"station": "01.01"})[1]
        self.assertEqual(work["image"]["image_id"], image_id(work["image"]["path"]))
        status, body = browser.call(work["image"]["preview_url"])
        self.assertEqual((status, body[:2]), (200, b"\xff\xd8"))


class ReviewFixesTest(LabelingBackendTest):
    def test_station_scan_does_not_hold_the_database_lock(self):
        held = []
        real = __import__("dataset_review.labeling", fromlist=["images_in_station"]).images_in_station

        def scan(folder):
            # Another user's write must be able to start while the folder is being scanned.
            connection = sqlite3.connect(self.state / "accounts.sqlite3", timeout=0.2)
            try:
                connection.execute("BEGIN IMMEDIATE")
                connection.rollback()
            except sqlite3.OperationalError:
                held.append(folder)
            finally:
                connection.close()
            return real(folder)

        browser = self.client("ayse")
        with mock.patch("dataset_review.labeling.images_in_station", side_effect=scan) as patched:
            status, _ = browser.call("/api/labeling/open", {"station": "01.01"})
        self.assertEqual(status, 200)
        self.assertTrue(patched.called)
        self.assertEqual(held, [])

    def test_finished_station_offers_images_added_later(self):
        browser = self.client("can")
        work = browser.call("/api/labeling/open", {"station": "01.01"})[1]
        while work["image"]:
            work = browser.save(work)[1]
        self.assertEqual(browser.call("/api/labeling/open", {"station": "01.01"})[1]["image"], None)
        added = self.root / "01.01" / "2015" / "K1" / "1X" / "01.01-2015_05_09-1X.jpeg"
        Image.new("RGB", (32, 24)).save(added)
        work = browser.call("/api/labeling/open", {"station": "01.01"})[1]
        self.assertEqual(work["image"]["path"], added.relative_to(self.root).as_posix())

    def test_saving_a_moved_image_is_rejected(self):
        browser = self.client("ayse")
        work = browser.call("/api/labeling/open", {"station": "02.03"})[1]
        (self.root / work["image"]["path"]).unlink()
        status, body = browser.save(work)
        self.assertEqual(status, 409)
        self.assertIn("moved", body["error"])
        self.assertIsNone(self.csv_rows("ayse"))

    def test_csv_writes_for_one_labeler_do_not_overlap(self):
        labeling, active, overlaps = self.server.labeling, [], []
        real = Labeling._write_csv

        def slow(this, user_id):
            if active:
                overlaps.append(user_id)
            active.append(user_id)
            try:
                threading.Event().wait(0.05)
                real(this, user_id)
            finally:
                active.pop()

        with mock.patch.object(Labeling, "_write_csv", slow):
            threads = [threading.Thread(target=labeling.write_csv, args=(self.labeler_id("ayse"),))
                       for _ in range(4)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
        self.assertEqual(overlaps, [])


class AccessTest(LabelingBackendTest):
    def test_labeler_cannot_read_csv_list_images_or_move(self):
        browser = self.client("ayse")
        work = browser.call("/api/labeling/open", {"station": "01.01"})[1]
        for path in (f"/api/labeling/admin/csv?user_id={self.labeler_id('can')}", "/api/labeling/admin/reviewers",
                     "/api/images?folder=01.01", "/api/stations", "/api/actions"):
            self.assertEqual(browser.call(path)[0], 403, path)
        for path, payload in [("/api/move", {"id": work["image"]["image_id"], "action": "bad"}),
                              ("/api/labeling/admin/reviewers",
                               {"username": "x", "display_name": "x", "password": PASSWORD})]:
            self.assertEqual(browser.call(path, payload)[0], 403, path)
        files = sorted(p.relative_to(self.root).as_posix() for p in self.root.rglob("*") if p.is_file())
        self.assertEqual(len(files), 12)
        self.assertFalse(any("bad_images" in name for name in files))

    def test_other_roles_cannot_label_and_reviewers_cannot_administer(self):
        reviewer = self.client("reviewer")
        self.assertEqual(reviewer.call("/api/labeling/open", {"station": "01.01"})[0], 403)
        self.assertEqual(reviewer.call("/api/labeling/admin/reviewers")[0], 403)
        self.assertEqual(self.client("admin").call("/api/labeling/open", {"station": "01.01"})[0], 403)
        self.assertEqual(self.client().call("/api/labeling/open", {"station": "01.01"})[0], 401)


class LeaseTest(LabelingBackendTest):
    lease_seconds = 120

    def test_station_leases_apply_to_labelers(self):
        ayse, can = self.client("ayse"), self.client("can")
        self.assertEqual(ayse.call("/api/labeling/open", {"station": "01.01"})[0], 200)
        status, body = can.call("/api/labeling/open", {"station": "01.01"})
        self.assertEqual(status, 409)
        self.assertEqual(can.call("/api/labeling/open", {"station": "02.03"})[0], 200)
        self.assertEqual(ayse.call("/api/station-lease", {"operation": "renew", "folder": "01.01"})[0], 200)
        self.assertEqual(can.call("/api/station-lease", {"operation": "claim", "folder": "01.01"})[0], 409)
        # A resumed bookmark whose station is now held elsewhere asks for a new station.
        can.logout()
        ayse.call("/api/labeling/open", {"station": "02.03"})
        can.login("can")
        status, work = can.call("/api/labeling/open", {"station": None})
        self.assertEqual((status, work["station"], work["image"]), (200, None, None))


if __name__ == "__main__":
    unittest.main()
