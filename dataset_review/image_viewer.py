"""Review a remote dataset through a localhost browser and move images in place."""

import argparse
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from getpass import getpass
from http.cookies import CookieError, SimpleCookie
import hmac
import json
import sqlite3
import ssl
from pathlib import Path
import secrets
from threading import BoundedSemaphore, RLock
from urllib.parse import parse_qs, urlsplit
import warnings

from PIL import Image, ImageOps

from dataset_files import (
    QUARANTINE_FOLDERS,
    images_in_station,
    station_folders,
)


from .actions import ActionQueue
from .audit_jobs import AuditJobs
from .labeling import Labeling
from .review_store import ReviewStore, SESSION_SECONDS, token_hash
from .settings import StorageUnavailable, load_settings
from .station_leases import StationLeases


@dataclass
class ReviewImage:
    path: Path
    station: Path
    fingerprint: tuple


def camera_folder(path):
    if path.parent.name in {"1X", "10X"} and path.parent.parent.name in {"K1", "K2"}:
        return path.parent.parent
    return None


class Viewer:
    def __init__(self, root, mount=None):
        self.root = root.resolve()
        self.images = {}
        self.paths = {}
        self.lock = RLock()
        self.mount = mount
        self.io_slots = BoundedSemaphore(8)

    def check_storage(self, *paths):
        if self.mount:
            self.mount.check(self.root, *paths)

    def station_for(self, folder):
        selected = self.selected_folder(folder)
        for station in station_folders(self.root):
            if selected.is_relative_to(station):
                return station.relative_to(self.root).as_posix()
        raise ValueError("Choose one station folder to claim it")

    def selected_folder(self, name):
        folder = (self.root / name).absolute()
        folder.relative_to(self.root)
        self.check_storage(folder)
        if folder.resolve() != folder:
            raise ValueError("Choose a folder without redirected paths")
        folder.relative_to(self.root)
        if not folder.is_dir():
            raise ValueError("Folder does not exist")
        if any(part.lower() in QUARANTINE_FOLDERS for part in folder.relative_to(self.root).parts):
            raise ValueError("Quarantine folders are excluded from review")
        return folder

    def scan(self, name):
        folder = self.selected_folder(name)
        result = []
        with self.lock:
            for station in station_folders(self.root):
                if not (station.is_relative_to(folder) or folder.is_relative_to(station)):
                    continue
                selected = folder if folder.is_relative_to(station) else station
                for path in images_in_station(selected):
                    stat = path.stat()
                    fingerprint = stat.st_size, stat.st_mtime_ns
                    identifier = self.paths.get(path)
                    if identifier and self.images[identifier].fingerprint != fingerprint:
                        del self.images[identifier]
                        identifier = None
                    if identifier is None:
                        identifier = secrets.token_urlsafe(18)
                        self.paths[path] = identifier
                        self.images[identifier] = ReviewImage(path, station, fingerprint)
                    camera = camera_folder(path)
                    result.append({
                        "id": identifier, "name": path.name,
                        "path": path.relative_to(self.root).as_posix(),
                        "magnification": path.parent.name if path.parent.name in {"1X", "10X"} else "",
                        "camera": camera.name if camera and station in camera.parents else "",
                    })
        return result

    def indexed_image(self, identifier):
        image = self.images.get(identifier)
        if image is None:
            raise ValueError("Image was moved or is no longer available. Reload the folder.")
        return image

    def current(self, identifier):
        image = self.indexed_image(identifier)
        self.check_storage(image.path)
        if image.path.resolve() != image.path:
            raise ValueError("Image path is redirected")
        stat = image.path.stat()
        if (stat.st_size, stat.st_mtime_ns) != image.fingerprint:
            raise ValueError("Image changed since the folder was loaded. Reload the folder.")
        return image

    def preview(self, identifier):
        with self.lock:
            image = self.current(identifier)
        data = image.path.read_bytes()
        return render_preview(data), image.path.relative_to(self.root).as_posix()

    def proposal(self, identifier, action):
        with self.lock:
            image = self.current(identifier)
            return image.path, move_destination(image.path, image.station, action), image.fingerprint


def move_destination(path, station, action):
    if action == "bad":
        destination = station / "bad_images" / path.relative_to(station)
    elif action in {"1X", "10X"} and path.parent.name in {"1X", "10X"}:
        destination = path.parent.with_name(action) / path.name
    elif action in {"K1", "K2"}:
        camera = camera_folder(path)
        if camera is None or station not in camera.parents:
            raise ValueError("Image must be inside a K1 or K2 camera folder")
        destination = camera.with_name(action) / path.relative_to(camera)
    else:
        raise ValueError("Invalid move for this image")
    if destination == path:
        raise ValueError("Image is already in the requested folder")
    return destination


def render_preview(data):
    # Supply a missing JPEG EOI marker in memory.
    if data.startswith(bytes.fromhex("ffd8")) and not data.endswith(bytes.fromhex("ffd9")):
        data += bytes.fromhex("ffd9")
    with Image.open(BytesIO(data)) as source:
        frame = ImageOps.exif_transpose(source).convert("RGB")
        frame.thumbnail((1600, 1000))
        output = BytesIO()
        frame.save(output, format="JPEG", quality=90)
    return output.getvalue()


# Labeling accounts may only use these routes; dataset listings, galleries and moves stay closed to them.
LABELER_ROUTES = {"/api/session", "/api/logout", "/api/station-lease", "/api/labeling/open",
                  "/api/labeling/labels", "/api/labeling/preview"}
LABELING_ADMIN_ROUTES = {"/api/labeling/admin/reviewers", "/api/labeling/admin/csv"}

LABELING_ASSETS = {
    "/labeling": ("labeling.html", "text/html; charset=utf-8"),
    "/labeling.mjs": ("labeling.mjs", "text/javascript; charset=utf-8"),
    **{f"/labeling/examples/{stage}.jpg": (f"stage_examples/stage-{stage}.jpg", "image/jpeg")
       for stage in range(1, 8)},
}


class ViewerHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        # Keep terminal output focused on startup and completed moves.
        pass

    def route_allowed(self, user, path):
        if user["role"] == "labeler":
            return path in LABELER_ROUTES
        if path in LABELER_ROUTES - {"/api/session", "/api/logout", "/api/station-lease"}:
            return False
        if path in LABELING_ADMIN_ROUTES:
            return user["role"] == "admin"
        return True

    def prepare_labeling_open(self, token, payload):
        """Scan folders for an authenticated labeler before the write transaction begins."""
        store = self.server.store
        with store.transaction(write=False) as db:
            user = store.session(db, token)
        csrf = self.headers.get("X-Viewer-Token", "")
        if user is None or user["role"] != "labeler" or not hmac.compare_digest(csrf.encode(), user["csrf"].encode()):
            return  # The transaction that follows reports the error.
        try:
            self.server.labeling.prepare_open(user, payload.get("station"))
        except ValueError:
            pass  # An invalid station is reported by the open request itself.

    def send_body(self, status, body, content_type, cookie=None, disposition=None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        if disposition:
            self.send_header("Content-Disposition", disposition)
        if cookie:
            self.send_header("Set-Cookie", cookie)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; script-src 'self' 'unsafe-inline'; "
                         "style-src 'self' 'unsafe-inline'; img-src 'self'; frame-ancestors 'none'")
        try:
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def send_json(self, status, data, cookie=None):
        self.send_body(status, json.dumps(data).encode(), "application/json; charset=utf-8", cookie)

    def local_request(self):
        if self.server.settings.origin:
            return self.headers.get("Host", "").lower() == urlsplit(self.server.settings.origin).netloc.lower()
        try:
            hostname = urlsplit("http://" + self.headers.get("Host", "")).hostname
        except ValueError:
            return False
        return hostname in {"127.0.0.1", "localhost"}

    def session_cookie(self, token, max_age):
        secure = "; Secure" if self.server.settings.origin else ""
        return f"review_session={token}; Path=/; HttpOnly; SameSite=Strict; Max-Age={max_age}{secure}"

    def session_token(self):
        try:
            cookie = SimpleCookie(self.headers.get("Cookie", ""))
        except CookieError:
            return ""
        return cookie["review_session"].value if "review_session" in cookie else ""

    def do_GET(self):
        if not self.local_request():
            self.send_json(403, {"error": "Use localhost or 127.0.0.1"})
            return
        route = urlsplit(self.path)
        query = parse_qs(route.query)
        store = self.server.store
        queue = self.server.queue
        viewer = self.server.viewer
        leases = self.server.leases
        token = self.session_token()
        lease_token = token_hash(token)
        using_slot = False
        try:
            if route.path in LABELING_ASSETS:
                name, content_type = LABELING_ASSETS[route.path]
                self.send_body(200, (Path(__file__).parent / name).read_bytes(), content_type)
                return
            if route.path == "/":
                html = Path(__file__).with_suffix(".html").read_bytes()
                self.send_body(200, html, "text/html; charset=utf-8")
                return
            if route.path == "/api/labeling/reviewers":
                with store.transaction(write=False) as db:
                    self.send_json(200, {"reviewers": self.server.labeling.reviewers(db)})
                return
            if route.path in {"/api/stations", "/api/images", "/image", "/api/labeling/preview"}:
                using_slot = viewer.io_slots.acquire(blocking=False)
                if not using_slot:
                    raise StorageUnavailable("File reads are busy. Try again shortly.")
            preview_action = None
            with store.transaction(write=False) as db:
                user = store.session(db, token)
                if user is None:
                    self.send_json(401, {"error": "Sign in to continue"})
                    return
                if not self.route_allowed(user, route.path):
                    self.send_json(403, {"error": "This account cannot use this page"})
                    return
                if route.path == "/api/labeling/admin/reviewers":
                    self.send_json(200, self.server.labeling.summary(db))
                    return
                if route.path == "/api/session":
                    body = {key: user[key] for key in ("username", "role", "csrf")}
                    body["station_lease_seconds"] = leases.seconds if leases.enabled(user) else 0
                    body["ai_audits"] = bool(user["role"] == "admin" and self.server.audit_jobs)
                    self.send_json(200, body)
                    return
                if route.path == "/api/actions":
                    self.send_json(200, {"actions": queue.list(user)})
                    return
                if route.path == "/image" and "proposal" in query and user["role"] == "admin":
                    _, _, preview_action = queue.find(user, query["proposal"][0])
            if route.path == "/api/labeling/admin/csv":
                user_id = query.get("user_id", [""])[0]
                if not user_id.isdigit():
                    raise ValueError("Expected a user ID")
                username, body = self.server.labeling.export(int(user_id))
                self.send_body(200, body, "text/csv; charset=utf-8",
                               disposition=f'attachment; filename="labels-{username}.csv"')
            elif route.path == "/api/labeling/preview":
                identifier = query.get("id", [""])[0]
                with store.transaction(write=False) as db:
                    relative = self.server.labeling.preview_path(db, user, lease_token, identifier)
                path = viewer.root / relative
                viewer.check_storage(path)
                if path.resolve() != path:
                    raise ValueError("Image path is redirected")
                preview = render_preview(path.read_bytes())
                with store.transaction() as db:
                    store.log_view(user, relative)
                self.send_body(200, preview, "image/jpeg")
            elif route.path == "/api/stations":
                viewer.check_storage()
                self.send_json(200, {"stations": [station.relative_to(viewer.root).as_posix()
                                                   for station in station_folders(viewer.root)]})
            elif route.path == "/api/audits" and user["role"] == "admin" and self.server.audit_jobs:
                job = query.get("job", [""])[0]
                if job:
                    audit = self.server.audit_jobs.status(job)
                    flags = self.server.audit_jobs.flags(job, query.get("after", [""])[0])
                    self.send_json(200, {"audit": audit, "flags": flags})
                else:
                    self.send_json(200, {"jobs": self.server.audit_jobs.jobs()})
            elif route.path == "/api/images":
                folder = query.get("folder", ["."])[0]
                if leases.enabled(user):
                    station = viewer.station_for(folder)
                    with store.transaction(write=False) as db:
                        leases.require(db, user, lease_token, station)
                images = viewer.scan(folder)
                self.send_json(200, {"images": images, "root": str(viewer.root)})
            elif route.path == "/image":
                if preview_action is not None:
                    source = preview_action["source"]
                    if preview_action["status"] != "pending" or not queue.matches(
                        source, preview_action["fingerprint"], preview_action.get("content_sha256")
                    ):
                        raise ValueError("Proposal preview is no longer available")
                    preview = render_preview(queue.path(source).read_bytes())
                else:
                    identifier = query.get("id", [""])[0]
                    if leases.enabled(user):
                        station = viewer.indexed_image(identifier).station.relative_to(viewer.root).as_posix()
                        with store.transaction(write=False) as db:
                            leases.require(db, user, lease_token, station)
                    preview, relative = viewer.preview(identifier)
                    if user["role"] == "reviewer":
                        with store.transaction() as db:
                            if leases.enabled(user):
                                leases.require(db, user, lease_token, station)
                            store.log_view(user, relative)
                self.send_body(200, preview, "image/jpeg")
            else:
                self.send_json(404, {"error": "Unknown endpoint"})
        except StorageUnavailable as error:
            self.send_json(503, {"error": str(error)})
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError,
                Image.DecompressionBombWarning, sqlite3.Error) as error:
            self.send_json(409, {"error": str(error)})
        finally:
            if using_slot:
                viewer.io_slots.release()

    def do_POST(self):
        expected_origin = self.server.settings.origin or ("http://" + self.headers.get("Host", ""))
        if (
            not self.local_request() or self.headers.get("Origin") != expected_origin
            or self.headers.get_content_type() != "application/json"
        ):
            self.send_json(403, {"error": "Invalid viewer request"})
            return
        store = self.server.store
        queue = self.server.queue
        export_user = created = None
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 8192:
                raise ValueError("Invalid request size")
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict):
                raise ValueError("Expected a JSON object")
            if self.path == "/api/login":
                username, password = payload.get("username"), payload.get("password")
                if not isinstance(username, str) or not isinstance(password, str):
                    raise ValueError("Expected username and password")
                token = store.login(username, password)
                if token is None:
                    self.send_json(401, {"error": "Sign-in failed. Check credentials or try again shortly."})
                    return
                self.send_json(200, {}, self.session_cookie(token, SESSION_SECONDS))
                return
            token = self.session_token()
            if self.path == "/api/labeling/open":
                self.prepare_labeling_open(token, payload)
            with store.transaction() as db:
                user = store.session(db, token)
                if user is None:
                    self.send_json(401, {"error": "Sign in to continue"})
                    return
                csrf = self.headers.get("X-Viewer-Token", "")
                if not hmac.compare_digest(csrf.encode(), user["csrf"].encode()):
                    self.send_json(403, {"error": "Invalid session token"})
                    return
                if not self.route_allowed(user, self.path):
                    self.send_json(403, {"error": "This account cannot use this action"})
                    return
                if self.path == "/api/labeling/open":
                    result = self.server.labeling.open(db, user, token_hash(token), payload.get("station"))
                elif self.path == "/api/labeling/labels":
                    result = self.server.labeling.save(db, user, token_hash(token), payload)
                    export_user = user["id"]
                elif self.path == "/api/labeling/admin/reviewers":
                    created = (payload.get("username"), payload.get("display_name", ""), payload.get("password"))
                elif self.path == "/api/logout":
                    self.server.leases.release(db, token_hash(token))
                    store.logout(db, token)
                    result = {}
                elif self.path == "/api/station-lease":
                    leases = self.server.leases
                    operation = payload.get("operation")
                    if not leases.enabled(user):
                        raise ValueError("Station leases only apply to reviewers")
                    if user["role"] == "labeler" and operation == "claim":
                        raise ValueError("Open a station on the labeling page to claim it")
                    if operation == "release":
                        leases.release(db, token_hash(token))
                        result = {}
                    else:
                        folder = payload.get("folder")
                        if not isinstance(folder, str) or operation not in ("claim", "renew"):
                            raise ValueError("Expected a station folder and lease operation")
                        station = self.server.viewer.station_for(folder)
                        if operation == "claim":
                            leases.claim(db, user, token_hash(token), station)
                        else:
                            leases.renew(db, user, token_hash(token), station)
                        result = {"station": station}
                elif self.path == "/api/audit-proposal":
                    if user["role"] != "admin" or not self.server.audit_jobs:
                        self.send_json(403, {"error": "Only admins can queue AI flags"})
                        return
                    job_id, relative = payload.get("job"), payload.get("path")
                    if not isinstance(job_id, str) or not isinstance(relative, str):
                        raise ValueError("Expected an audit job ID and image path")
                    flag = self.server.audit_jobs.flag(job_id, relative)
                    path = queue.path(relative)
                    viewer = self.server.viewer
                    station = viewer.station_for(path.parent.relative_to(viewer.root).as_posix())
                    destination = move_destination(path, viewer.root / station, flag["action"])
                    stat = path.stat()
                    result = queue.propose(user, path, destination, (stat.st_size, stat.st_mtime_ns), audit=flag)
                elif self.path in {"/api/move", "/api/decision", "/api/undo"}:
                    identifier = payload.get("id")
                    if not isinstance(identifier, str):
                        raise ValueError("Expected action or image ID")
                    if self.path == "/api/move":
                        action = payload.get("action")
                        if not isinstance(action, str):
                            raise ValueError("Expected move action")
                        with self.server.viewer.lock:
                            if self.server.leases.enabled(user):
                                station = self.server.viewer.indexed_image(identifier).station
                                self.server.leases.require(
                                    db, user, token_hash(token),
                                    station.relative_to(self.server.viewer.root).as_posix(),
                                )
                            proposal = self.server.viewer.proposal(identifier, action)
                            if user["role"] == "admin":
                                queue.recover()
                            result = queue.propose(user, *proposal)
                    elif self.path == "/api/undo":
                        if user["role"] == "admin":
                            queue.recover()
                        result = queue.undo(user, identifier)
                    else:
                        decision = payload.get("decision")
                        if not isinstance(decision, str):
                            raise ValueError("Expected a proposal decision")
                        if decision in ("apply", "reject") and user["role"] != "admin":
                            self.send_json(403, {"error": "Only admins can apply or reject proposals"})
                            return
                        if decision == "apply":
                            queue.recover()
                        result = queue.decide(user, identifier, decision)
                else:
                    self.send_json(404, {"error": "Unknown endpoint"})
                    return
            if created:
                # Password hashing is slow, so create the account outside the session transaction.
                self.server.labeling.create_labeler(*created)
                result = {}
            if export_user is not None:
                # The label and bookmark are committed; a failed refresh is redone on the next save or download.
                try:
                    self.server.labeling.write_csv(export_user)
                except (OSError, sqlite3.Error):
                    result["csv_pending"] = True
            cookie = self.session_cookie("", 0) if self.path == "/api/logout" else None
            self.send_json(200, result, cookie)
        except StorageUnavailable as error:
            self.send_json(503, {"error": str(error)})
        except (OSError, ValueError, sqlite3.Error) as error:
            self.send_json(409, {"error": str(error)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, help="Station folder or dataset root on this machine")
    parser.add_argument("--config", type=Path, help="TOML deployment configuration")
    parser.add_argument("--port", type=int)
    parser.add_argument("--state-dir", type=Path, help="Private directory for accounts, actions and views")
    accounts = parser.add_mutually_exclusive_group()
    accounts.add_argument("--create-admin", metavar="USERNAME")
    accounts.add_argument("--create-reviewer", metavar="USERNAME")
    accounts.add_argument("--create-labeler", metavar="USERNAME", help="Label-only account for /labeling")
    accounts.add_argument("--disable-user", metavar="USERNAME")
    accounts.add_argument("--reset-password", metavar="USERNAME")
    accounts.add_argument("--migrate-state-from", type=Path, metavar="OLD_ROOT")
    args = parser.parse_args()
    try:
        settings = load_settings(args.config, args.folder, args.state_dir, args.port)
        root, state = settings.root, settings.state
        if any(part.lower() in QUARANTINE_FOLDERS for part in root.parts):
            raise ValueError("Choose a station folder or dataset root outside quarantine")
        previous = args.migrate_state_from.resolve() if args.migrate_state_from else None
        store = ReviewStore(state, root, migrate_from=previous)
        if previous:
            print(f"Migrated review state from {previous} to {root}")
            return
        if args.create_admin or args.create_reviewer or args.create_labeler or args.reset_password:
            password = getpass("Password: ")
            if password != getpass("Confirm password: "):
                raise ValueError("Passwords do not match")
            if args.reset_password:
                store.update_user(args.reset_password, "reset", password)
            elif args.create_labeler:
                store.create_user(args.create_labeler, "labeler", password)
            else:
                store.create_user(args.create_admin or args.create_reviewer,
                                  "admin" if args.create_admin else "reviewer", password)
            return
        if args.disable_user:
            store.update_user(args.disable_user, "disable")
            return
        queue = ActionQueue(store, root, mount=settings.mount)
        with store.transaction() as db:
            if not db.execute("SELECT 1 FROM users WHERE role = 'admin' AND enabled = 1").fetchone():
                raise ValueError("Create an admin with --create-admin USERNAME first")
            queue.recover()
        warnings.filterwarnings("error", category=Image.DecompressionBombWarning)
        server = ThreadingHTTPServer((settings.host, settings.port), ViewerHandler, bind_and_activate=False)
        with server:
            if settings.cert:
                tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
                tls.load_cert_chain(settings.cert, settings.key)
                server.socket = tls.wrap_socket(server.socket, server_side=True)
            server.server_bind()
            server.server_activate()
            server.viewer = Viewer(root, settings.mount)
            server.store = store
            server.queue = queue
            server.settings = settings
            server.leases = StationLeases(settings.lease_seconds)
            server.labeling = Labeling(store, server.viewer, server.leases)
            server.audit_jobs = AuditJobs(settings) if settings.audit.get("model_url") else None
            print(f"Dataset {root}")
            print(f"Listening on {settings.host}:{settings.port}")
            print(f"Review state {state}", flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
