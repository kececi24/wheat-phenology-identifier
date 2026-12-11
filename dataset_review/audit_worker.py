"""Run resumable audits using a local OpenAI-compatible vision endpoint."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
import http.client
from io import BytesIO
from itertools import islice
import json
from pathlib import Path
import sqlite3
import sys
from time import sleep
from urllib.parse import urlsplit
import warnings

from PIL import Image, ImageOps

from dataset_files import images_in_station
from .audit_jobs import AuditJobs
from .image_viewer import Viewer
from .settings import load_settings


class ModelResponseError(ValueError):
    pass


def prepare_image(data, long_edge):
    with Image.open(BytesIO(data)) as source:
        frame = ImageOps.exif_transpose(source).convert("RGB")
        frame.thumbnail((long_edge, long_edge))
        output = BytesIO()
        frame.save(output, format="JPEG", quality=88)
    return {"type": "image_url", "image_url": {
        "url": "data:image/jpeg;base64," + base64.b64encode(output.getvalue()).decode("ascii")
    }}


class VisionModel:
    def __init__(self, options):
        self.url = urlsplit(options["model_url"])
        if (self.url.scheme not in {"http", "https"} or not self.url.hostname
                or self.url.username or self.url.password or self.url.query or self.url.fragment):
            raise ValueError("audit.model_url must be an HTTP(S) chat-completions URL")
        self.name = options["model"]
        self.long_edge = options.get("long_edge", 960)
        self.timeout = options.get("timeout_seconds", 60)
        self.references = options.get("references", {})
        if not 256 <= self.long_edge <= 2200:
            raise ValueError("audit.long_edge must be 256–2200 pixels")

    def classify(self, target, references):
        choices = ["keep", "bad", "uncertain", *references]
        content = [{"type": "text", "text": (
            "Audit the first agricultural camera image for severe fog, glare, obstruction, exposure or blur. "
            "Normal crop and seasonal changes are acceptable. Use labeled reference images when supplied "
            "to detect a camera or magnification mismatch. Return only a JSON object with action and a short reason. "
            "Allowed actions: " + ", ".join(choices) + ". Choose uncertain for ambiguous evidence."
        )}, target]
        for label, reference in references.items():
            content.append({"type": "text", "text": "Verified reference for " + label})
            content.append(reference)
        payload = json.dumps({"model": self.name, "messages": [{"role": "user", "content": content}],
                              "temperature": 0, "max_tokens": 100})
        client = http.client.HTTPSConnection if self.url.scheme == "https" else http.client.HTTPConnection
        connection = client(self.url.hostname, self.url.port, timeout=self.timeout)
        try:
            connection.request("POST", self.url.path or "/v1/chat/completions", payload,
                               {"Content-Type": "application/json"})
            response = connection.getresponse()
            if response.status != 200:
                raise RuntimeError(f"Vision endpoint returned HTTP {response.status}")
            encoded = response.read(1024 * 1024)
        finally:
            connection.close()
        try:
            message = json.loads(encoded)["choices"][0]["message"]["content"].strip()
            if message.startswith("```json") and message.endswith("```"):
                message = message[7:-3]
            verdict = json.loads(message)
            action, reason = verdict["action"], verdict["reason"]
            if action not in choices or not isinstance(reason, str) or not reason.strip():
                raise ValueError("Unsupported action or reason")
        except (ValueError, KeyError, IndexError, TypeError, AttributeError) as error:
            raise ModelResponseError("Model output did not match the audit schema") from error
        return action, reason.strip()[:300]


def dataset_path(settings, relative):
    path = settings.root / relative
    if not path.is_relative_to(settings.root) or path == settings.root:
        raise ValueError("Audit file is outside the dataset")
    if settings.mount:
        settings.mount.check(path)
    if path.resolve() != path:
        raise ValueError("Audit file uses a redirected path")
    return path


def ensemble_disagreements(options):
    if "ensemble_csv" not in options:
        return set()
    with Path(options["ensemble_csv"]).open(newline="", encoding="utf-8-sig") as stream:
        return {row["source"] for row in csv.DictReader(stream) if row["status"] in {"MOVE", "LOW_CONSENSUS"}}


def inspect_one(settings, model, disagreements, job, relative):
    from dataset_cleaner.clean_dataset import analyze_image

    path = dataset_path(settings, relative)
    quality, detail = analyze_image(path)
    if job["mode"] == "triage" and quality == "OK" and relative not in disagreements:
        return "screened", None, "", None
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return "skipped", None, "Image no longer exists", None
    if data.startswith(bytes.fromhex("ffd8")) and not data.endswith(bytes.fromhex("ffd9")):
        return "uncertain", None, "JPEG end marker missing. Inspect for repair.", None
    digest = sha256(data).hexdigest()
    try:
        target = prepare_image(data, model.long_edge)
    except (OSError, ValueError, Image.DecompressionBombError, Image.DecompressionBombWarning):
        return "flagged", "bad", "Image could not be decoded", digest
    configured = model.references.get(path.parent.relative_to(settings.root).as_posix(), {})
    references = {label: prepare_image(dataset_path(settings, reference).read_bytes(), model.long_edge)
                  for label, reference in configured.items() if label in {"1X", "10X", "K1", "K2"}}
    try:
        action, reason = model.classify(target, references)
    except ModelResponseError as error:
        return "uncertain", None, str(error), None
    if settings.mount:
        settings.mount.check(path)
    if action in {"keep", "uncertain"} or action in {path.parent.name, path.parent.parent.name}:
        return "uncertain" if action == "uncertain" else "keep", None, reason, None
    return "flagged", action, reason, digest


def run_job(jobs, job, model):
    settings = jobs.settings
    job_id = job["id"]
    jobs.set_status(job_id, "running")
    try:
        if job["model"] != model.name:
            raise ValueError("Worker model differs from the model recorded for this job")
        if job["total"] is None:
            selected = Viewer(settings.root, settings.mount).selected_folder(job["folder"])
            paths = [path.relative_to(settings.root).as_posix()
                     for path in islice(images_in_station(selected), job["image_limit"])]
            jobs.save_manifest(job_id, paths)
        disagreements = ensemble_disagreements(settings.audit) if job["mode"] == "triage" else set()
        workers = settings.audit.get("concurrency", 2)
        if type(workers) is not int or not 1 <= workers <= 16:
            raise ValueError("audit.concurrency must be 1–16")
        with ThreadPoolExecutor(max_workers=workers) as pool:
            while pending := jobs.pending(job_id):
                for first in range(0, len(pending), workers):
                    batch = pending[first:first + workers]
                    results = pool.map(lambda path: inspect_one(settings, model, disagreements, job, path), batch)
                    for path, result in zip(batch, results):
                        jobs.record(job_id, path, *result)
    except (OSError, ValueError, RuntimeError, http.client.HTTPException,
            Image.DecompressionBombError, Image.DecompressionBombWarning) as error:
        jobs.set_status(job_id, "paused", str(error))
        print(f"Audit {job_id} paused: {error}", file=sys.stderr, flush=True)
        return
    jobs.set_status(job_id, "complete")
    print(f"Audit {job_id} complete", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--once", action="store_true", help="Process one queued job, then exit")
    args = parser.parse_args()
    try:
        settings = load_settings(args.config)
        jobs = AuditJobs(settings)
        model = VisionModel(settings.audit)
        warnings.filterwarnings("error", category=Image.DecompressionBombWarning)
        with jobs.exclusive_worker():
            while True:
                job = jobs.next_job()
                if job is not None:
                    run_job(jobs, job, model)
                if args.once:
                    break
                if job is None:
                    sleep(2)
    except KeyboardInterrupt:
        return
    except (OSError, ValueError, sqlite3.Error) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
