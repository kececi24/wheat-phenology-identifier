"""Read deployment settings and verify the optional Linux dataset mount."""
from dataclasses import dataclass, field
from pathlib import Path
import re
import tomllib
from urllib.parse import urlsplit


class StorageUnavailable(OSError):
    pass


def unescape(value):
    return re.sub(r"\\([0-7]{3})", lambda match: chr(int(match[1], 8)), value)


@dataclass(frozen=True)
class Mount:
    point: Path
    source: str
    filesystem: str

    def check(self, *paths):
        try:
            entries = []
            for line in Path("/proc/self/mountinfo").read_text(encoding="utf-8").splitlines():
                before, after = line.split(" - ", 1)
                filesystem, source, _ = after.split(maxsplit=2)
                entries.append((Path(unescape(before.split()[4])), unescape(source), filesystem))
        except (OSError, ValueError, IndexError) as error:
            raise StorageUnavailable("Cannot verify the configured dataset mount") from error
        expected = (self.point, self.source, self.filesystem)
        for path in (self.point, *paths):
            candidates = [entry for entry in entries if path.is_relative_to(entry[0])]
            actual = max(candidates, key=lambda entry: len(entry[0].parts), default=None)
            if actual != expected:
                raise StorageUnavailable("Expected QNAP share is unavailable or the path uses another mount")


@dataclass
class Settings:
    root: Path
    state: Path
    host: str = "127.0.0.1"
    port: int = 8765
    origin: str = ""
    cert: Path | None = None
    key: Path | None = None
    lease_seconds: int = 0
    mount: Mount | None = None
    audit: dict = field(default_factory=dict)


def load_settings(config=None, root=None, state=None, port=None):
    document = {}
    base = Path.cwd()
    if config:
        config = config.resolve()
        base = config.parent
        with config.open("rb") as stream:
            document = tomllib.load(stream)
    app = document.get("server", {})
    dataset = document.get("dataset", {})

    def absolute(path):
        return (base / path).absolute()

    if root is None and "root" not in dataset:
        raise ValueError("Supply a dataset folder or set dataset.root")
    root = root.absolute() if root is not None else absolute(dataset["root"])
    mount = None
    if "mount" in dataset:
        definition = dataset["mount"]
        mount = Mount(absolute(definition["point"]), definition["source"], definition["filesystem"])
        mount.check(root)
    root = root.resolve()
    if mount:
        mount.check(root)
    if not root.is_dir():
        raise ValueError(f"Dataset root is not a directory: {root}")
    if state is None:
        if config:
            if "state_dir" not in app:
                raise ValueError("Set server.state_dir to a private directory on local disk")
            state = absolute(app["state_dir"])
        else:
            state = root.with_name(f".{root.name}-review")
    state = state.resolve()
    if state.is_relative_to(root) or root.is_relative_to(state) or (mount and state.is_relative_to(mount.point)):
        raise ValueError("Review state must be outside the dataset and its network mount")
    origin = app.get("public_origin", "")
    if origin:
        parsed = urlsplit(origin)
        if (parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password
                or parsed.path or parsed.query or parsed.fragment):
            raise ValueError("server.public_origin must be an HTTPS origin with no path")
        _ = parsed.port
    host = app.get("host", "127.0.0.1")
    port = port if port is not None else app.get("port", 8765)
    cert = absolute(app["tls_cert"]) if "tls_cert" in app else None
    key = absolute(app["tls_key"]) if "tls_key" in app else None
    if bool(cert) != bool(key) or (cert and not origin):
        raise ValueError("Direct TLS requires tls_cert, tls_key, and public_origin")
    if host != "127.0.0.1" and not cert:
        raise ValueError("A non-loopback listener requires TLS; for a proxy, bind to 127.0.0.1")
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError("Port must be between 1 and 65535")
    lease = document.get("review", {}).get("station_lease_seconds", 0)
    if type(lease) is not int or (lease and not 60 <= lease <= 3600):
        raise ValueError("Station lease duration must be 0 or 60–3600 seconds")
    audit = document.get("audit", {})
    if "ensemble_csv" in audit:
        audit["ensemble_csv"] = absolute(audit["ensemble_csv"])
    return Settings(root, state, host, port, origin, cert, key, lease, mount, audit)
