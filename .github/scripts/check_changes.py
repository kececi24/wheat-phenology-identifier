"""Run basic CI checks for the files changed between a base revision and HEAD."""

import argparse
import os
from pathlib import Path
import subprocess
import sys


REVIEW_TEST_INPUTS = {
    ".github/scripts/check_changes.py",
    ".github/workflows/ci.yml",
    "dataset_cleaner/image_viewer.py",
    "dataset_files.py",
    "tests/test_labeling_backend.py",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", help="Git revision to compare with HEAD")
    base = parser.parse_args().base

    # GitHub sends an all-zero previous SHA when a branch is first pushed.
    if base == "0" * 40:
        base = subprocess.check_output(
            ["git", "hash-object", "-t", "tree", "--stdin"], input=b""
        ).decode("ascii").strip()

    subprocess.run(["git", "diff", "--check", base, "HEAD"], check=True)
    changed = subprocess.check_output(
        ["git", "diff", "--name-only", "--no-renames", "-z", base, "HEAD"]
    )
    paths = [os.fsdecode(name) for name in changed.split(b"\0") if name]

    print("Checking Python syntax in changed files", flush=True)
    for name in paths:
        path = Path(name)
        if path.suffix == ".py" and not path.is_symlink() and path.is_file():
            compile(path.read_bytes(), name, "exec")

    if any(name.startswith("dataset_review/") or name in REVIEW_TEST_INPUTS for name in paths):
        subprocess.run(["node", "--test", "dataset_review/labeling.test.mjs"], check=True)
        subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests",
                        "-p", "test_labeling_backend.py"], check=True)
    else:
        print("No changes affecting the dataset review tests")


if __name__ == "__main__":
    main()
