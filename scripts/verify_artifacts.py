"""Verify SHA256 integrity sidecars for model artifacts."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_dir(directory: Path) -> int:
    failures = 0
    for sidecar in sorted(directory.glob("*.sha256")):
        target_name = sidecar.name[:-7]
        target = sidecar.with_name(target_name)
        if not target.exists():
            print(f"MISSING target for {sidecar.name}")
            failures += 1
            continue

        expected = sidecar.read_text(encoding="utf-8").strip().split()[0]
        actual = sha256(target)
        if expected.lower() != actual.lower():
            print(f"MISMATCH {target.name}")
            failures += 1
        else:
            print(f"OK {target.name}")

    return failures


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify artifact checksum sidecars")
    parser.add_argument("--dir", default="ml_pipeline/models", help="Artifact directory")
    args = parser.parse_args()

    path = Path(args.dir)
    if not path.exists():
        raise SystemExit(f"Directory not found: {path}")

    failures = verify_dir(path)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
