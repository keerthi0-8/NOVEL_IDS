from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "assets" / "feature_metadata"
TARGET = ROOT / "data" / "processed" / "unified_representation"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify and restore the small NOVEL-IDS feature metadata assets.")
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    manifest_path = ASSETS / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    TARGET.mkdir(parents=True, exist_ok=True)
    copied = []
    for entry in manifest["files"]:
        source = ASSETS / entry["name"]
        if not source.is_file():
            raise FileNotFoundError(source)
        actual = sha256(source)
        if actual.lower() != entry["sha256"].lower():
            raise RuntimeError(f"Asset SHA-256 mismatch: {source}")
        if source.stat().st_size != int(entry["bytes"]):
            raise RuntimeError(f"Asset size mismatch: {source}")
        destination = TARGET / entry["name"]
        if args.check_only:
            continue
        if destination.exists():
            existing_hash = sha256(destination)
            if existing_hash == actual:
                copied.append({"name": entry["name"], "status": "already_verified"})
                continue
            if not args.overwrite:
                raise FileExistsError(
                    f"Refusing to overwrite different local metadata file {destination}; "
                    "inspect it or rerun with --overwrite."
                )
        shutil.copy2(source, destination)
        if sha256(destination) != actual:
            raise RuntimeError(f"Post-copy SHA-256 mismatch: {destination}")
        copied.append({"name": entry["name"], "status": "restored"})
    print(json.dumps({"manifest": str(manifest_path), "target": str(TARGET),
                      "check_only": args.check_only, "files": copied or manifest["files"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
