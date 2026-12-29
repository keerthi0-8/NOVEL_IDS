#!/usr/bin/env python
"""Read-only structural verifier for a downloaded ToN-IoT ZIP archive.

This script never extracts or modifies the archive. It checks that raw PCAP
files and exact Zeek conn.log files are present before any capture-level work.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
from pathlib import Path, PurePosixPath


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def inspect_zip(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    if not zipfile.is_zipfile(path):
        raise ValueError(f"Not a ZIP archive: {path}")

    with zipfile.ZipFile(path) as archive:
        files = [item for item in archive.infolist()
                 if not item.is_dir() and not item.filename.startswith("__MACOSX/")]
        names = [item.filename for item in files]
        lower_names = [name.lower() for name in names]

        pcap_files = [
            name for name in names
            if PurePosixPath(name).suffix.lower() in {".pcap", ".pcapng", ".cap"}
        ]
        conn_logs = [
            name for name in names
            if PurePosixPath(name).name.lower() == "conn.log"
        ]
        pcap_placeholders = [
            name for name in names if name.lower().endswith(".pcap_error.txt")
        ]
        conn_placeholders = [
            name for name in names if name.lower().endswith("conn.log_error.txt")
        ]
        error_summaries = [
            name for name in names
            if "all_errors.txt" in PurePosixPath(name).name.lower()
        ]
        bad_member = archive.testzip()

    accepted = bool(pcap_files and conn_logs and bad_member is None)
    return {
        "archive": str(path.resolve()),
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "zip_integrity": "PASS" if bad_member is None else "FAIL",
        "bad_member": bad_member,
        "non_macos_file_count": len(files),
        "pcap_file_count": len(pcap_files),
        "pcap_examples": pcap_files[:20],
        "exact_conn_log_count": len(conn_logs),
        "conn_log_examples": conn_logs[:20],
        "pcap_error_placeholder_count": len(pcap_placeholders),
        "conn_log_error_placeholder_count": len(conn_placeholders),
        "download_error_summary_files": error_summaries,
        "capture_archive_structurally_accepted": accepted,
        "acceptance_rule": (
            "At least one real PCAP/PCAPNG/CAP file, at least one exact "
            "conn.log, and a passing ZIP integrity check. This structural "
            "check does not itself prove capture-to-flow provenance or blind status."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Path to ToN-IoT ZIP archive")
    parser.add_argument("--output", type=Path, help="Optional JSON report path")
    args = parser.parse_args()

    result = inspect_zip(args.archive)
    rendered = json.dumps(result, indent=2, ensure_ascii=False)
    print(rendered)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    return 0 if result["capture_archive_structurally_accepted"] else 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(1)
