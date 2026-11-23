"""Download official exports and recover complete ZIP members."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import duckdb

try:
    from .config import INTERIM, OUTPUTS, RAW, REFERENCE_SOURCES, SALES_SOURCES, Source
    from .zip_recovery import recover_last_partial_ndjson, recover_stored_members
except ImportError:  # direct script execution
    from config import INTERIM, OUTPUTS, RAW, REFERENCE_SOURCES, SALES_SOURCES, Source
    from zip_recovery import recover_last_partial_ndjson, recover_stored_members


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(16 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, target: Path, attempts: int = 3) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, attempts + 1):
        partial = target.with_suffix(target.suffix + ".part")
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "iowa-liquor-top10-forecast/1.0"})
            with urllib.request.urlopen(request, timeout=120) as response, partial.open("wb") as out:
                shutil.copyfileobj(response, out, length=16 * 1024 * 1024)
            partial.replace(target)
            return
        except Exception:
            partial.unlink(missing_ok=True)
            if attempt == attempts:
                raise
            time.sleep(5 * attempt)


def parsed_rows(paths: list[Path]) -> int:
    if not paths:
        return 0
    suffix = paths[0].suffix.lower()
    pattern = str(paths[0].parent / f"*{suffix}").replace("\\", "/")
    con = duckdb.connect()
    reader = "read_json_auto(?, format='newline_delimited', union_by_name=true)" if suffix == ".json" else "read_csv(?, header=true, all_varchar=true, union_by_name=true)"
    count = con.execute(f"SELECT count(*) FROM {reader}", [pattern]).fetchone()[0]
    con.close()
    return count


def acquire(source: Source, label: str, prefer_json: bool = False) -> dict:
    fmt = "json" if prefer_json else "csv"
    raw_dir = RAW / ("sales" if source.kind == "sales" else "reference")
    archive = raw_dir / f"{source.name}_{source.dataset_id}_{fmt}.zip"
    extracted = INTERIM / label
    if not archive.exists():
        download(source.api_url(fmt), archive)
    paths = recover_stored_members(archive, extracted)
    rows = parsed_rows(paths)
    ignored_members: list[str] = []
    if rows > source.expected_rows:
        prefix: list[Path] = []
        for path in sorted(paths):
            prefix.append(path)
            if parsed_rows(prefix) == source.expected_rows:
                ignored_members = [p.name for p in paths if p not in prefix]
                paths = prefix
                rows = source.expected_rows
                break
    if rows < source.expected_rows and fmt == "json":
        partial = recover_last_partial_ndjson(archive, extracted)
        if partial is not None:
            paths.append(partial)
            rows = parsed_rows(paths)
    return {
        "name": source.name,
        "dataset_id": source.dataset_id,
        "catalog_url": source.catalog_url,
        "api_url": source.api_url(fmt),
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "archive": str(archive.relative_to(RAW.parent.parent)),
        "bytes": archive.stat().st_size,
        "sha256": sha256(archive),
        "members": [str(p.relative_to(INTERIM.parent.parent)) for p in paths],
        "ignored_redundant_members": ignored_members,
        "parsed_rows": rows,
        "expected_rows": source.expected_rows,
        "validated": rows == source.expected_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--years", nargs="*", type=int, default=list(SALES_SOURCES))
    parser.add_argument("--json-years", nargs="*", type=int, default=[])
    args = parser.parse_args()
    manifest = []
    for year in args.years:
        manifest.append(acquire(SALES_SOURCES[year], f"sales_{year}", year in args.json_years))
    for label, source in REFERENCE_SOURCES.items():
        manifest.append(acquire(source, label))
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    path = OUTPUTS / "source_manifest.json"
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    invalid = [entry["name"] for entry in manifest if not entry["validated"]]
    if invalid:
        raise SystemExit(f"Row validation failed: {', '.join(invalid)}")
    print(path)


if __name__ == "__main__":
    main()

