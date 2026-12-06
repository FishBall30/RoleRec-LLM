"""Download the official ML-1M archive into ignored storage; never publish records."""
from __future__ import annotations

import hashlib
import io
import json
import argparse
from pathlib import Path
import re
import ssl
import sys
from datetime import datetime, timedelta, timezone
from urllib.request import urlopen
import zipfile

ROOT = Path(__file__).resolve().parents[1]
URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"


def download(url: str, limit: int, context: ssl.SSLContext) -> bytes:
    with urlopen(url, timeout=30, context=context) as response:
        data = response.read(limit + 1)
    if len(data) > limit:
        raise ValueError("download exceeds size limit")
    return data


def save_once(path: Path, content: bytes) -> None:
    if path.exists():
        if path.read_bytes() != content:
            raise ValueError(f"existing file differs; refusing overwrite: {path.name}")
        return
    with path.open("xb") as stream:
        stream.write(content)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ca-bundle", type=Path, help="Optional existing trusted PEM CA bundle; TLS verification remains enabled.")
    args = parser.parse_args()
    try:
        context = ssl.create_default_context(cafile=str(args.ca_bundle) if args.ca_bundle else None)
        raw = ROOT / "data" / "raw"
        target = raw / "ml-1m"
        raw.mkdir(parents=True, exist_ok=True)
        checksum_text = download(URL + ".md5", 4096, context).decode("ascii").strip()
        checksum = re.fullmatch(r"MD5 \(ml-1m\.zip\) = ([0-9a-fA-F]{32})", checksum_text)
        if checksum is None:
            raise ValueError("invalid official MD5 file")
        expected_md5 = checksum.group(1)
        archive = raw / "ml-1m.zip"
        content = archive.read_bytes() if archive.exists() else download(URL, 32 * 1024 * 1024, context)
        if hashlib.md5(content).hexdigest() != expected_md5.lower():
            raise ValueError("archive does not match official MD5")
        sha256 = hashlib.sha256(content).hexdigest()
        pinned = ROOT / "data" / "manifests" / "movielens-1m.json"
        if pinned.exists() and json.loads(pinned.read_text(encoding="utf-8"))["archive_sha256"] != sha256:
            raise ValueError("archive changed from the pinned SHA-256")
        # Extract only three known files; no arbitrary archive paths or users.dat.
        members = {}
        with zipfile.ZipFile(io.BytesIO(content)) as bundle:
            for name in ("ratings.dat", "movies.dat", "README"):
                info = bundle.getinfo("ml-1m/" + name)
                if info.file_size > 128 * 1024 * 1024:
                    raise ValueError("archive member exceeds size limit")
                members[name] = bundle.read(info)
        target.mkdir(parents=True, exist_ok=True)
        save_once(archive, content)
        for name, value in members.items():
            save_once(target / name, value)
        record = {"dataset_id": "movielens-1m", "data_origin": "observed_ratings",
                  "source_url": URL, "terms_url": "https://files.grouplens.org/datasets/movielens/ml-1m-README.txt",
                  "retrieved_at": datetime.now(timezone(timedelta(hours=8))).isoformat(),
                  "archive_sha256": sha256, "official_md5": expected_md5.lower(),
                  "tls_verification": "certificate_chain_and_hostname_required",
                  "ca_bundle_sha256": hashlib.sha256(args.ca_bundle.read_bytes()).hexdigest() if args.ca_bundle else None,
                  "files": {name: {"sha256": hashlib.sha256(value).hexdigest(), "bytes": len(value)}
                            for name, value in members.items()},
                  "redistribution": "Raw data and user-level derivatives stay in ignored local storage.",
                  "users_dat_extracted": False}
        # Retrieval metadata describes this invocation, including a verified cache reuse.
        (raw / "download.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(record, indent=2))
        return 0
    except Exception as exc:
        print(f"download failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
