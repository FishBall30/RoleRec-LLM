"""Fetch three pinned official assets using bounded HTTPS ranges and hashes."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import ssl
import sys
import threading
import time
from urllib.request import build_opener, HTTPSHandler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rolerec.downloads import OfficialRedirects, ranges, fetch_chunk, assemble, _safe_error

ASSETS = {
    "faiss": {"url": "https://files.pythonhosted.org/packages/e8/5a/11470d19d251ba2d2a0baf43f2dfef89554b1518c80f4a2ffb8c60e59179/faiss_cpu-1.16.1-cp314-cp314-win_amd64.whl",
        "size_bytes": 17354545, "sha256": "b3af9ec36712efd25a092ba210b48de055bf4963f702c0ca351d7f748059c087",
        "target": "artifacts/wheels/faiss_cpu-1.16.1-cp314-cp314-win_amd64.whl",
        "hash_source": "https://pypi.org/pypi/faiss-cpu/1.16.1/json"},
    "pillow": {"url": "https://files.pythonhosted.org/packages/50/e2/7ad17747517e4c813dca78257d6bb593466f8231baf1384bc98d92745edb/pillow-13.0.0-cp314-cp314-win_amd64.whl",
        "size_bytes": 7281830, "sha256": "f7cbb7a64e7ec664775195e4f81923bc8a93d9451b963f844e59118f63147a7a",
        "target": "artifacts/wheels/pillow-13.0.0-cp314-cp314-win_amd64.whl",
        "hash_source": "https://pypi.org/pypi/pillow/13.0.0/json"},
    "clip": {"url": "https://huggingface.co/openai/clip-vit-base-patch32/resolve/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268/pytorch_model.bin",
        "size_bytes": 605247071, "sha256": "a63082132ba4f97a80bea76823f544493bffa8082296d62d71581a4feff1576f",
        "target": "artifacts/models/clip-vit-base-patch32-v2/pytorch_model.bin",
        "hash_source": "https://huggingface.co/api/models/openai/clip-vit-base-patch32/tree/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"},
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset", choices=tuple(ASSETS), required=True)
    parser.add_argument("--ca-bundle", type=Path, default=Path("C:/Program Files/Git/ucrt64/etc/ssl/certs/ca-bundle.crt"))
    args = parser.parse_args()
    spec = ASSETS[args.asset]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = ROOT / "reports/runs" / ("completion-download-" + args.asset + "-" + stamp)
    chunks = ROOT / "artifacts/downloads" / (args.asset + "-" + stamp)
    output.mkdir(parents=True, exist_ok=False)
    chunks.mkdir(parents=True, exist_ok=False)
    deadline, stop, lock = time.monotonic() + 1800, threading.Event(), threading.Lock()
    context = ssl.create_default_context(cafile=str(args.ca_bundle))
    record = {"asset": args.asset, "spec": spec, "started_at": datetime.now(timezone.utc).isoformat(),
              "status": "running", "workers": 3, "chunk_bytes": 8 * 1024 * 1024,
              "deadline_seconds": 1800, "chunks": [], "source_sha256": {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest()
                  for p in ("scripts/fetch_completion_assets.py", "src/rolerec/downloads.py")}}
    def save():
        (output / "run.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    def emit(event):
        with lock, (output / "attempts.jsonl").open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(event, sort_keys=True) + "\n")
    def opener():
        return build_opener(HTTPSHandler(context=context), OfficialRedirects())
    save()
    try:
        with ThreadPoolExecutor(max_workers=3) as pool:
            futures = [pool.submit(fetch_chunk, spec, piece, chunks, deadline, stop, opener, emit)
                       for piece in ranges(spec["size_bytes"])]
            try:
                for future in as_completed(futures):
                    record["chunks"].append(future.result())
                    save()
                    print(json.dumps({"asset": args.asset, "chunks_completed": len(record["chunks"])}), flush=True)
            except Exception:
                stop.set()
                for future in futures:
                    future.cancel()
                raise
        record["result"] = assemble(spec, record["chunks"], chunks, ROOT / spec["target"], deadline, stop)
        record.update(status="completed", exit_code=0)
    except Exception as exc:
        record.update(status="failed", exit_code=1, **_safe_error(exc))
    record["finished_at"] = datetime.now(timezone.utc).isoformat()
    save()
    print(json.dumps({"asset": args.asset, "status": record["status"], "exit_code": record["exit_code"]}), flush=True)
    return record["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
