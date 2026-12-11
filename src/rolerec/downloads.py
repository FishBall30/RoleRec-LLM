"""Verified range transport adapted from the companion MIT AgentPostTrain project.

Only generic transport functions are reused; no Agent tasks, credentials or
asset registry is imported. Official PyPI is explicitly allowed for wheels.
Upstream source SHA256: ab8fade73ff9441f24d48f24e1269a7e1fe6ce57a9a928d19994c5732d265c1e
"""
from __future__ import annotations
from datetime import datetime, timezone
import hashlib
import http.client
import json
import os
from pathlib import Path
import socket
import ssl
import time
from urllib import error, parse, request
CHUNK_BYTES = 8 * 1024 * 1024
MAX_ATTEMPTS = 3

class DownloadError(RuntimeError):
    """Code-only error, safe to publish even when a CDN uses signed URLs."""


def now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while data := stream.read(4 * 1024 * 1024):
            digest.update(data)
    return digest.hexdigest()


def official_url(url):
    try:
        parsed = parse.urlsplit(url)
        host = (parsed.hostname or "").lower()
        return (parsed.scheme == "https" and parsed.username is None and parsed.password is None
                and parsed.port in (None, 443) and not parsed.fragment
                and (host in {"huggingface.co", "hf.co", "cdn-lfs.huggingface.co",
                              "cdn-lfs-us-1.huggingface.co", "download.pytorch.org", "download-r2.pytorch.org", "files.pythonhosted.org"}
                     or host.endswith(".xethub.hf.co") or host.endswith(".cdn.hf.co")))
    except (ValueError, TypeError):
        return False


class OfficialRedirects(request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not official_url(newurl):
            raise DownloadError("REDIRECT_HOST_REJECTED")
        # urllib preserves Range and identity encoding; never log newurl.
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def ranges(size, chunk_bytes=CHUNK_BYTES):
    if type(size) is not int or size <= 0 or type(chunk_bytes) is not int or chunk_bytes <= 0:
        raise ValueError("positive integer sizes required")
    return [(i, start, min(size - 1, start + chunk_bytes - 1))
            for i, start in enumerate(range(0, size, chunk_bytes))]


def _remaining(deadline, stop):
    remaining = deadline - time.monotonic()
    if stop.is_set():
        raise DownloadError("CANCELLED_AFTER_OTHER_CHUNK_FAILURE")
    if remaining <= 0:
        raise DownloadError("TOTAL_DEADLINE_EXCEEDED")
    return remaining


def _safe_error(exc):
    if isinstance(exc, DownloadError):
        return {"error_type": type(exc).__name__, "error_code": str(exc)}
    result = {"error_type": type(exc).__name__}
    if isinstance(exc, error.HTTPError):
        result["http_status"] = exc.code
    if isinstance(exc, error.URLError):
        result["reason_type"] = type(exc.reason).__name__
    return result


def _retryable(exc):
    if isinstance(exc, error.HTTPError):
        return exc.code in (408, 429, 500, 502, 503, 504)
    reason = exc.reason if isinstance(exc, error.URLError) else exc
    if isinstance(reason, ssl.SSLEOFError):
        # A peer/proxy closing TLS early is transport failure, not permission
        # to bypass certificate verification. The same finite retry cap applies.
        return True
    if isinstance(reason, (ssl.SSLError, ssl.CertificateError)):
        return False
    return isinstance(reason, (TimeoutError, socket.timeout, ConnectionError, OSError, http.client.HTTPException))


def fetch_chunk(spec, piece, folder, deadline, stop, opener_factory, emit):
    index, start, end = piece
    expected = end - start + 1
    last_error = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        _remaining(deadline, stop)
        partial = folder / f"chunk-{index:04d}-attempt-{attempt}.part"
        event = {"chunk_index": index, "start": start, "end": end, "attempt": attempt,
                 "started_at": now(), "partial": partial.name, "bytes_written": 0}
        digest = hashlib.sha256()
        try:
            req = request.Request(spec["url"], headers={
                "Range": f"bytes={start}-{end}", "Accept-Encoding": "identity",
                "User-Agent": "RoleRec-fixed-range-downloader/1"})
            with opener_factory().open(req, timeout=min(30.0, _remaining(deadline, stop))) as response:
                event["http_status"] = response.status
                if response.status != 206:
                    raise DownloadError("RANGE_STATUS_NOT_206")
                if not official_url(response.url):
                    raise DownloadError("RESPONSE_HOST_REJECTED")
                expected_range = f"bytes {start}-{end}/{spec['size_bytes']}"
                if response.headers.get("Content-Range") != expected_range:
                    raise DownloadError("CONTENT_RANGE_MISMATCH")
                event["content_range"] = expected_range
                length = response.headers.get("Content-Length")
                if length is not None and length != str(expected):
                    raise DownloadError("CONTENT_LENGTH_MISMATCH")
                if response.headers.get("Content-Encoding", "identity").lower() not in ("", "identity"):
                    raise DownloadError("CONTENT_ENCODING_REJECTED")
                with partial.open("xb") as output:
                    while True:
                        remaining = _remaining(deadline, stop)
                        # CPython HTTPResponse uses this socket. Adjust on every
                        # read so a slow stream cannot extend the total deadline.
                        sock = getattr(getattr(getattr(response, "fp", None), "raw", None), "_sock", None)
                        if sock is not None:
                            sock.settimeout(min(30.0, remaining))
                        data = response.read1(min(1024 * 1024, expected + 1 - event["bytes_written"]))
                        _remaining(deadline, stop)
                        if not data:
                            break
                        output.write(data)
                        digest.update(data)
                        event["bytes_written"] += len(data)
                        if event["bytes_written"] > expected:
                            raise DownloadError("CHUNK_EXCEEDS_REQUESTED_RANGE")
                if event["bytes_written"] != expected:
                    raise DownloadError("CHUNK_SIZE_MISMATCH")
            event.update(status="completed", sha256=digest.hexdigest(), finished_at=now())
            emit(event)
            return event
        except Exception as exc:
            last_error = exc
            event.update(status="failed", finished_at=now(), **_safe_error(exc))
            emit(event)
            if attempt == MAX_ATTEMPTS or not _retryable(exc):
                raise
            delay = min(float(attempt), _remaining(deadline, stop))
            stop.wait(delay)
    raise last_error


def assemble(spec, chunks, folder, target, deadline, stop):
    """Hash bytes actually merged; publish only after size + official hash pass."""
    if target.exists():
        raise DownloadError("FINAL_TARGET_ALREADY_EXISTS")
    assembled = folder / "assembled.verified-pending"
    digest, size = hashlib.sha256(), 0
    ordered = sorted(chunks, key=lambda row: row["chunk_index"])
    if [(r["chunk_index"], r["start"], r["end"]) for r in ordered] != ranges(spec["size_bytes"]):
        raise DownloadError("CHUNK_COVERAGE_MISMATCH")
    with assembled.open("xb") as output:
        for row in ordered:
            chunk_path = folder / row["partial"]
            chunk_hash, chunk_size = hashlib.sha256(), 0
            with chunk_path.open("rb") as stream:
                while data := stream.read(1024 * 1024):
                    _remaining(deadline, stop)
                    output.write(data)
                    digest.update(data)
                    chunk_hash.update(data)
                    size += len(data)
                    chunk_size += len(data)
            if chunk_size != row["bytes_written"] or chunk_hash.hexdigest() != row["sha256"]:
                raise DownloadError("CHUNK_CHANGED_BEFORE_ASSEMBLY")
        output.flush()
        os.fsync(output.fileno())
    if size != spec["size_bytes"] or digest.hexdigest() != spec["sha256"]:
        raise DownloadError("FINAL_SIZE_OR_OFFICIAL_SHA256_MISMATCH")
    _remaining(deadline, stop)
    target.parent.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        # Windows rename refuses an existing destination, including races.
        assembled.rename(target)
    else:
        # link is exclusive on POSIX; unlike rename it never replaces a file.
        os.link(assembled, target)
        assembled.unlink()
    return {"size_bytes": size, "sha256": digest.hexdigest(), "target": str(target)}
