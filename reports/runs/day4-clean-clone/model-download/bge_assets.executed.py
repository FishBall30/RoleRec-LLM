"""Pinned safetensors-only BGE assets and a frozen local CPU encoder."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
MODEL_ID = "BAAI/bge-small-en-v1.5"
REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
DEFAULT_DIR = ROOT / "artifacts/models/bge-small-en-v1.5"
MANIFEST = ROOT / "data/manifests/bge-small-en-v1.5.json"
FILES = {"1_Pooling/config.json", "README.md", "config.json", "model.safetensors",
         "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json", "vocab.txt"}


def manifest():
    value = json.loads(MANIFEST.read_text(encoding="utf-8"))
    entries = value.get("files", [])
    if (value.get("model_id") != MODEL_ID or value.get("revision") != REVISION
            or len(entries) != len(FILES) or {e.get("path") for e in entries} != FILES):
        raise ValueError("expected the pinned eight BGE files")
    for entry in entries:
        if type(entry.get("size_bytes")) is not int or not 0 < entry["size_bytes"] <= 256 * 1024 * 1024:
            raise ValueError("invalid BGE file size")
        if entry["path"] == "model.safetensors":
            if entry.get("sha256") != "3c9f31665447c8911517620762200d2245a2518d6e7208acc78cd9db317e21ad":
                raise ValueError("expected the official fixed LFS weight SHA256")
        elif not re.fullmatch(r"[0-9a-f]{40}", entry.get("git_blob_sha1", "")):
            raise ValueError("missing official Git blob hash")
        if "sha256" in entry and not re.fullmatch(r"[0-9a-f]{64}", entry["sha256"]):
            raise ValueError("invalid SHA256")
    return value


def verify_file(path, entry):
    path = Path(path)
    size = entry["size_bytes"]
    if not path.is_file() or path.stat().st_size != size:
        raise ValueError("BGE file size mismatch: " + entry["path"])
    sha = hashlib.sha256()
    blob = hashlib.sha1(f"blob {size}\0".encode("ascii"))
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            sha.update(chunk)
            blob.update(chunk)
    if (entry.get("git_blob_sha1", blob.hexdigest()) != blob.hexdigest()
            or entry.get("sha256", sha.hexdigest()) != sha.hexdigest()):
        raise ValueError("BGE file hash mismatch: " + entry["path"])
    return {"path": entry["path"], "size_bytes": size, "sha256": sha.hexdigest(), "git_blob_sha1": blob.hexdigest()}


def verify_bge_files(path):
    directory = Path(path).resolve()
    if (not directory.is_dir()
            or {p.relative_to(directory).as_posix() for p in directory.rglob("*") if p.is_file()} != FILES):
        raise ValueError("BGE directory must contain exactly the eight pinned files, without pickle weights or overrides")
    return [verify_file(directory / entry["path"], entry) for entry in manifest()["files"]]


def load_bge(path):
    """Return (fast tokenizer, frozen eval BertModel); no network or remote code."""
    before = verify_bge_files(path)
    import importlib.metadata
    import torch
    if torch.__version__ != "2.15.0+cpu":
        raise RuntimeError("BGE environment requires pinned torch 2.15.0+cpu")
    for name, expected in (("transformers", "4.57.6"), ("tokenizers", "0.22.2")):
        if importlib.metadata.version(name) != expected:
            raise RuntimeError("BGE environment differs from Day 4 lock: " + name)
    from transformers import AutoTokenizer, AutoModel
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.manual_seed(20261207)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    local = str(Path(path).resolve())
    tokenizer = AutoTokenizer.from_pretrained(local, local_files_only=True, trust_remote_code=False, use_fast=True)
    model, info = AutoModel.from_pretrained(local, local_files_only=True, trust_remote_code=False,
        use_safetensors=True, dtype=torch.float32, attn_implementation="eager", output_loading_info=True)
    if any(info.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise RuntimeError("BGE checkpoint did not fully load: " + json.dumps(info))
    if not tokenizer.is_fast or model.config.model_type != "bert" or model.config.hidden_size != 384:
        raise RuntimeError("unexpected BGE tokenizer/model architecture")
    if model.config._attn_implementation != "eager":
        raise RuntimeError("BGE attention is not eager")
    model = model.to(device="cpu", dtype=torch.float32).eval()
    model.requires_grad_(False)
    if any(not bool(torch.isfinite(p).all()) for p in model.parameters()):
        raise RuntimeError("nonfinite pretrained BGE parameter")
    model._rolerec_bge_loading_info = {key: len(info.get(key, [])) for key in
                                     ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")}
    if verify_bge_files(path) != before:
        raise RuntimeError("BGE files changed while loading")
    return tokenizer, model
