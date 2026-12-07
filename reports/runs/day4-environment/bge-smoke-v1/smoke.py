"""Real frozen BGE encoding of two original sentences; no model training."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[4]
FOLDER = Path(__file__).resolve().parent


def digest(value):
    return hashlib.sha256(value).hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def worker():
    sys.path.insert(0, str(ROOT / "src"))
    import torch
    from rolerec.bge_assets import DEFAULT_DIR, load_bge, verify_bge_files
    started = time.perf_counter()
    tokenizer, model = load_bge(DEFAULT_DIR)
    texts = ["An original movie example about a curious explorer.",
             "An original movie example about a family solving a mystery."]
    batch = tokenizer(texts, padding=True, truncation=False, return_tensors="pt")
    assert batch["input_ids"].shape[1] <= 128
    assert not model.training and all(not p.requires_grad for p in model.parameters())
    assert all(p.device.type == "cpu" and p.dtype == torch.float32 for p in model.parameters())
    with torch.inference_mode():
        embeddings = torch.nn.functional.normalize(model(**batch).last_hidden_state[:, 0], p=2, dim=1)
        repeated = torch.nn.functional.normalize(model(**batch).last_hidden_state[:, 0], p=2, dim=1)
    assert list(embeddings.shape) == [2, 384] and bool(torch.isfinite(embeddings).all())
    assert torch.allclose(embeddings.norm(dim=1), torch.ones(2), rtol=0, atol=1e-6)
    assert torch.equal(embeddings, repeated)
    files = verify_bge_files(DEFAULT_DIR)
    print(json.dumps({"status": "completed", "scope": "real frozen text encoding smoke, no training or recommendation-quality claim",
        "texts_origin": "two original synthetic sentences", "texts_sha256": digest(json.dumps(texts).encode()),
        "tokenizer_class": type(tokenizer).__name__, "model_class": type(model).__name__,
        "loading_info": model._rolerec_bge_loading_info, "parameter_count": sum(p.numel() for p in model.parameters()),
        "model_training": model.training, "trainable_parameter_count": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "device": "cpu", "dtype": "float32", "threads": torch.get_num_threads(),
        "interop_threads": torch.get_num_interop_threads(), "attention": model.config._attn_implementation,
        "flash_sdp_enabled": torch.backends.cuda.flash_sdp_enabled(), "seed": 20261207,
        "batch_size": 2, "max_length_bound": 128, "truncation": False,
        "input_shape": list(batch["input_ids"].shape), "embedding_shape": list(embeddings.shape),
        "embedding_sha256_float32_little_endian": digest(embeddings.numpy().astype('<f4', copy=False).tobytes()),
        "l2_norms": embeddings.norm(dim=1).tolist(), "exact_repeat_equal": torch.equal(embeddings, repeated),
        "verified_files_after_inference": files, "elapsed_seconds": time.perf_counter() - started}, indent=2))


def main():
    if "--worker" in sys.argv:
        worker()
        return 0
    command = [sys.executable, "-B", str(Path(__file__).resolve()), "--worker"]
    snapshots = {"bge_assets.executed.py": (ROOT / "src/rolerec/bge_assets.py").read_bytes(),
                 "bge_model.executed.json": (ROOT / "data/manifests/bge-small-en-v1.5.json").read_bytes()}
    for name, data in snapshots.items():
        with (FOLDER / name).open("xb") as stream:
            stream.write(data)
    record = {"schema_version": 1, "status": "running", "started_at": now(), "command": command,
        "python": sys.version, "script_sha256": digest(Path(__file__).read_bytes()),
        "execution_snapshot_sha256": {name: digest(data) for name, data in snapshots.items()},
        "stdout": "stdout.txt", "stderr": "stderr.txt"}
    with (FOLDER / "stdout.txt").open("xb") as out, (FOLDER / "stderr.txt").open("xb") as err:
        try:
            code = subprocess.run(command, cwd=ROOT, stdout=out, stderr=err, timeout=180).returncode
        except subprocess.TimeoutExpired:
            code = 124
            err.write(b"BGE smoke timeout\n")
    record.update(status="completed" if code == 0 else "failed", exit_code=code, finished_at=now())
    with (FOLDER / "run.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(record, stream, indent=2)
        stream.write("\n")
    print(json.dumps({"status": record["status"], "exit_code": code, "record": str(FOLDER / "run.json")}))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
