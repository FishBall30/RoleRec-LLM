"""Actual CPU FAISS indices over normalized vectors, with explicit ID mapping."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time

import numpy as np

from .data import integer


def _matrix(value):
    if type(value) is not dict or not value or len(value) > 100000:
        raise ValueError("bounded nonempty ID/vector dictionary required")
    for item in value:
        integer(item, "item_id", 1)
    ids = sorted(value)
    dimension = len(value[ids[0]])
    if not 1 <= dimension <= 4096:
        raise ValueError("invalid vector dimension")
    if any(type(row) not in (list, tuple) or len(row) != dimension or
           any(type(v) not in (int, float) for v in row) for row in value.values()):
        raise ValueError("vectors must be same-dimensional finite non-bool numbers")
    matrix = np.asarray([value[i] for i in ids], dtype=np.float32)
    if not np.isfinite(matrix).all() or not np.all(np.abs(np.linalg.norm(matrix, axis=1) - 1) <= 1e-4):
        raise ValueError("all vectors must have unit L2 norm")
    return ids, np.ascontiguousarray(matrix)


class FaissIndex:
    def __init__(self, vectors, *, kind="hnsw", training_ids=None, seed=20261211):
        import faiss
        if faiss.__version__ != "1.16.1":
            raise RuntimeError("expected pinned faiss-cpu 1.16.1")
        if kind not in ("flat", "ivf", "hnsw"):
            raise ValueError("index kind must be flat, ivf or hnsw")
        integer(seed, "seed", 0, 2**31 - 1)
        self.ids, self.matrix = _matrix(vectors)
        self.positions = {item: i for i, item in enumerate(self.ids)}
        dimension = self.matrix.shape[1]
        faiss.omp_set_num_threads(1)
        started = time.perf_counter()
        details = {}
        if kind == "flat":
            self.index = faiss.IndexFlatIP(dimension)
        elif kind == "hnsw":
            self.index = faiss.IndexHNSWFlat(dimension, 16, faiss.METRIC_INNER_PRODUCT)
            self.index.hnsw.efConstruction = 80
            self.index.hnsw.efSearch = 64
            details.update(M=16, efConstruction=80, efSearch=64)
        else:
            if type(training_ids) not in (list, tuple) or not training_ids or len(set(training_ids)) != len(training_ids):
                raise ValueError("IVF requires unique explicit training-only item IDs")
            for item in training_ids:
                integer(item, "training item", 1)
                if item not in self.positions:
                    raise ValueError("IVF training item absent from index")
            training = self.matrix[[self.positions[i] for i in sorted(training_ids)]]
            nlist = max(1, min(32, len(training_ids) // 39))
            self.index = faiss.IndexIVFFlat(faiss.IndexFlatIP(dimension), dimension, nlist, faiss.METRIC_INNER_PRODUCT)
            self.index.cp.seed = seed
            self.index.train(training)
            self.index.nprobe = min(8, nlist)
            details.update(nlist=nlist, nprobe=self.index.nprobe, coarse_training_items=len(training_ids),
                           coarse_training_scope="explicit_train_items_only")
        self.index.add(self.matrix)
        self.faiss, self.kind = faiss, kind
        self.metadata = {"faiss_version": faiss.__version__, "kind": kind, "items": len(self.ids),
            "dimension": dimension, "metric": "normalized_inner_product", "threads": 1,
            "seed": seed, "parameters": details, "build_seconds": time.perf_counter() - started,
            "vectors_sha256": hashlib.sha256(self.matrix.astype('<f4').tobytes()).hexdigest(),
            "ids_sha256": hashlib.sha256(json.dumps(self.ids, separators=(',', ':')).encode()).hexdigest(),
            "static_catalog_assumption": True}

    def search(self, vector, k):
        integer(k, "k", 1, len(self.ids))
        if type(vector) not in (list, tuple) or len(vector) != self.matrix.shape[1] or any(type(v) not in (float, int) for v in vector):
            raise ValueError("query must be a numeric vector of the indexed dimension")
        query = np.asarray([vector], dtype=np.float32)
        if not np.isfinite(query).all() or abs(float(np.linalg.norm(query)) - 1) > 1e-4:
            raise ValueError("query must be unit normalized")
        # Flat searches all rows so boundary ties are resolved by numeric IDs.
        count = len(self.ids) if self.kind == "flat" else k
        started = time.perf_counter()
        distances, positions = self.index.search(query, count)
        elapsed = time.perf_counter() - started
        candidates = {self.ids[int(p)]: float(score) for score, p in zip(distances[0], positions[0]) if p >= 0}
        ranked = sorted(candidates, key=lambda item: (-candidates[item], item))[:k]
        return {"items": ranked, "scores": [candidates[i] for i in ranked], "search_seconds": elapsed,
                "requested": k, "returned": len(ranked)}

    def save(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=False)
        raw = self.faiss.serialize_index(self.index).tobytes()
        (directory / "index.faiss").write_bytes(raw)
        (directory / "ids.json").write_text(json.dumps(self.ids) + "\n", encoding="utf-8")
        metadata = dict(self.metadata, serialized_bytes=len(raw), index_sha256=hashlib.sha256(raw).hexdigest())
        (directory / "metadata.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        return metadata


def reciprocal_rank_fusion(routes, limit, offset=60):
    integer(limit, "limit", 1)
    integer(offset, "offset", 1)
    if type(routes) not in (tuple, list) or not routes:
        raise ValueError("at least one route required")
    scores = {}
    for route in routes:
        if type(route) not in (tuple, list) or len(set(route)) != len(route):
            raise ValueError("each route must contain unique IDs")
        for rank, item in enumerate(route, 1):
            integer(item, "route item", 1)
            scores[item] = scores.get(item, 0.0) + 1.0 / (offset + rank)
    return sorted(scores, key=lambda item: (-scores[item], item))[:limit]


def empirical_percentile(values, q):
    """Nearest-rank empirical percentile, not a worst-case guarantee."""
    import math
    if not values or not 0 < q <= 1 or any(not math.isfinite(v) or v < 0 for v in values):
        raise ValueError("nonempty finite latency list and q in (0,1] required")
    return sorted(values)[max(0, math.ceil(q * len(values)) - 1)]
