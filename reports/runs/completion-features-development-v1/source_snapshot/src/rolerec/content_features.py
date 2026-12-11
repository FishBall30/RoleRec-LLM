"""Frozen local BGE content encoding; no interactions or target labels are inputs."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from .data import Movie, integer

MAX_ITEMS = 100_000
MAX_TEXT_CHARS = 4096
MAX_LENGTH = 128
BATCH_SIZE = 32


def canonical(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')


def movie_text(movie: Movie) -> str:
    if type(movie) is not Movie:
        raise ValueError('content input must be Movie metadata, never rating events')
    text = f'Title: {movie.title.strip()}. Genres: {", ".join(sorted(movie.genres))}.'
    if len(text) > MAX_TEXT_CHARS or any(ord(char) < 32 for char in text):
        raise ValueError('movie text exceeds the size bound or contains control characters')
    return text


def catalog_texts(movies: dict[int, Movie]) -> list[list]:
    if type(movies) is not dict or not 1 <= len(movies) <= MAX_ITEMS:
        raise ValueError('catalog must be a nonempty bounded dictionary')
    for item, movie in movies.items():
        integer(item, 'item_id', 1)
        if type(movie) is not Movie or item != movie.item_id:
            raise ValueError('catalog key and movie identity differ')
    return [[item, movie_text(movies[item])] for item in sorted(movies)]


def encode_texts(tokenizer, model, texts: list[str], *, batch_size=BATCH_SIZE,
                 max_length=MAX_LENGTH) -> tuple[list[list[float]], list[int]]:
    """CLS pooling plus L2 normalization, in fixed CPU/eager batches.

    Padding is masked by the tokenizer. Overlength input fails before inference;
    we never silently truncate a title and treat it as the complete source.
    """
    integer(batch_size, 'batch_size', 1, 256)
    integer(max_length, 'max_length', 2, 512)
    if (type(texts) is not list or not 1 <= len(texts) <= MAX_ITEMS
            or any(type(t) is not str or not t.strip() or len(t) > MAX_TEXT_CHARS for t in texts)):
        raise ValueError('texts must be a bounded nonempty string list')
    reserved = set(tokenizer.all_special_tokens)
    if any(marker in text for marker in reserved if marker for text in texts):
        raise ValueError('text contains a tokenizer control token')
    lengths = []
    # Validate all lengths before doing any forward work or writing partial vectors.
    for start in range(0, len(texts), batch_size):
        tokenized = tokenizer(texts[start:start + batch_size], padding=False, truncation=False,
                              add_special_tokens=True)
        sizes = [len(ids) for ids in tokenized['input_ids']]
        if any(size < 2 or size > max_length for size in sizes):
            raise ValueError('text exceeds max_length; whole catalog encoding rejected')
        lengths.extend(sizes)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    model.to(device='cpu', dtype=torch.float32)
    model.eval()
    model.requires_grad_(False)
    vectors = []
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            batch = tokenizer(texts[start:start + batch_size], padding=True, truncation=False,
                              add_special_tokens=True, return_tensors='pt')
            output = model(**batch).last_hidden_state
            if output.ndim != 3 or output.shape[0] != len(batch['input_ids']):
                raise ValueError('encoder returned an invalid hidden state shape')
            pooled = output[:, 0, :].float()
            norms = pooled.norm(p=2, dim=-1)
            if not bool(torch.isfinite(pooled).all()) or bool((norms <= 1e-12).any()):
                raise ValueError('encoder returned nonfinite or zero CLS vectors')
            vectors.extend(F.normalize(pooled, p=2, dim=-1).cpu().tolist())
    if len(vectors) != len(texts):
        raise ValueError('encoder lost catalog rows')
    return vectors, lengths


def encode_catalog(movies: dict[int, Movie], model_dir, output_dir) -> dict:
    from .bge_assets import verify_bge_files, load_bge

    output = Path(output_dir)
    if output.exists():
        raise ValueError('feature output already exists; use a new directory')
    rows = catalog_texts(movies)
    assets_before = verify_bge_files(model_dir)
    tokenizer, model = load_bge(model_dir)
    vectors, lengths = encode_texts(tokenizer, model, [row[1] for row in rows])
    if any(len(vector) != 384 for vector in vectors):
        raise ValueError('the pinned BGE profile must output 384 dimensions')
    features = {row[0]: vector for row, vector in zip(rows, vectors)}
    feature_rows = [[item, features[item]] for item in sorted(features)]
    assets_after = verify_bge_files(model_dir)
    if assets_before != assets_after:
        raise ValueError('model assets changed during feature extraction')
    # Import constants only after the verified local asset loader is available.
    from .bge_assets import MODEL_ID, REVISION
    assets = Path(model_dir)
    asset_sha = {p.relative_to(assets).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in sorted(assets.rglob('*')) if p.is_file()}
    metadata = {
        'schema_version': 1,
        'encoder': {'model_id': MODEL_ID, 'revision': REVISION, 'pooling': 'cls',
                    'normalization': 'l2', 'dimension': 384, 'asset_sha256': asset_sha},
        'text_template_version': 'title-genres-v1',
        'catalog_text_sha256': hashlib.sha256(canonical(rows)).hexdigest(),
        'feature_sha256': hashlib.sha256(canonical(feature_rows)).hexdigest(),
        'feature_hash_format': 'canonical sorted [[integer_item_id,float_vector],...] UTF-8 JSON',
        'item_count': len(rows), 'model_frozen': True,
        'inference': {'device': 'cpu', 'dtype': 'float32', 'threads': 1, 'batch_size': BATCH_SIZE,
                      'max_length': MAX_LENGTH, 'truncation': False, 'attention_implementation': 'eager'},
        'token_length': {'min': min(lengths), 'max': max(lengths), 'truncated_items': 0},
        'versions': {name: importlib.metadata.version(name) for name in ('torch', 'transformers', 'tokenizers')},
        'scope': 'static catalog title/genres only; no interactions, fine-tuning, LLM expansion or image features',
        'temporal_limitation': 'modern pretrained text encoder postdates historical MovieLens events; not an as-of historical deployment replay',
    }
    output.mkdir(parents=True, exist_ok=False)
    (output / 'features.json').write_bytes(canonical(feature_rows) + b'\n')
    (output / 'catalog_texts.json').write_bytes(canonical(rows) + b'\n')
    (output / 'metadata.json').write_bytes(canonical(metadata) + b'\n')
    return {'features': features, 'metadata': metadata}
