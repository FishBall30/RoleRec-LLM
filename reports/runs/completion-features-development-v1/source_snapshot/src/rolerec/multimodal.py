"""Frozen licensed-poster CLIP and auditable local-LLM text features."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from .content_features import canonical, catalog_texts, encode_texts
from .local_llm import parse_enrichment, enrichment_messages

ROOT = Path(__file__).resolve().parents[2]


def verify_clip(directory):
    directory = Path(directory)
    manifest = json.loads((ROOT / 'data/manifests/clip-vit-base-patch32.json').read_text(encoding='utf-8'))
    hashes = {}
    for row in manifest['files']:
        path = directory / row['path']
        if path.stat().st_size != row['size_bytes']:
            raise ValueError('CLIP asset size differs: ' + row['path'])
        digest = hashlib.sha256()
        blob = hashlib.sha1(b'blob ' + str(row['size_bytes']).encode() + b'\0')
        with path.open('rb') as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(chunk)
                blob.update(chunk)
        if ((row['sha256'] and digest.hexdigest() != row['sha256']) or
                (row['git_blob_sha1'] and blob.hexdigest() != row['git_blob_sha1'])):
            raise ValueError('CLIP official hash differs: ' + row['path'])
        hashes[row['path']] = digest.hexdigest()
    return manifest, hashes


def enrichment_texts(movies, generation_path):
    """Use only actually accepted output; failed generations keep original text."""
    base = dict(catalog_texts(movies))
    seen, accepted, failures = set(), 0, 0
    for line in Path(generation_path).read_text(encoding='utf-8').splitlines():
        row = json.loads(line)
        item = row['item_id']
        if type(item) is not int or item not in base or item in seen:
            raise ValueError('unknown/duplicate enrichment item')
        seen.add(item)
        if row['call']['messages'] != enrichment_messages(movies[item]):
            raise ValueError('generation prompt differs from title/genres-only protocol')
        # Parse the actual response again, not a hand-edited accepted field.
        try:
            value = parse_enrichment(row['call']['raw_text'])
        except ValueError:
            failures += 1
            continue
        base[item] += ' Model-inferred hypotheses (not verified film facts): ' + '; '.join(
            key + ': ' + value[key] for key in ('tone', 'audience_preference', 'recommendation_hook')) + '.'
        accepted += 1
    return [[item, base[item]] for item in sorted(base)], {
        'selected_items': len(seen), 'accepted_items': accepted, 'failed_items_using_original_text': failures,
        'catalog_items': len(base), 'generation_sha256': hashlib.sha256(Path(generation_path).read_bytes()).hexdigest(),
        'human_semantic_review': 'pending', 'generated_text_is_ground_truth': False}


def encode_enriched(movies, generation_path, model_dir, output_dir):
    from .bge_assets import load_bge, verify_bge_files
    output = Path(output_dir)
    if output.exists():
        raise ValueError('feature output exists')
    rows, audit = enrichment_texts(movies, generation_path)
    before = verify_bge_files(model_dir)
    tokenizer, model = load_bge(model_dir)
    vectors, lengths = encode_texts(tokenizer, model, [row[1] for row in rows], max_length=128)
    if before != verify_bge_files(model_dir):
        raise ValueError('BGE assets changed')
    features = {row[0]: vector for row, vector in zip(rows, vectors)}
    metadata = {'schema_version': 1, 'encoding': 'frozen_BGE_small_en_v1.5_CLS_L2',
        'dimension': 384, 'max_length': 128, 'token_length_min': min(lengths), 'token_length_max': max(lengths),
        'truncation': False, 'enrichment': audit, 'asset_sha256': before,
        'text_sha256': hashlib.sha256(canonical(rows)).hexdigest(),
        'feature_sha256': hashlib.sha256(canonical(sorted(features.items()))).hexdigest()}
    output.mkdir(parents=True)
    (output / 'features.json').write_bytes(canonical(sorted(features.items())) + b'\n')
    (output / 'catalog_texts.json').write_bytes(canonical(rows) + b'\n')
    (output / 'metadata.json').write_bytes(canonical(metadata) + b'\n')
    return {'features': features, 'metadata': metadata}


def encode_posters(model_dir, image_dir, output_dir):
    import torch
    from torch.nn.functional import normalize
    from PIL import Image
    from transformers import CLIPImageProcessor, CLIPModel
    output = Path(output_dir)
    if output.exists():
        raise ValueError('poster feature output exists')
    manifest, before = verify_clip(model_dir)
    source = json.loads((ROOT / 'data/manifests/commons-posters.json').read_text(encoding='utf-8'))
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    # The old official checkpoint has no safetensors. Only the exact LFS-pinned
    # bytes are accepted; PyTorch's restricted weights-only deserializer is used.
    model = CLIPModel.from_pretrained(str(model_dir), local_files_only=True,
        trust_remote_code=False, weights_only=True, use_safetensors=False,
        attn_implementation='eager', dtype=torch.float32).cpu().eval().requires_grad_(False)
    processor = CLIPImageProcessor.from_pretrained(str(model_dir), local_files_only=True)
    features, inputs = {}, []
    with torch.inference_mode():
        for row in sorted(source['files'], key=lambda value: value['item_id']):
            path = Path(image_dir) / row['path']
            data = path.read_bytes()
            if len(data) != row['size_bytes'] or hashlib.sha256(data).hexdigest() != row['sha256']:
                raise ValueError('poster differs from licensed source manifest')
            with Image.open(path) as source_image:
                if source_image.size != (row['width'], row['height']):
                    raise ValueError('poster decoded dimensions disagree')
                image = source_image.convert('RGB')
                pixels = processor(images=image, return_tensors='pt')['pixel_values']
            vector = model.get_image_features(pixel_values=pixels)
            if not torch.is_tensor(vector) or vector.shape != (1, 512) or not torch.isfinite(vector).all():
                raise ValueError('invalid real CLIP output')
            features[row['item_id']] = normalize(vector, dim=-1)[0].tolist()
            inputs.append({'item_id': row['item_id'], 'source_sha256': row['sha256'],
                           'decoded_width': row['width'], 'decoded_height': row['height']})
    if before != verify_clip(model_dir)[1]:
        raise ValueError('CLIP assets changed')
    metadata = {'schema_version': 1, 'model_id': manifest['model_id'], 'revision': manifest['revision'],
        'asset_sha256': before, 'loaded': True, 'frozen': True, 'device': 'cpu', 'dtype': 'float32',
        'threads': 1, 'dimension': 512, 'normalization': 'L2', 'image_count': len(features),
        'image_role': 'public-domain historical film posters', 'human_match_review': 'pending',
        'preprocessing': processor.to_dict(), 'input_sha256': hashlib.sha256(canonical(inputs)).hexdigest(),
        'feature_sha256': hashlib.sha256(canonical(sorted(features.items()))).hexdigest(),
        'scope': '16 actual posters; incomplete and biased catalog coverage, no fabricated images'}
    output.mkdir(parents=True)
    for name, value in [('features.json', sorted(features.items())), ('inputs.json', inputs), ('metadata.json', metadata)]:
        (output / name).write_bytes(canonical(value) + b'\n')
    return {'features': features, 'metadata': metadata}


def fuse_features(text, images):
    """Unit-normalized concat: text384 + image512 + explicit availability bit."""
    if not set(images).issubset(text):
        raise ValueError('image ID outside text catalog')
    result = {}
    for item, vector in text.items():
        if len(vector) != 384:
            raise ValueError('text dimension must be 384')
        image = images.get(item, [0.] * 512)
        if len(image) != 512:
            raise ValueError('image dimension must be 512')
        values = [*vector, *image, float(item in images)]
        if any(type(v) not in (int, float) or not math.isfinite(v) for v in values):
            raise ValueError('nonfinite feature')
        norm = math.hypot(*values)
        if not norm:
            raise ValueError('zero multimodal feature')
        result[item] = [v / norm for v in values]
    return result
