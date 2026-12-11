"""Encode actual frozen BGE/CLIP features for the predefined completion arms."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from rolerec.content_features import canonical, encode_catalog
from rolerec.data import load_movielens
from rolerec.multimodal import encode_enriched, encode_posters, fuse_features


def run(output, generations):
    output = output.resolve()
    if output == ROOT / 'data/processed' or not output.is_relative_to((ROOT / 'data/processed').resolve()):
        raise ValueError('all source-derived feature rows must remain in ignored data/processed')
    output.mkdir(parents=True, exist_ok=False)
    if hashlib.sha256(generations.read_bytes()).hexdigest() != 'caf01a13b3b877ba693ca9bfc2393caf8b1ed78540db422fbb9f84c57f1fa30c':
        raise ValueError('enrichment differs from the frozen 400-item formal artifact')
    data = load_movielens(ROOT / 'data/raw/ml-1m')
    pin = json.loads((ROOT / 'data/manifests/movielens-1m.json').read_text(encoding='utf-8'))
    for name in ('ratings.dat', 'movies.dat'):
        if hashlib.sha256((ROOT / 'data/raw/ml-1m' / name).read_bytes()).hexdigest() != pin['files'][name]['sha256']:
            raise ValueError('raw MovieLens hash differs')
    original = encode_catalog(data.movies, ROOT / 'artifacts/models/bge-small-en-v1.5', output / 'original')
    enriched = encode_enriched(data.movies, generations, ROOT / 'artifacts/models/bge-small-en-v1.5', output / 'enriched')
    posters = encode_posters(ROOT / 'artifacts/models/clip-vit-base-patch32-v2', ROOT / 'data/raw/commons-posters', output / 'posters')
    fused = fuse_features(enriched['features'], posters['features'])
    folder = output / 'multimodal'; folder.mkdir()
    rows = sorted(fused.items())
    metadata = {'schema_version': 1, 'dimension': 897, 'catalog_count': len(rows),
        'text': enriched['metadata'], 'images': posters['metadata'], 'image_coverage': len(posters['features']) / len(rows),
        'fusion': 'L2(concat(unit_BGE384, unit_CLIP512_or_zeros, image_available_bit))',
        'feature_sha256': hashlib.sha256(canonical(rows)).hexdigest()}
    (folder / 'features.json').write_bytes(canonical(rows) + b'\n')
    (folder / 'metadata.json').write_bytes(canonical(metadata) + b'\n')
    summary = {'schema_version': 1, 'catalog_count': len(rows), 'original': original['metadata'],
               'enriched': enriched['metadata'], 'posters': posters['metadata'], 'multimodal': metadata}
    (output / 'summary.json').write_bytes(canonical(summary) + b'\n')
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--generations', type=Path, required=True)
    args = parser.parse_args()
    try:
        print(json.dumps(run(args.output, args.generations), ensure_ascii=False, indent=2, allow_nan=False))
    except (ValueError, OSError, RuntimeError, TypeError) as exc:
        print(type(exc).__name__ + ': ' + str(exc), file=sys.stderr)
        raise SystemExit(2)
