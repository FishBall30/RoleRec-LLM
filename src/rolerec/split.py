"""Global time split with deterministic, disjoint artificial item holdouts."""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
import hashlib
import json
from pathlib import Path

from .data import Dataset, Rating, integer


@dataclass(frozen=True, slots=True)
class SplitConfig:
    train_end: int
    val_end: int
    positive_threshold: int = 4
    seed: int = 20261206
    val_cold_count: int = 100
    test_cold_count: int = 100
    ks: tuple[int, ...] = (20, 50)

    def __post_init__(self) -> None:
        integer(self.train_end, "train_end")
        integer(self.val_end, "val_end")
        if self.train_end >= self.val_end:
            raise ValueError("train_end must be strictly before val_end")
        integer(self.positive_threshold, "positive_threshold", 1, 5)
        integer(self.seed, "seed", 0, 2**32 - 1)
        integer(self.val_cold_count, "val_cold_count", 0)
        integer(self.test_cold_count, "test_cold_count", 0)
        if type(self.ks) is not tuple or not self.ks:
            raise ValueError("ks must be a nonempty tuple")
        for k in self.ks:
            integer(k, "k", 1, 10000)
        if len(set(self.ks)) != len(self.ks):
            raise ValueError("ks must not contain duplicates")


def load_config(path: str | Path) -> SplitConfig:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    allowed = {f.name for f in fields(SplitConfig)}
    if (not isinstance(value, dict) or not {"train_end", "val_end"} <= set(value)
            or set(value) - allowed):
        raise ValueError("configuration has missing or unexpected fields")
    if "ks" in value:
        if not isinstance(value["ks"], list):
            raise ValueError("JSON ks must be an array")
        value["ks"] = tuple(value["ks"])
    return SplitConfig(**value)


@dataclass(frozen=True, slots=True)
class Split:
    train: tuple[Rating, ...]
    val: tuple[Rating, ...]
    test: tuple[Rating, ...]
    val_cold_ids: tuple[int, ...]
    test_cold_ids: tuple[int, ...]
    excluded: dict[str, tuple[Rating, ...]]


def select_cold_items(catalog_ids, config: SplitConfig) -> tuple[tuple[int, ...], tuple[int, ...]]:
    ids = list(catalog_ids)
    for item_id in ids:
        integer(item_id, "catalog item_id", 1)
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("catalog IDs must be nonempty and unique")
    if config.val_cold_count + config.test_cold_count >= len(ids):
        raise ValueError("cold holdouts must leave at least one non-holdout catalog item")
    ordered = sorted(ids, key=lambda item: (hashlib.sha256(f"{config.seed}:{item}".encode("ascii")).digest(), item))
    cut = config.val_cold_count
    return tuple(sorted(ordered[:cut])), tuple(sorted(ordered[cut:cut + config.test_cold_count]))


def build_split(dataset: Dataset, config: SplitConfig) -> Split:
    if not dataset.ratings or not dataset.movies:
        raise ValueError("dataset must be nonempty")
    if any(key != movie.item_id for key, movie in dataset.movies.items()):
        raise ValueError("catalog key disagrees with movie ID")
    val_cold, test_cold = select_cold_items(dataset.movies, config)
    val_set, test_set = set(val_cold), set(test_cold)
    all_cold = val_set | test_set
    groups: dict[str, list[Rating]] = {name: [] for name in
        ("train", "val", "test", "train_cold", "val_test_cold", "test_val_cold")}
    event_ids, identities = set(), set()
    for event in dataset.ratings:
        if not isinstance(event, Rating):
            raise ValueError("dataset ratings must contain Rating objects")
        identity = (event.user_id, event.item_id, event.timestamp)
        if event.event_id != f"{event.user_id}:{event.item_id}:{event.timestamp}":
            raise ValueError("event_id must match the canonical user:item:timestamp identity")
        if event.event_id in event_ids or identity in identities:
            raise ValueError("duplicate event ID or user/item/timestamp identity")
        if event.item_id not in dataset.movies:
            raise ValueError("rating references an unknown catalog item")
        event_ids.add(event.event_id)
        identities.add(identity)
        if event.timestamp < config.train_end:
            name = "train_cold" if event.item_id in all_cold else "train"
        elif event.timestamp < config.val_end:
            name = "val_test_cold" if event.item_id in test_set else "val"
        else:
            name = "test_val_cold" if event.item_id in val_set else "test"
        groups[name].append(event)
    ordered = {name: tuple(sorted(rows, key=lambda e: (e.timestamp, e.user_id, e.item_id, e.event_id)))
               for name, rows in groups.items()}
    return Split(ordered["train"], ordered["val"], ordered["test"], val_cold, test_cold,
                 {name: ordered[name] for name in ("train_cold", "val_test_cold", "test_val_cold")})


def split_summary(dataset: Dataset, split: Split, config: SplitConfig) -> dict:
    train_items = {e.item_id for e in split.train}
    train_users = {e.user_id for e in split.train}
    retained = {name: len(getattr(split, name)) for name in ("train", "val", "test")}
    excluded = {name: len(rows) for name, rows in split.excluded.items()}
    return {"schema_version": 1, "config": asdict(config),
            "raw_counts": dataset.raw_counts, "duplicates_removed": dataset.duplicates_removed,
            "unique_events": len(dataset.ratings), "catalog_items": len(dataset.movies),
            "retained": retained, "excluded": excluded,
            "accounting_balanced": sum(retained.values()) + sum(excluded.values()) == len(dataset.ratings),
            "train_users": len(train_users), "train_items": len(train_items),
            "cold_counts": {"val": len(split.val_cold_ids), "test": len(split.test_cold_ids)},
            "checks": {"cold_sets_disjoint": not set(split.val_cold_ids) & set(split.test_cold_ids),
                       "no_cold_train_interactions": not train_items & (set(split.val_cold_ids) | set(split.test_cold_ids)),
                       "train_precedes_validation": all(e.timestamp < config.train_end for e in split.train),
                       "validation_in_window": all(config.train_end <= e.timestamp < config.val_end for e in split.val),
                       "test_in_window": all(e.timestamp >= config.val_end for e in split.test)}}


def write_split_manifest(directory: Path, dataset: Dataset, split: Split, config: SplitConfig) -> dict:
    """Write reconstructible ID lists. Real-data outputs belong in ignored storage."""
    directory.mkdir(parents=True, exist_ok=False)
    for name in ("train", "val", "test"):
        with (directory / f"{name}.ids.txt").open("x", encoding="utf-8", newline="\n") as stream:
            for event in getattr(split, name):
                stream.write(event.event_id + "\n")
    for name, rows in split.excluded.items():
        (directory / f"excluded.{name}.ids.txt").write_text("".join(e.event_id + "\n" for e in rows), encoding="utf-8", newline="\n")
    (directory / "cold_items.json").write_text(json.dumps(
        {"val": split.val_cold_ids, "test": split.test_cold_ids}, indent=2) + "\n", encoding="utf-8", newline="\n")
    summary = split_summary(dataset, split, config)
    summary["files_sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in sorted(directory.iterdir()) if p.is_file()}
    (directory / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    return summary
