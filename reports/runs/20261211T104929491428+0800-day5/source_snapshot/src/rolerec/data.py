"""Strict MovieLens 1M format reader; no silent bad-line filtering."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re


def integer(value: object, name: str, minimum: int = 0, maximum: int = 2**63 - 1) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"{name} must be an integer in [{minimum}, {maximum}]")
    return value


@dataclass(frozen=True, slots=True)
class Rating:
    event_id: str
    user_id: int
    item_id: int
    rating: int
    timestamp: int

    def __post_init__(self) -> None:
        if type(self.event_id) is not str or not self.event_id or len(self.event_id) > 128:
            raise ValueError("event_id must be a nonempty string of at most 128 characters")
        integer(self.user_id, "user_id", 1)
        integer(self.item_id, "item_id", 1)
        integer(self.rating, "rating", 1, 5)
        integer(self.timestamp, "timestamp")


@dataclass(frozen=True, slots=True)
class Movie:
    item_id: int
    title: str
    genres: tuple[str, ...]

    def __post_init__(self) -> None:
        integer(self.item_id, "item_id", 1)
        if type(self.title) is not str or not self.title.strip():
            raise ValueError("title must be nonempty")
        if (type(self.genres) is not tuple or not self.genres
                or any(type(g) is not str or not g.strip() for g in self.genres)
                or len(set(self.genres)) != len(self.genres)):
            raise ValueError("genres must be a nonempty tuple of unique nonempty strings")


@dataclass(frozen=True, slots=True)
class Dataset:
    ratings: tuple[Rating, ...]
    movies: dict[int, Movie]
    raw_counts: dict[str, int]
    duplicates_removed: int


def _number(text: str, name: str, minimum: int, maximum: int = 2**63 - 1) -> int:
    if not re.fullmatch(r"[0-9]{1,19}", text):
        raise ValueError(f"{name} must contain decimal digits only")
    return integer(int(text), name, minimum, maximum)


def load_movielens(directory: str | Path) -> Dataset:
    """Exact event duplicates are counted; conflicting duplicates are rejected.

    Event identity is user/item/timestamp and is independent of input row order.
    Multiple timestamps for the same user/item are separate observed events.
    movies.dat uses Latin-1; ratings.dat contains ASCII decimal fields.
    """
    directory = Path(directory)
    movies: dict[int, Movie] = {}
    movie_lines = 0
    with (directory / "movies.dat").open(encoding="latin-1") as stream:
        for movie_lines, line in enumerate(stream, 1):
            try:
                fields = line.rstrip("\r\n").split("::")
                if len(fields) != 3:
                    raise ValueError("expected three :: separated fields")
                movie_id = _number(fields[0], "item_id", 1)
                movie = Movie(movie_id, fields[1], tuple(fields[2].split("|")))
                if movie_id in movies:
                    raise ValueError("duplicate movie ID")
                movies[movie_id] = movie
            except ValueError as exc:
                raise ValueError(f"movies.dat line {movie_lines}: {exc}") from exc
    ratings: dict[str, Rating] = {}
    rating_lines = duplicates = 0
    with (directory / "ratings.dat").open(encoding="ascii") as stream:
        for rating_lines, line in enumerate(stream, 1):
            try:
                fields = line.rstrip("\r\n").split("::")
                if len(fields) != 4:
                    raise ValueError("expected four :: separated fields")
                user_id = _number(fields[0], "user_id", 1)
                item_id = _number(fields[1], "item_id", 1)
                rating = _number(fields[2], "rating", 1, 5)
                timestamp = _number(fields[3], "timestamp", 0)
                if item_id not in movies:
                    raise ValueError("rating references an unknown movie")
                event_id = f"{user_id}:{item_id}:{timestamp}"
                event = Rating(event_id, user_id, item_id, rating, timestamp)
                previous = ratings.get(event_id)
                if previous is not None:
                    if previous != event:
                        raise ValueError("conflicting duplicate event")
                    duplicates += 1
                else:
                    ratings[event_id] = event
            except ValueError as exc:
                raise ValueError(f"ratings.dat line {rating_lines}: {exc}") from exc
    if not movies or not ratings:
        raise ValueError("dataset must contain at least one movie and one rating")
    return Dataset(tuple(ratings.values()), movies,
                   {"movies": movie_lines, "ratings": rating_lines}, duplicates)
