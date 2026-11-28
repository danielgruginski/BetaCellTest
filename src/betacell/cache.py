"""Content-addressed ``.npz`` cache for expensive, deterministic results (Tier F trajectories, ensembles).

A key is the SHA-256 of everything the result depends on (``cache_key(MODEL_VERSION, profile, ...)``); a value is a
dict of numpy arrays. Files are written atomically (``*.tmp`` then rename), so concurrent workers and interrupted
runs never leave a partial entry. The cache holds no state in memory.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np

__all__ = ["cache_key", "default_cache_dir", "NpzCache"]

_ENV_VAR = "BETACELL_CACHE"


def _feed(h: "hashlib._Hash", obj: Any) -> None:
    """Feed a canonical byte representation of ``obj`` into ``h``."""
    if isinstance(obj, np.ndarray):
        arr = np.ascontiguousarray(obj)
        h.update(f"<nd {arr.dtype.str} {arr.shape}>".encode())
        h.update(arr.tobytes())
    elif isinstance(obj, (np.generic,)):
        _feed(h, obj.item())
    elif isinstance(obj, Mapping):
        h.update(b"<map>")
        for key in sorted(obj, key=str):
            _feed(h, str(key))
            _feed(h, obj[key])
        h.update(b"</map>")
    elif isinstance(obj, (list, tuple)):
        h.update(b"<seq>")
        for item in obj:
            _feed(h, item)
        h.update(b"</seq>")
    elif isinstance(obj, (str, int, float, bool)) or obj is None:
        h.update(json.dumps(obj, allow_nan=True).encode() + b";")
    elif isinstance(obj, bytes):
        h.update(b"<bytes>" + obj)
    else:
        raise TypeError(f"cannot hash object of type {type(obj).__name__} into a cache key")


def cache_key(*parts: Any) -> str:
    """SHA-256 hex key of ``parts`` (strings, numbers, None, bytes, numpy arrays, and lists / tuples / mappings of
    these). Mapping order does not matter; sequence order does."""
    h = hashlib.sha256()
    _feed(h, parts)
    return h.hexdigest()


def default_cache_dir() -> Path:
    """``$BETACELL_CACHE`` if set, else ``~/.cache/betacell``."""
    env = os.environ.get(_ENV_VAR)
    return Path(env) if env else Path.home() / ".cache" / "betacell"


class NpzCache:
    """Directory of ``<key[:2]>/<key>.npz`` files.

    >>> cache = NpzCache(tmp_dir)
    >>> key = cache_key(MODEL_VERSION, "tierF", glucose, rtol)
    >>> out = cache.get_or_compute(key, lambda: {"t_ms": t, "y": y})
    """

    def __init__(self, root: str | os.PathLike | None = None) -> None:
        self.root = Path(root) if root is not None else default_cache_dir()

    def path(self, key: str) -> Path:
        """File of ``key`` (it may not exist)."""
        if len(key) < 8 or not all(c in "0123456789abcdef" for c in key):
            raise ValueError("cache keys are lower-case hex digests (use cache_key)")
        return self.root / key[:2] / f"{key}.npz"

    def __contains__(self, key: str) -> bool:
        return self.path(key).is_file()

    def get(self, key: str) -> dict[str, np.ndarray] | None:
        """Arrays stored under ``key``, or None."""
        path = self.path(key)
        if not path.is_file():
            return None
        with np.load(path, allow_pickle=False) as data:
            return {name: data[name] for name in data.files}

    def put(self, key: str, arrays: Mapping[str, Any]) -> Path:
        """Store ``arrays`` (name -> array-like, no object arrays) under ``key`` atomically; returns the file."""
        path = self.path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        with open(tmp, "wb") as fh:
            np.savez_compressed(fh, **{name: np.asarray(value) for name, value in arrays.items()})
        os.replace(tmp, path)
        return path

    def get_or_compute(self, key: str, compute: Callable[[], Mapping[str, Any]]) -> dict[str, np.ndarray]:
        """Return the cached arrays of ``key``; on a miss call ``compute()``, store and return its result."""
        hit = self.get(key)
        if hit is not None:
            return hit
        self.put(key, compute())
        return self.get(key)  # re-read so hits and misses return identical types

    def clear(self) -> int:
        """Delete every cache file under the root; returns the number removed."""
        count = 0
        if self.root.is_dir():
            for path in self.root.glob("??/*.npz"):
                path.unlink()
                count += 1
        return count
