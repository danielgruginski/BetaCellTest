"""Storage of a screen run (SPEC 7.5 "Storage", 7.9): tables, chunk part files, manifest, result hash.

Tables are Parquet via ``pyarrow`` if it is importable, else gzip CSV with the same schema; callers address a table
by its *stem* (path without extension) and never see the format. Every file is written atomically (``*.tmp`` then
rename), so an interrupted run or two concurrent workers never leave a partial file (resume, test N08).

CSV fallback: the header carries the column kind (``name:f`` float, ``:i`` integer, ``:b`` bool, ``:s`` string,
``:l`` list of strings as JSON), floats are written with the shortest round-trip representation; reading restores
exactly the frame Parquet would give. Integers are stored as int64 in both formats.

Layout of ``runs/<run_id>/``::

    manifest.json
    plan/<stage>.parquet                 one row per (genotype, member) of the stage, with its parameter-row key
    parts/<stage>/part-00000.parquet     results of chunk 0 (one row per distinct parameter row)
    members, draws, genotypes, evals, epistasis, summary, modules, controls, failing_sets, confirmation (.parquet)
"""
from __future__ import annotations

import gzip
import hashlib
import importlib.metadata
import importlib.util
import io
import json
import os
import platform
import subprocess
import time
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from .. import rng as _rng
from ..config import ScreenConfig, config_hash, config_to_dict, run_id
from ..params import ParamRegistry, data_path, model_version
from ..provenance import EQUATIONS_VERSION

__all__ = ["FORMATS", "TABLES", "default_format", "table_path", "table_exists", "write_table", "read_table",
           "frame_hash", "RunStore", "build_manifest", "sha256_of_data"]

FORMATS: tuple[str, ...] = ("parquet", "csv")
_SUFFIX = {"parquet": ".parquet", "csv": ".csv.gz"}
#: Run-level tables of SPEC 7.9 (``failing_sets`` holds the minimal failing sets of 7.3 item 4, ``confirmation``
#: the hits re-evaluated at the confirmation numerics of 7.8).
TABLES: tuple[str, ...] = ("members", "draws", "genotypes", "evals", "epistasis", "summary", "modules", "controls",
                           "failing_sets", "confirmation")
MANIFEST = "manifest.json"


def default_format() -> str:
    """``"parquet"`` if ``pyarrow`` is importable, else ``"csv"`` (SPEC 7.5)."""
    return "parquet" if importlib.util.find_spec("pyarrow") is not None else "csv"


def _file(stem: str | os.PathLike, fmt: str) -> Path:
    stem = Path(stem)
    return stem.with_name(stem.name + _SUFFIX[fmt])


def table_path(stem: str | os.PathLike) -> Path | None:
    """The existing file of a table stem (Parquet preferred), or None."""
    for fmt in FORMATS:
        path = _file(stem, fmt)
        if path.is_file():
            return path
    return None


def table_exists(stem: str | os.PathLike) -> bool:
    return table_path(stem) is not None


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    with open(tmp, "wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _is_list(value: Any) -> bool:
    return isinstance(value, (list, tuple, np.ndarray))


def _kind(series: pd.Series) -> str:
    """Column kind: f float, i integer, b bool, s string, l list of strings."""
    dtype = series.dtype
    if pd.api.types.is_bool_dtype(dtype):
        return "b"
    if pd.api.types.is_integer_dtype(dtype):
        return "i"
    if pd.api.types.is_float_dtype(dtype):
        return "f"
    if dtype == object and any(_is_list(v) for v in series.to_numpy()):
        return "l"
    return "s"


def _normalise(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str]]:
    """Canonical dtypes for storage: float64, int64, bool, str, list[str]; a clean RangeIndex."""
    out: dict[str, Any] = {}
    kinds: dict[str, str] = {}
    for name in df.columns:
        if not isinstance(name, str) or ":" in name:
            raise ValueError(f"column names must be strings without ':' (got {name!r})")
        col = df[name]
        kind = _kind(col)
        if kind == "f":
            out[name] = col.to_numpy(dtype=np.float64)
        elif kind == "i":
            out[name] = col.to_numpy(dtype=np.int64)
        elif kind == "b":
            out[name] = col.to_numpy(dtype=bool)
        elif kind == "l":
            out[name] = pd.Series([[str(x) for x in v] if _is_list(v) else [] for v in col.to_numpy()],
                                  dtype=object)
        else:
            if col.isna().any():
                raise ValueError(f"string column {name!r} has missing values; use '' instead")
            out[name] = col.astype(str).to_numpy(dtype=object)
        kinds[name] = kind
    return pd.DataFrame(out, columns=list(df.columns)), kinds


def write_table(df: pd.DataFrame, stem: str | os.PathLike, *, fmt: str | None = None) -> Path:
    """Write ``df`` atomically as ``<stem>.parquet`` or ``<stem>.csv.gz``; returns the file. A stale file of the
    other format is removed so that a stem always names one table."""
    fmt = default_format() if fmt is None else fmt
    if fmt not in FORMATS:
        raise ValueError(f"format {fmt!r} is not one of {FORMATS}")
    frame, kinds = _normalise(df)
    if fmt == "parquet":
        import pyarrow as pa
        import pyarrow.parquet as pq

        arrays, names = [], []
        for name, kind in kinds.items():
            values = frame[name].to_numpy()
            if kind == "l":
                arrays.append(pa.array(list(values), type=pa.list_(pa.string())))
            elif kind == "s":
                arrays.append(pa.array(list(values), type=pa.string()))
            else:
                arrays.append(pa.array(values))
            names.append(name)
        buf = io.BytesIO()
        pq.write_table(pa.Table.from_arrays(arrays, names=names), buf)
        data = buf.getvalue()
    else:
        text = frame.copy()
        for name, kind in kinds.items():
            if kind == "l":
                text[name] = [json.dumps(list(v)) for v in frame[name]]
            elif kind == "f":
                text[name] = [repr(float(v)) for v in frame[name].to_numpy()]
        text.columns = [f"{name}:{kinds[name]}" for name in frame.columns]
        raw = io.BytesIO()
        with gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gz:
            gz.write(text.to_csv(index=False).encode("utf-8"))
        data = raw.getvalue()
    path = _file(stem, fmt)
    _atomic_write(path, data)
    for other in FORMATS:
        if other != fmt:
            _file(stem, other).unlink(missing_ok=True)
    return path


def read_table(stem: str | os.PathLike) -> pd.DataFrame:
    """Read the table of a stem written by :func:`write_table` (either format); list columns hold Python lists."""
    path = table_path(stem)
    if path is None:
        raise FileNotFoundError(f"no table at {stem} (.parquet or .csv.gz)")
    if path.name.endswith(_SUFFIX["parquet"]):
        import pyarrow as pa
        import pyarrow.parquet as pq

        table = pq.read_table(path)
        out: dict[str, Any] = {}
        for name, column in zip(table.column_names, table.columns):
            if pa.types.is_list(column.type):
                out[name] = pd.Series(column.to_pylist(), dtype=object)
            elif pa.types.is_string(column.type) or pa.types.is_large_string(column.type):
                out[name] = np.array(column.to_pylist(), dtype=object)
            else:
                out[name] = column.to_numpy()
        return pd.DataFrame(out, columns=table.column_names)
    raw = pd.read_csv(path, dtype=str, keep_default_na=False, compression="gzip")
    out = {}
    for header in raw.columns:
        name, _, kind = header.rpartition(":")
        values = raw[header].to_numpy(dtype=object)
        if kind == "f":
            out[name] = np.array([float(v) for v in values], dtype=np.float64)
        elif kind == "i":
            out[name] = np.array([int(v) for v in values], dtype=np.int64)
        elif kind == "b":
            out[name] = np.array([v == "True" for v in values], dtype=bool)
        elif kind == "l":
            out[name] = pd.Series([json.loads(v) for v in values], dtype=object)
        elif kind == "s":
            out[name] = values
        else:
            raise ValueError(f"{path}: column header {header!r} has no kind suffix")
    return pd.DataFrame(out)


def frame_hash(df: pd.DataFrame, *, exclude: Iterable[str] = ()) -> str:
    """SHA-256 of a frame's content: columns in name order, rows in the given order, floats bitwise.

    Independent of the storage format and of pandas dtypes of equal content. ``exclude`` names columns that are
    not results (``wall_ms``).
    """
    frame, kinds = _normalise(df.drop(columns=[c for c in exclude if c in df.columns]))
    h = hashlib.sha256()
    h.update(f"rows={len(frame)}".encode())
    for name in sorted(kinds):
        kind = kinds[name]
        h.update(f"|{name}:{kind}|".encode())
        values = frame[name].to_numpy()
        if kind == "f":
            h.update(np.ascontiguousarray(values, dtype="<f8").tobytes())
        elif kind == "i":
            h.update(np.ascontiguousarray(values, dtype="<i8").tobytes())
        elif kind == "b":
            h.update(np.ascontiguousarray(values, dtype=np.uint8).tobytes())
        elif kind == "l":
            h.update("\x1e".join("\x1f".join(v) for v in values).encode("utf-8"))
        else:
            h.update("\x1e".join(values.tolist()).encode("utf-8"))
    return h.hexdigest()


# ---------------------------------------------------------------------------------------------------------------------
# run directory
# ---------------------------------------------------------------------------------------------------------------------
class RunStore:
    """File access to one run directory. Holds no state besides the root and the table format."""

    def __init__(self, root: str | os.PathLike, fmt: str | None = None) -> None:
        self.root = Path(root)
        self.fmt = default_format() if fmt is None else fmt
        if self.fmt not in FORMATS:
            raise ValueError(f"format {self.fmt!r} is not one of {FORMATS}")

    # ---- run-level tables
    def stem(self, name: str) -> Path:
        return self.root / name

    def has(self, name: str) -> bool:
        return table_exists(self.stem(name))

    def write(self, name: str, df: pd.DataFrame) -> Path:
        return write_table(df, self.stem(name), fmt=self.fmt)

    def read(self, name: str) -> pd.DataFrame:
        return read_table(self.stem(name))

    # ---- plans and chunk parts
    def plan_stem(self, stage: str) -> Path:
        return self.root / "plan" / stage

    def has_plan(self, stage: str) -> bool:
        return table_exists(self.plan_stem(stage))

    def write_plan(self, stage: str, df: pd.DataFrame) -> Path:
        return write_table(df, self.plan_stem(stage), fmt=self.fmt)

    def read_plan(self, stage: str) -> pd.DataFrame:
        return read_table(self.plan_stem(stage))

    def part_stem(self, stage: str, index: int) -> Path:
        return self.root / "parts" / stage / f"part-{int(index):05d}"

    def has_part(self, stage: str, index: int) -> bool:
        return table_exists(self.part_stem(stage, index))

    def write_part(self, stage: str, index: int, df: pd.DataFrame) -> Path:
        return write_table(df, self.part_stem(stage, index), fmt=self.fmt)

    def read_part(self, stage: str, index: int) -> pd.DataFrame:
        return read_table(self.part_stem(stage, index))

    def missing_parts(self, stage: str, n_chunks: int) -> list[int]:
        return [i for i in range(n_chunks) if not self.has_part(stage, i)]

    def clean_tmp(self) -> int:
        """Remove ``*.tmp`` leftovers of an interrupted run; returns the number removed."""
        count = 0
        if self.root.is_dir():
            for path in self.root.rglob("*.tmp"):
                path.unlink(missing_ok=True)
                count += 1
        return count

    # ---- manifest
    @property
    def manifest_path(self) -> Path:
        return self.root / MANIFEST

    def read_manifest(self) -> dict[str, Any] | None:
        if not self.manifest_path.is_file():
            return None
        return json.loads(self.manifest_path.read_text(encoding="utf-8"))

    def write_manifest(self, manifest: Mapping[str, Any]) -> Path:
        text = json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False, default=_json_default)
        _atomic_write(self.manifest_path, (text + "\n").encode("utf-8"))
        return self.manifest_path

    def update_manifest(self, **fields: Any) -> dict[str, Any]:
        """Merge ``fields`` into the manifest (e.g. the acceptance scoreboard added by the campaign unit)."""
        manifest = self.read_manifest() or {}
        manifest.update(fields)
        self.write_manifest(manifest)
        return manifest


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (set, frozenset, tuple)):
        return sorted(obj) if isinstance(obj, (set, frozenset)) else list(obj)
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"cannot write {type(obj).__name__} into the manifest")


# ---------------------------------------------------------------------------------------------------------------------
# manifest content (SPEC 7.9)
# ---------------------------------------------------------------------------------------------------------------------
def sha256_of_data(*parts: str, suffixes: Sequence[str] = (".yaml", ".toml")) -> dict[str, str]:
    """SHA-256 of every data file under ``betacell/data/<parts>`` (catalog, targets): ``{relative path: hex}``."""
    root = data_path(*parts)
    out: dict[str, str] = {}
    if not root.is_dir():
        return out
    for entry in sorted(root.iterdir(), key=lambda e: e.name):
        if entry.is_file() and entry.name.endswith(tuple(suffixes)):
            out["/".join((*parts, entry.name))] = hashlib.sha256(entry.read_bytes()).hexdigest()
    return out


def _git_state() -> dict[str, Any]:
    """Commit and dirty flag of the source checkout (read-only git calls); None values outside a checkout."""
    here = Path(__file__).resolve().parent

    def run(*args: str) -> str | None:
        try:
            done = subprocess.run(["git", "--no-optional-locks", "-C", str(here), *args], capture_output=True,
                                  text=True, timeout=10, check=False)
        except (OSError, subprocess.SubprocessError):
            return None
        return done.stdout.strip() if done.returncode == 0 else None

    commit = run("rev-parse", "HEAD")
    status = run("status", "--porcelain") if commit is not None else None
    return {"commit": commit, "dirty": None if status is None else bool(status)}


def _versions() -> dict[str, str]:
    out = {"python": platform.python_version()}
    for name in ("betacell", "numpy", "scipy", "pandas", "pyarrow", "pyyaml", "matplotlib"):
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = "not installed"
    return out


def build_manifest(cfg: ScreenConfig, registry: ParamRegistry, **extra: Any) -> dict[str, Any]:
    """Manifest of SPEC 7.9: config verbatim, config hash, MODEL_VERSION, git commit + dirty flag, package
    versions, SHA-256 of registry, profiles, catalog and targets, seeds. ``extra`` adds run-specific entries
    (backend fingerprint, stage records, timings, result hash) and replaces the placeholders ``scoreboard`` (the
    acceptance scoreboard, ``Scoreboard.to_dict()``) and ``acceptance`` (verdict of the screen gate of SPEC 9 and
    the override it ran under), which the screen runner fills when it creates the run directory."""
    manifest: dict[str, Any] = {
        "schema": 1,
        "run_id": run_id(cfg),
        "config": config_to_dict(cfg),
        "config_hash": config_hash(cfg),
        "model_version": model_version(),
        "equations_version": EQUATIONS_VERSION,
        "profile": cfg.run.profile,
        "git": _git_state(),
        "versions": _versions(),
        "sha256": {
            "registry": dict(registry.sources),
            "catalog": sha256_of_data("genes"),
            "targets": sha256_of_data("validation"),
            "environments": hashlib.sha256(data_path("environments.toml").read_bytes()).hexdigest(),
        },
        "seeds": {"run": cfg.run.seed, "streams": list(_rng.STREAMS)},
        "scoreboard": None,
        "acceptance": None,
        "created_unix": time.time(),
    }
    manifest.update(extra)
    return manifest
