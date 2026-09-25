"""Safe, atomic persistence primitives for the factor-graph sampler.

The graph sampler owns the checkpoint schema.  This module deliberately knows
nothing about model or state classes: it serializes a JSON-compatible record
plus NumPy arrays without pickle or executable objects.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Mapping
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np


def _pack(value: Any, arrays: dict[str, np.ndarray]) -> Any:
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            raise TypeError("checkpoint arrays cannot have object dtype")
        key = f"array_{len(arrays):06d}"
        arrays[key] = np.asarray(value)
        return {"$array": key}
    if isinstance(value, np.generic):
        return value.item()
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if np.isnan(value):
            return {"$float": "nan"}
        if np.isposinf(value):
            return {"$float": "+inf"}
        if np.isneginf(value):
            return {"$float": "-inf"}
        return value
    if isinstance(value, tuple):
        return {"$tuple": [_pack(item, arrays) for item in value]}
    if isinstance(value, list):
        return [_pack(item, arrays) for item in value]
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise TypeError("checkpoint mapping keys must be strings")
        return {"$mapping": [[key, _pack(item, arrays)] for key, item in value.items()]}
    raise TypeError(f"unsupported checkpoint value {type(value).__name__}")


def _unpack(value: Any, arrays: Mapping[str, np.ndarray]) -> Any:
    if isinstance(value, list):
        return [_unpack(item, arrays) for item in value]
    if isinstance(value, dict):
        if set(value) == {"$array"}:
            key = value["$array"]
            if not isinstance(key, str) or key not in arrays:
                raise ValueError(f"checkpoint is missing array {key!r}")
            # ``np.load`` has already materialized each compressed member.
            # Returning that owned array avoids a second full checkpoint copy;
            # it remains valid after the archive itself is closed.
            return arrays[key]
        if set(value) == {"$tuple"}:
            return tuple(_unpack(item, arrays) for item in value["$tuple"])
        if set(value) == {"$float"}:
            label = value["$float"]
            try:
                return {
                    "nan": float("nan"),
                    "+inf": float("inf"),
                    "-inf": -float("inf"),
                }[label]
            except (KeyError, TypeError) as error:
                raise ValueError("invalid checkpoint floating-point tag") from error
        if set(value) == {"$mapping"}:
            items = value["$mapping"]
            if not isinstance(items, list):
                raise ValueError("invalid checkpoint mapping tag")
            output: dict[str, Any] = {}
            for item in items:
                if (
                    not isinstance(item, list)
                    or len(item) != 2
                    or not isinstance(item[0], str)
                    or item[0] in output
                ):
                    raise ValueError("invalid checkpoint mapping item")
                output[item[0]] = _unpack(item[1], arrays)
            return output
        raise ValueError("checkpoint contains an unknown tagged object")
    return value


def record_digest(record: Mapping[str, Any]) -> str:
    """Hash every serialized value in a checkpoint record."""

    arrays: dict[str, np.ndarray] = {}
    packed = _pack(dict(record), arrays)
    manifest = json.dumps(
        packed,
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    hasher = sha256(manifest)
    for key in sorted(arrays):
        array = np.ascontiguousarray(arrays[key])
        hasher.update(key.encode())
        hasher.update(array.dtype.str.encode())
        hasher.update(str(array.shape).encode())
        hasher.update(array.view(np.uint8))
    return hasher.hexdigest()


def save_record(path: str | Path, record: Mapping[str, Any]) -> None:
    """Atomically save one non-executable checkpoint record."""

    arrays: dict[str, np.ndarray] = {}
    manifest = json.dumps(
        _pack(dict(record), arrays),
        sort_keys=True,
        separators=(",", ":"),
    )
    save_npz(path, {"manifest": np.asarray(manifest), **arrays})


def load_record(path: str | Path) -> dict[str, Any]:
    """Load a checkpoint written by :func:`save_record` without pickle."""

    with np.load(Path(path), allow_pickle=False) as archive:
        if "manifest" not in archive.files:
            raise ValueError("checkpoint has no manifest")
        raw = np.asarray(archive["manifest"])
        if raw.ndim != 0:
            raise ValueError("checkpoint manifest has the wrong shape")
        try:
            packed = json.loads(str(raw.item()))
        except (TypeError, json.JSONDecodeError) as error:
            raise ValueError("checkpoint manifest is invalid") from error
        arrays = {
            key: np.asarray(archive[key]) for key in archive.files if key != "manifest"
        }
        record = _unpack(packed, arrays)
    if not isinstance(record, dict) or any(not isinstance(key, str) for key in record):
        raise ValueError("checkpoint root must be a string-keyed mapping")
    return record


def save_npz(path: str | Path, arrays: dict[str, np.ndarray]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    try:
        with os.fdopen(descriptor, "wb") as stream:
            np.savez_compressed(stream, **arrays)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
