"""Byte-level input checks and deterministic artifact serialization."""
import csv
import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path


def digest(stream):
    sha = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        sha.update(block)
    return sha.hexdigest()


def file_hash(path):
    with Path(path).open("rb") as stream:
        return digest(stream)


def read_json(path):
    with Path(path).open(encoding="utf-8-sig") as stream:
        return json.load(stream)


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def value_hash(value):
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                             encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def indexed_csv(path, required):
    """Keep IDs as strings and preserve CSV-quoted newlines in source text."""
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        header = reader.fieldnames or []
        if len(header) != len(set(header)) or not {"odi_number", *required}.issubset(header):
            raise ValueError(f"CSV 스키마 불일치 ({Path(path).name})")
        rows = {}
        for row in reader:
            odi = row["odi_number"]
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"CSV 행 구조 불일치 ({Path(path).name}, 줄 {reader.line_num})")
            if not odi.isascii() or not odi.isdecimal() or odi in rows:
                raise ValueError(f"ODI 누락·형식 오류·중복 ({Path(path).name}, 줄 {reader.line_num})")
            rows[odi] = row
    return rows


def now():
    return datetime.now(timezone.utc).isoformat()


def effective_parameters(estimator):
    """Serialize sklearn class-valued parameters by their qualified names."""
    return {name: f"{value.__module__}.{value.__qualname__}" if isinstance(value, type) else value
            for name, value in estimator.get_params().items()}
