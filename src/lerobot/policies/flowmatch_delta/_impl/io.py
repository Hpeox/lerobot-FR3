"""All generated files are confined to the explicitly selected artifact root."""

import hashlib
import json
import os
from pathlib import Path

PROJECT = Path(os.environ.get("FLOWMATCH_DELTA_ARTIFACT_ROOT", Path.cwd())).resolve()


def output_path(path):
    path = Path(path)
    path = (PROJECT / path if not path.is_absolute() else path).resolve()
    if path == PROJECT or not path.is_relative_to(PROJECT):
        raise ValueError(f"Output must be a child of this project: {path}")
    return path


def new_directory(path):
    path = output_path(path)
    path.mkdir(parents=True, exist_ok=False)
    return path


def write_json(path, value, *, overwrite=False):
    path = output_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w" if overwrite else "x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
    return path


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def metadata(path):
    stat = Path(path).stat()
    return {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def json_id(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()
