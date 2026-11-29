"""Provenance: md5 of input files, git commit of a repository, manifest.json of a reference or a comparison.

Every reference version and every comparison output records where its numbers come from: the input files (path,
size, md5), the settings and the code commit. No matplotlib here.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime
from pathlib import Path

from . import REPO_ROOT, __version__

CHUNK = 1 << 22        # 4 MiB read blocks (files of several GB)


def md5(path: str | Path) -> str:
    """md5 hex digest of a file, read in blocks."""
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def file_record(path: str | Path, root: str | Path | None = None) -> dict:
    """{path, bytes, md5} of one input file; the path relative to `root` if given."""
    path = Path(path)
    shown = path.relative_to(root) if root is not None else path
    return {"path": str(shown), "bytes": path.stat().st_size, "md5": md5(path)}


def git_commit(repo: str | Path = REPO_ROOT) -> str:
    """Short commit hash of `repo`, with '+dirty' if tracked files differ from it; 'unknown' outside git."""
    def run(*args):
        return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True).stdout
    try:
        commit = run("rev-parse", "--short", "HEAD").strip()
        dirty = bool(run("status", "--porcelain", "--untracked-files=no").strip())
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"
    return commit + ("+dirty" if dirty else "")


def manifest(inputs: list[dict], settings: dict, **extra) -> dict:
    """Manifest of a result: inputs (file records), settings, creation time, package version and commit."""
    return {"created": datetime.now().isoformat(timespec="seconds"),
            "qtft_em_version": __version__, "qtft_em_commit": git_commit(),
            "inputs": inputs, "settings": settings, **extra}


def write_manifest(path: str | Path, data: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=_json_default) + "\n")
    return path


def read_manifest(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())


def _json_default(obj):
    """numpy scalars, arrays and paths in a manifest."""
    if hasattr(obj, "tolist"):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"not JSON serialisable: {type(obj).__name__}")
