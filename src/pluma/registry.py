"""Reprodutibilidade: sementes, versões, impressão digital dos dados e registro de experimentos."""
from __future__ import annotations

import hashlib
import json
import random
import subprocess
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import numpy as np

_PKGS = ("pluma", "ultralytics", "torch", "numpy", "scipy", "opencv-python", "scikit-image", "xarray")


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def env_versions():
    out = {}
    for p in _PKGS:
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            pass
    return out


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return None


def data_fingerprint(root, patterns=("*.jpg", "*.jpeg", "*.png", "*.mp4", "*.mov", "*.txt", "*.nc", "*.csv")):
    """Hash curto de nomes e tamanhos dos arquivos: muda se os dados mudarem (versão dos dados)."""
    root = Path(root)
    files = sorted({p for pat in patterns for p in (root.rglob(pat) if root.is_dir() else [root]) if p.is_file()})
    h = hashlib.sha256()
    for p in files:
        h.update(f"{p.relative_to(root) if root.is_dir() else p.name}:{p.stat().st_size};".encode())
    return dict(sha256_12=h.hexdigest()[:12], n_arquivos=len(files))


def file_sha256(path, chunk=1 << 20):
    """SHA-256 do CONTEÚDO do arquivo (identifica o vídeo mesmo se o nome se repetir)."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def new_run_id(prefix="run"):
    return f"{prefix}-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"


def log_run(run_id, path="results/registro.jsonl", **fields):
    """Acrescenta uma linha JSON ao registro: data (UTC), versões, commit e os campos informados."""
    rec = dict(run_id=run_id, ts_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
               git=git_commit(), versoes=env_versions(), **fields)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
    return rec
