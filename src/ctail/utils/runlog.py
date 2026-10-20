"""Per-run provenance: config, seed, git commit, package versions, device, wall-clock."""

from __future__ import annotations

import importlib.metadata
import platform
import socket
import subprocess
import time
from datetime import datetime, timezone
from typing import Any

import torch

from ctail.utils.paths import REPO_ROOT

_PACKAGES = (
    "torch", "torchvision", "numpy", "scipy", "pandas", "scikit-learn",
    "timm", "open_clip_torch", "hydra-core", "omegaconf", "onnxruntime",
)


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True
        )
        return out.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def git_info() -> dict[str, Any]:
    commit = _git("rev-parse", "HEAD")
    status = _git("status", "--porcelain", "--untracked-files=no")
    return {"git_commit": commit or "unknown", "git_dirty": bool(status) if status is not None else None}


def package_versions() -> dict[str, str]:
    versions = {"python": platform.python_version()}
    for name in _PACKAGES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "not-installed"
    versions["cuda"] = torch.version.cuda or "none"
    versions["cudnn"] = str(torch.backends.cudnn.version()) if torch.backends.cudnn.is_available() else "none"
    return versions


def device_info() -> dict[str, str]:
    if torch.cuda.is_available():
        device, name = "cuda", torch.cuda.get_device_name(0)
    elif torch.backends.mps.is_available():
        device, name = "mps", f"Apple {platform.processor() or platform.machine()} (MPS)"
    else:
        device, name = "cpu", platform.processor() or platform.machine()
    return {"device": device, "gpu_name": name, "hostname": socket.gethostname(), "platform": platform.platform()}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def run_metadata(config: dict[str, Any] | None = None, seed: int | None = None) -> dict[str, Any]:
    """Everything rule 3 asks a run to record, except wall-clock (see `RunClock`)."""
    return {
        "seed": seed,
        "started_at": utc_now(),
        **git_info(),
        "versions": package_versions(),
        **device_info(),
        "config": config,
    }


class RunClock:
    """Wall-clock that survives resume: pass the elapsed seconds stored in the checkpoint."""

    def __init__(self, elapsed: float = 0.0):
        self._offset = elapsed
        self._start = time.perf_counter()

    @property
    def elapsed(self) -> float:
        return self._offset + time.perf_counter() - self._start
