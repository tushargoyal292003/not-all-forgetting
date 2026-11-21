"""Run a queue of jobs (dense training, then the compression sweeps) across all visible GPUs.

    python scripts/run_queue.py --runs data=cifar100n,seed=0 data=cifar100n,seed=1 --gpus 2
    python scripts/run_queue.py --runs data=cifar100_sym,data.noise.rate=0.4,seed=0 --skip-sweeps
    python scripts/run_queue.py --runs data=cifar100n,seed=0,+train.eval_val_every=1 --skip-sweeps \
        --results-dir results_early_stop      # paper: early-stopping baseline, kept apart from results/

Each --runs item is a comma-separated list of Hydra overrides naming one dense run (so no override
value may itself contain a comma). One worker
per GPU pulls the next job from a shared queue and runs it to completion in subprocesses
pinned with CUDA_VISIBLE_DEVICES, so Kaggle's T4 ×2 trains two runs side by side; put the
longest jobs first. Training resumes and finished runs/tags are skipped, so rerunning after a
session timeout continues where it stopped. Per-job logs: <results>/logs/<job>.log.
"""

from __future__ import annotations

import argparse
import os
import queue
import re
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path

from ctail.utils.paths import RESULTS_DIR

SWEEPS = [
    "compress=ptq_w compress.level=8,6,4,3",
    "compress=ptq_w8a8 compress.calib_method=minmax,percentile compress.calib_seed=0,1,2",
    "compress=prune_global compress.level=0.5,0.7,0.9,0.95 compress.finetune_epochs=0,1,5",
    "compress=prune_channel compress.level=0.25,0.5 compress.finetune_epochs=0,5",
    "compress=svd compress.level=0.75,0.5,0.25",
]

Runner = Callable[[list[str], dict[str, str], Path], int]


def job_name(overrides: Sequence[str]) -> str:
    """File- and Hydra-safe name from the override values, e.g. 'cifar100n__0'."""
    return "__".join(re.sub(r"[^A-Za-z0-9._-]+", "-", o.split("=", 1)[-1]).strip("-") or "x" for o in overrides)


def job_commands(overrides: list[str], hydra_dir: Path, sweeps: Sequence[str]) -> list[list[str]]:
    py = sys.executable
    cmds = [[py, "-m", "ctail.train", *overrides, "tier=course", f"hydra.run.dir={hydra_dir}/train"]]
    for i, sweep in enumerate(sweeps):
        cmds.append([py, "-m", "ctail.compress_run", "-m", *overrides, "tier=course", *sweep.split(),
                     f"hydra.sweep.dir={hydra_dir}/sweep{i}"])
    return cmds


def run_logged(cmd: list[str], env: dict[str, str], log: Path) -> int:
    with open(log, "a") as f:
        f.write(f"\n$ {' '.join(cmd)}\n")
        f.flush()
        return subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT).returncode


def worker_env(gpu: int | None, threads: int, results_dir: Path | None = None) -> dict[str, str]:
    env = {**os.environ, "OMP_NUM_THREADS": str(threads), "MKL_NUM_THREADS": str(threads)}
    if results_dir is not None:
        env["CTAIL_RESULTS_DIR"] = str(results_dir)  # the jobs write here instead of the default results/
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)  # the job sees one GPU, as "cuda:0"
    return env


def run_queue(jobs: Sequence[list[str]], gpus: int, results_dir: Path, sweeps: Sequence[str] = SWEEPS,
              runner: Runner = run_logged) -> dict[str, str]:
    """Run every job once across `gpus` workers (0 = one worker, no pinning). Returns {job: status}."""
    todo: queue.Queue[list[str]] = queue.Queue()
    for job in jobs:
        todo.put(job)
    status: dict[str, str] = {}
    lock = threading.Lock()
    (results_dir / "logs").mkdir(parents=True, exist_ok=True)
    threads = max(1, (os.cpu_count() or 2) // max(gpus, 1))
    stamp = time.strftime("%Y%m%d-%H%M%S")

    def say(msg: str) -> None:
        with lock:
            print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

    def work(gpu: int | None) -> None:
        tag = f"gpu{gpu}" if gpu is not None else "cpu"
        env = worker_env(gpu, threads, results_dir)
        while True:
            try:
                overrides = todo.get_nowait()
            except queue.Empty:
                return
            name = job_name(overrides)
            log = results_dir / "logs" / f"{name}.log"
            cmds = job_commands(overrides, results_dir / "hydra" / name / stamp, sweeps)
            result = "done"
            for i, cmd in enumerate(cmds):
                step = "train" if i == 0 else f"sweep {i}/{len(cmds) - 1}"
                say(f"{tag} {name}: {step}")
                if runner(cmd, env, log) != 0:
                    result = f"FAILED at {step} (see {log})"
                    tail = log.read_text().splitlines()[-40:] if log.exists() else []
                    say(f"{tag} {name}: {step} failed; last log lines:\n    " + "\n    ".join(tail))
                    if i == 0:
                        break  # no dense model, so the sweeps cannot run
            with lock:
                status[name] = result
            say(f"{tag} {name}: {result}")

    workers = [threading.Thread(target=work, args=(g,)) for g in (range(gpus) if gpus else [None])]
    for w in workers:
        w.start()
    for w in workers:
        w.join()
    return status


def visible_gpus() -> int:
    import torch

    return torch.cuda.device_count() if torch.cuda.is_available() else 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", nargs="+", required=True, help="comma-separated overrides per run, longest first")
    ap.add_argument("--gpus", type=int, default=None, help="workers, one per GPU (default: all visible)")
    ap.add_argument("--skip-sweeps", action="store_true", help="dense training only")
    ap.add_argument("--results-dir", type=Path, default=RESULTS_DIR, help="where the jobs write (default results/)")
    args = ap.parse_args()
    gpus = visible_gpus() if args.gpus is None else min(args.gpus, visible_gpus())
    jobs = [r.split(",") for r in args.runs]
    status = run_queue(jobs, gpus, args.results_dir.resolve(), [] if args.skip_sweeps else SWEEPS)
    print("\nsummary:")
    for name, result in status.items():
        print(f"  {name}: {result}")
    sys.exit(0 if all(r == "done" for r in status.values()) else 1)


if __name__ == "__main__":
    main()
