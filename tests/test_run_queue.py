import importlib.util
import os
import threading

from ctail.utils.paths import REPO_ROOT

spec = importlib.util.spec_from_file_location("run_queue", REPO_ROOT / "scripts" / "run_queue.py")
rq = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rq)


def _fake_runner(fail_train_for=()):
    calls, lock = [], threading.Lock()

    def runner(cmd, env, log):
        with lock:
            calls.append((env.get("CUDA_VISIBLE_DEVICES"), cmd))
        is_train = "ctail.train" in cmd
        return 1 if is_train and any(o in cmd for o in fail_train_for) else 0

    return runner, calls


def test_every_job_runs_once_pinned_to_one_gpu(tmp_path):
    jobs = [["data=cifar100n", f"seed={s}"] for s in range(3)] + [["data=cifar100_lt", "seed=0"]]
    runner, calls = _fake_runner()
    status = rq.run_queue(jobs, gpus=2, results_dir=tmp_path, runner=runner)
    assert set(status.values()) == {"done"} and len(status) == 4
    trains = [c for c in calls if "ctail.train" in c[1]]
    assert len(trains) == 4 and {g for g, _ in calls} <= {"0", "1"}
    # every command of a job stays on the GPU that trained it
    for _, cmd in trains:
        seed = next(o for o in cmd if o.startswith("seed="))
        data = next(o for o in cmd if o.startswith("data="))
        gpus = {g for g, c in calls if seed in c and data in c}
        assert len(gpus) == 1
    assert sum("ctail.compress_run" in c for _, c in calls) == 4 * len(rq.SWEEPS)


def test_failed_training_skips_that_jobs_sweeps(tmp_path):
    runner, calls = _fake_runner(fail_train_for=("seed=1",))
    status = rq.run_queue([["data=cifar100n", "seed=0"], ["data=cifar100n", "seed=1"]], gpus=2,
                          results_dir=tmp_path, runner=runner)
    assert status["cifar100n__0"] == "done" and status["cifar100n__1"].startswith("FAILED at train")
    assert not any("ctail.compress_run" in c and "seed=1" in c for _, c in calls)


def test_commands_pin_hydra_dirs_per_job(tmp_path):
    cmds = rq.job_commands(["data=cifar100n", "seed=0"], tmp_path / "h", rq.SWEEPS)
    assert cmds[0][1:3] == ["-m", "ctail.train"] and f"hydra.run.dir={tmp_path}/h/train" in cmds[0]
    assert all(f"hydra.sweep.dir={tmp_path}/h/sweep{i}" in c for i, c in enumerate(cmds[1:]))
    env = rq.worker_env(1, threads=2)
    assert env["CUDA_VISIBLE_DEVICES"] == "1" and env["OMP_NUM_THREADS"] == "2"
    assert rq.worker_env(None, 1).get("CUDA_VISIBLE_DEVICES") == os.environ.get("CUDA_VISIBLE_DEVICES")  # unpinned
    assert rq.worker_env(0, 1, tmp_path / "es")["CTAIL_RESULTS_DIR"] == str(tmp_path / "es")  # --results-dir
    assert rq.job_name(["data=cifar100n", "seed=0", "train.el2n_epochs=[]", "data.noise.rate=0.4"]) == "cifar100n__0__x__0.4"
