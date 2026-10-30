"""Dynamic GPU Job Queue & Auto-Dispatcher for LUCID experiments.

Watches `nvidia-smi` for free GPUs (by free VRAM and active worker count) and
dispatches queued jobs one after another the instant any GPU frees up, with
zero blocking wave barriers and zero collisions against already-running jobs.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
QUEUE_DIR = ROOT / "runs" / "queue"
JOBS_FILE = QUEUE_DIR / "jobs.json"
STATUS_FILE = QUEUE_DIR / "status.json"
PID_FILE = QUEUE_DIR / "daemon.pid"
PY_BIN = os.environ.get("PY", sys.executable or shutil.which("python") or "python")
DEFAULT_RESERVATION_START = "2026-11-01 00:00:00"


def reservation_start_epoch(not_before: str = DEFAULT_RESERVATION_START) -> float:
    """Parse local reservation start timestamp 'YYYY-MM-DD HH:MM:SS' into epoch seconds."""
    dt = datetime.strptime(not_before, "%Y-%m-%d %H:%M:%S")
    return dt.timestamp()


def default_jobs() -> list[dict]:
    """Build the ordered queue of LUCID experiments (3-seed completion first, then 5-seed expansion)."""
    jobs: list[dict] = []

    def add(suite: str, name: str, out_dir: Path, args: list[str], priority: int = 1) -> None:
        jobs.append(
            {
                "id": f"{suite}/{name}",
                "suite": suite,
                "name": name,
                "out_dir": str(out_dir),
                "args": args,
                "priority": priority,
            }
        )

    # Priority 1: Complete all 3-seed (seeds 0, 1, 2) runs for LUCID 3-Hop (K=3) and CoGenT OOD
    hop3_methods = [
        "k1_state_measured",
        "k2_state_measured",
        "k3_state_measured",
        "k3_both_stops",
        "k3_broadcast",
        "k3_terminal",
        "k3_answer_only",
    ]
    for s in (0, 1, 2):
        for m in hop3_methods:
            out = ROOT / "runs" / "lucid_3hop" / f"s{s}_{m}"
            add(
                "lucid_3hop",
                f"s{s}_{m}",
                out,
                ["-m", "cdr.lucid_3hop", "--method", m, "--seed", str(s), "--steps", "1000", "--pretrain-steps", "400", "--out-dir", str(out)],
                priority=1,
            )

    cogent_methods = ["k1", "k2", "k2_both", "k2_broadcast", "k2_terminal", "k2_answer"]
    for s in (0, 1, 2):
        for m in cogent_methods:
            out = ROOT / "runs" / "cogent_gen" / f"s{s}_{m}"
            add(
                "cogent_gen",
                f"s{s}_{m}",
                out,
                ["-m", "cdr.cogent_gen", "--method", m, "--seed", str(s), "--steps", "1000", "--pretrain-steps", "400", "--out-dir", str(out)],
                priority=1,
            )

    # Priority 2: Expand all four headline suites to 5 seeds (seeds 3, 4) per todo.md Section 6 & 7
    bind_specs = [
        ("direct", "direct", 1),
        ("k2_sft", "fixed_sft", 2),
        ("k1", "state_measured", 1),
        ("k2_answer", "answer_only", 2),
        ("k2_terminal", "terminal_critic", 2),
        ("k2_broadcast", "broadcast", 2),
        ("k2_inner", "inner_step", 2),
        ("k2_reason", "reason_stop", 2),
        ("k2_denoise", "denoise_stop", 2),
        ("k2_both", "both_stops", 2),
        ("k2", "state_measured", 2),
    ]
    for s in (3, 4):
        for name, meth, kmax in bind_specs:
            out = ROOT / "runs" / "bind_seeds" / f"s{s}_{name}"
            add(
                "bind_seeds",
                f"s{s}_{name}",
                out,
                [
                    "-m", "cdr.clevr_train",
                    "--root", str(ROOT / "data" / "CLEVR_v1.0"),
                    "--mode", "bind",
                    "--backbone", "pixels",
                    "--train-limit", "8000",
                    "--val-limit", "1000",
                    "--steps", "1200",
                    "--pretrain-steps", "400",
                    "--batch-size", "64",
                    "--seed", str(s),
                    "--method", meth,
                    "--k-max", str(kmax),
                    "--out-dir", str(out),
                ],
                priority=2,
            )

    for s in (3, 4):
        for m in cogent_methods:
            out = ROOT / "runs" / "cogent_gen" / f"s{s}_{m}"
            add(
                "cogent_gen",
                f"s{s}_{m}",
                out,
                ["-m", "cdr.cogent_gen", "--method", m, "--seed", str(s), "--steps", "1000", "--pretrain-steps", "400", "--out-dir", str(out)],
                priority=2,
            )

    for s in (3, 4):
        for m in hop3_methods:
            out = ROOT / "runs" / "lucid_3hop" / f"s{s}_{m}"
            add(
                "lucid_3hop",
                f"s{s}_{m}",
                out,
                ["-m", "cdr.lucid_3hop", "--method", m, "--seed", str(s), "--steps", "1000", "--pretrain-steps", "400", "--out-dir", str(out)],
                priority=2,
            )

    clip_methods = ["k1", "k2", "k2_both", "k2_broadcast", "k2_terminal", "k2_answer"]
    for s in (3, 4):
        for m in clip_methods:
            out = ROOT / "runs" / "clip_bind" / f"s{s}_{m}"
            add(
                "clip_bind",
                f"s{s}_{m}",
                out,
                [
                    "-m", "cdr.clip_bind",
                    "--root", str(ROOT / "data" / "CLEVR_v1.0"),
                    "--train-images", "800",
                    "--val-images", "200",
                    "--steps", "700",
                    "--pretrain-steps", "250",
                    "--seed", str(s),
                    "--method", m,
                    "--out-dir", str(out),
                ],
                priority=2,
            )

    return jobs


def query_gpus() -> dict[int, dict[str, int]]:
    """Return {gpu_index: {'util': %, 'used_mb': MiB, 'free_mb': MiB}}."""
    raw = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,memory.free", "--format=csv,noheader,nounits"],
        text=True,
    )
    info: dict[int, dict[str, int]] = {}
    for line in raw.strip().splitlines():
        parts = [int(x.strip()) for x in line.split(",")]
        info[parts[0]] = {"util": parts[1], "used_mb": parts[2], "free_mb": parts[3]}
    return info


def active_external_outdirs() -> set[str]:
    """Find any `<out_dir>` currently being trained by another process on the machine."""
    raw = subprocess.check_output(["ps", "-eo", "args"], text=True)
    busy: set[str] = set()
    for line in raw.splitlines():
        if "--out-dir" in line and ("cdr." in line or "lucid." in line):
            tokens = line.split()
            for i, tok in enumerate(tokens[:-1]):
                if tok == "--out-dir":
                    busy.add(str(Path(tokens[i + 1]).resolve()))
    return busy


def init_queue_file() -> list[dict]:
    QUEUE_DIR.mkdir(parents=True, exist_ok=True)
    jobs = default_jobs()
    if JOBS_FILE.exists():
        existing = {j["id"]: j for j in json.loads(JOBS_FILE.read_text())}
        for j in jobs:
            if j["id"] in existing and existing[j["id"]].get("status") == "failed":
                j["retries"] = existing[j["id"]].get("retries", 0)
    JOBS_FILE.write_text(json.dumps(jobs, indent=2) + "\n")
    return jobs


def refresh_summaries() -> None:
    """Re-aggregate all suite summaries, figures, and bootstrap significance tables across all completed seeds."""
    import numpy as np

    def mse(vals: list[float]) -> tuple[float, float]:
        a = np.asarray(vals, dtype=float)
        if len(a) == 0:
            return 0.0, 0.0
        if len(a) == 1:
            return float(a[0]), 0.0
        return float(a.mean()), float(a.std(ddof=1) / np.sqrt(len(a)))

    for suite_dir, methods in (
        (
            ROOT / "runs/bind_seeds",
            ["direct", "k2_sft", "k1", "k2_answer", "k2_terminal", "k2_broadcast", "k2_inner", "k2_reason", "k2_denoise", "k2_both", "k2"],
        ),
        (
            ROOT / "runs/clip_bind",
            ["k1", "k2_answer", "k2_terminal", "k2_broadcast", "k2_both", "k2"],
        ),
    ):
        if not suite_dir.exists():
            continue
        agg = {}
        for m in methods:
            rows = [
                json.loads((suite_dir / f"s{s}_{m}/result.json").read_text())
                for s in range(5)
                if (suite_dir / f"s{s}_{m}/result.json").exists()
            ]
            if not rows:
                continue
            accs = [r["accuracy"] for r in rows]
            costs = [r["mean_cost"] for r in rows]
            acc_mu, acc_se = mse(accs)
            cost_mu, cost_se = mse(costs)
            entry = {
                "name": m,
                "n_seeds": len(rows),
                "acc_mean": acc_mu,
                "acc_se": acc_se,
                "accs": accs,
                "cost_mean": cost_mu,
                "cost_se": cost_se,
                "costs": costs,
            }
            if "causal" in rows[0]:
                c_keys = [k for k, v in rows[0]["causal"].items() if isinstance(v, (int, float))]
                entry["causal_mean"] = {k: mse([r["causal"][k] for r in rows if k in r["causal"]])[0] for k in c_keys}
                entry["causal_se"] = {k: mse([r["causal"][k] for r in rows if k in r["causal"]])[1] for k in c_keys}
                for ck in ("clock_state0_flip_A", "clock_state0_flip_B", "clock_state1_flip_A", "clock_state1_flip_B"):
                    if ck in rows[0]["causal"]:
                        arr = np.array([r["causal"][ck] for r in rows if ck in r["causal"]], dtype=float)
                        entry[ck + "_mean"] = arr.mean(0).tolist()
                        entry[ck + "_se"] = (arr.std(0, ddof=1) / np.sqrt(len(arr))).tolist() if len(arr) > 1 else [0.0] * arr.shape[1]
            agg[m] = entry
        if agg:
            (suite_dir / "summary.json").write_text(json.dumps(agg, indent=2) + "\n")

    env = os.environ.copy()
    env.update({"TMPDIR": str(ROOT / ".cache/tmp"), "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"})
    subprocess.run([PY_BIN, str(ROOT / "scripts/summarize_lucid_suites.py")], cwd=ROOT, env=env, check=False)
    subprocess.run([PY_BIN, "-m", "cdr.stats"], cwd=ROOT, env=env, check=False)


def run_daemon(
    allowed_gpus: list[int],
    min_free_mb: int,
    max_per_gpu: int,
    poll_sec: float,
    not_before: str = DEFAULT_RESERVATION_START,
    force_now: bool = False,
) -> None:
    if not force_now and time.time() < reservation_start_epoch(not_before):
        print(
            f"[queue] current time ({time.strftime('%Y-%m-%d %H:%M:%S %Z')}) is before "
            f"reservation start ({not_before}). Refusing to start GPU jobs.",
            flush=True,
        )
        return
    QUEUE_DIR.mkdir(parents=True, exist_ok=True)
    PID_FILE.write_text(f"{os.getpid()}\n")
    jobs = init_queue_file()
    running: dict[str, dict] = {}
    completed_since_refresh = 0

    print(
        f"[queue] started pid={os.getpid()} gpus={allowed_gpus} min_free_mb={min_free_mb} "
        f"max_per_gpu={max_per_gpu} total_jobs={len(jobs)}",
        flush=True,
    )

    try:
        while True:
            # 1. Reap any finished child processes immediately
            finished_ids = []
            for jid, info in list(running.items()):
                ret = info["proc"].poll()
                if ret is not None:
                    info["log_fh"].close()
                    finished_ids.append(jid)
                    done_ok = Path(info["job"]["out_dir"], "result.json").exists()
                    print(
                        f"[queue] finished {jid} on GPU {info['gpu']} (rc={ret}, result_ok={done_ok}) "
                        f"in {time.time() - info['started_at']:.1f}s",
                        flush=True,
                    )
                    del running[jid]
                    if done_ok:
                        completed_since_refresh += 1

            if completed_since_refresh >= 4 or (completed_since_refresh > 0 and not running):
                refresh_summaries()
                completed_since_refresh = 0

            # 2. Classify all jobs: done vs running vs pending
            ext_busy = active_external_outdirs()
            done_ids = []
            pending_jobs = []
            for j in jobs:
                out_path = Path(j["out_dir"]).resolve()
                if (out_path / "result.json").exists():
                    done_ids.append(j["id"])
                elif j["id"] in running or str(out_path) in ext_busy:
                    continue
                else:
                    pending_jobs.append(j)

            pending_jobs.sort(key=lambda x: x.get("priority", 1))

            # 3. Check GPU availability and dispatch next job(s) in sequence
            gpu_stats = query_gpus()
            gpu_active_counts = {g: 0 for g in allowed_gpus}
            for info in running.values():
                gpu_active_counts[info["gpu"]] = gpu_active_counts.get(info["gpu"], 0) + 1

            for g in allowed_gpus:
                if not pending_jobs:
                    break
                st = gpu_stats.get(g)
                if st is None:
                    continue
                slots_left = max_per_gpu - gpu_active_counts.get(g, 0)
                avail_mb = st["free_mb"]
                while slots_left > 0 and avail_mb >= min_free_mb and pending_jobs:
                    job = pending_jobs.pop(0)
                    out_dir = Path(job["out_dir"])
                    out_dir.mkdir(parents=True, exist_ok=True)
                    log_path = out_dir.parent / f"{out_dir.name}.log"
                    log_fh = log_path.open("a")
                    env = os.environ.copy()
                    env.update(
                        {
                            "CUDA_VISIBLE_DEVICES": str(g),
                            "TMPDIR": str(ROOT / ".cache/tmp"),
                            "HF_HOME": str(ROOT / ".cache/hf"),
                            "OMP_NUM_THREADS": "2",
                            "MKL_NUM_THREADS": "2",
                            "OPENBLAS_NUM_THREADS": "2",
                            "PYTHONUNBUFFERED": "1",
                        }
                    )
                    proc = subprocess.Popen(
                        [PY_BIN, *job["args"]],
                        cwd=ROOT,
                        env=env,
                        stdout=log_fh,
                        stderr=subprocess.STDOUT,
                    )
                    running[job["id"]] = {
                        "proc": proc,
                        "gpu": g,
                        "job": job,
                        "started_at": time.time(),
                        "log_fh": log_fh,
                    }
                    gpu_active_counts[g] = gpu_active_counts.get(g, 0) + 1
                    slots_left -= 1
                    avail_mb -= 2500
                    print(f"[queue] launched {job['id']} on GPU {g} (pid={proc.pid})", flush=True)

            # 4. Write live status snapshot
            status_payload = {
                "updated_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
                "daemon_pid": os.getpid(),
                "allowed_gpus": allowed_gpus,
                "total_jobs": len(jobs),
                "done_count": len(done_ids),
                "running_count": len(running),
                "external_running_count": len(ext_busy),
                "pending_count": len(pending_jobs),
                "running": [
                    {
                        "id": jid,
                        "gpu": info["gpu"],
                        "pid": info["proc"].pid,
                        "elapsed_sec": round(time.time() - info["started_at"], 1),
                    }
                    for jid, info in running.items()
                ],
                "next_up": [j["id"] for j in pending_jobs[:10]],
            }
            STATUS_FILE.write_text(json.dumps(status_payload, indent=2) + "\n")

            if not pending_jobs and not running and not ext_busy:
                refresh_summaries()
                print("[queue] all queued jobs completed! Exiting cleanly.", flush=True)
                break

            time.sleep(poll_sec)
    finally:
        if PID_FILE.exists():
            try:
                if int(PID_FILE.read_text().strip()) == os.getpid():
                    PID_FILE.unlink()
            except ValueError:
                pass


def print_status() -> None:
    if STATUS_FILE.exists():
        print(STATUS_FILE.read_text())
    else:
        print("No status.json found yet.")


def main() -> None:
    parser = argparse.ArgumentParser(description="LUCID Dynamic GPU Job Queue")
    sub = parser.add_subparsers(dest="cmd", required=True)

    d_p = sub.add_parser("daemon")
    d_p.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    d_p.add_argument("--min-free-mb", type=int, default=4500)
    d_p.add_argument("--max-per-gpu", type=int, default=1)
    d_p.add_argument("--poll-sec", type=float, default=5.0)
    d_p.add_argument("--not-before", default=DEFAULT_RESERVATION_START)
    d_p.add_argument("--force-now", action="store_true")

    sub.add_parser("status")
    sub.add_parser("init")

    args = parser.parse_args()
    if args.cmd == "init":
        jobs = init_queue_file()
        print(f"Initialized {len(jobs)} jobs in {JOBS_FILE}")
    elif args.cmd == "status":
        print_status()
    elif args.cmd == "daemon":
        gpus = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]
        run_daemon(
            gpus,
            args.min_free_mb,
            args.max_per_gpu,
            args.poll_sec,
            not_before=args.not_before,
            force_now=args.force_now,
        )


if __name__ == "__main__":
    main()
