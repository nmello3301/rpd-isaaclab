"""Collect all 6 RPD RLDS datasets sequentially.

Each job runs Isaac Sim and collects successful episodes, then converts them
to TFRecord / TFDS format.

Usage (from IsaacLab root, in the env_isaacsim environment):
    python self_implemented/USED_FOR_THESIS/batch_calls/collect_all_datasets.py [--num_envs N] [--max_episodes N]

Outputs land in datasets/<job_name>/.
Jobs are skipped automatically if their dataset already has enough episodes on disk.
"""

import argparse
import pickle
import subprocess
import sys
import threading
import time
from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────────────────────
# collect_all_datasets.py -> batch_calls/ -> USED_FOR_THESIS/ -> self_implemented/ -> IsaacLab/
ISAACLAB_ROOT = Path(__file__).resolve().parent.parent.parent.parent
RECORD_SCRIPT = ISAACLAB_ROOT / "scripts" / "reinforcement_learning" / "rsl_rl" / "record_successful_episodes.py"
ISAAC_PYTHON = ISAACLAB_ROOT.parent / "env_isaacsim" / "Scripts" / "python.exe"
if not ISAAC_PYTHON.exists():
    ISAAC_PYTHON = Path(sys.executable)

# ── Job definitions ────────────────────────────────────────────────────────────
JOBS = [
    dict(
        name="push_a1",
        task="push",
        camera_angle=1,
        checkpoint="logs/rsl_rl/rpd_push_cube/push_b12_goal_dist/model_1999.pt",
        output_dir="datasets/push_a1",
    ),
    dict(
        name="push_a2",
        task="push",
        camera_angle=2,
        checkpoint="logs/rsl_rl/rpd_push_cube/push_b12_goal_dist/model_1999.pt",
        output_dir="datasets/push_a2",
    ),
    dict(
        name="pull_a1",
        task="pull",
        camera_angle=1,
        checkpoint="logs/rsl_rl/rpd_pull_cube/pull_b1_baseline/model_1100.pt",
        output_dir="datasets/pull_a1",
    ),
    dict(
        name="pull_a2",
        task="pull",
        camera_angle=2,
        checkpoint="logs/rsl_rl/rpd_pull_cube/pull_b1_baseline/model_1100.pt",
        output_dir="datasets/pull_a2",
    ),
    dict(
        name="pick_a1",
        task="pick",
        camera_angle=1,
        checkpoint="logs/rsl_rl/rpd_pick_cube/WORKS_DEFAULT/model_1499.pt",
        output_dir="datasets/pick_a1",
    ),
    dict(
        name="pick_a2",
        task="pick",
        camera_angle=2,
        checkpoint="logs/rsl_rl/rpd_pick_cube/WORKS_DEFAULT/model_1499.pt",
        output_dir="datasets/pick_a2",
    ),
]


def tfds_is_built(output_dir: Path, dataset_name: str) -> bool:
    tfds_dir = output_dir / dataset_name / "1.0.0"
    if not tfds_dir.exists():
        return False
    return any(tfds_dir.iterdir())


def count_existing_episodes(output_dir: Path, dataset_name: str) -> int:
    staged = output_dir / dataset_name / "staged"
    if not staged.exists():
        return 0
    total = 0
    for pkl in staged.glob("shard_*.pkl"):
        try:
            with open(pkl, "rb") as f:
                total += len(pickle.load(f))
        except Exception:
            pass
    return total


def dataset_name_for(task: str, angle: int) -> str:
    return f"{task}_cube_angle{angle}_rpd_dataset"


def _count_staged_episodes(staged_dir: Path) -> int:
    total = 0
    for pkl in staged_dir.glob("shard_*.pkl"):
        try:
            with open(pkl, "rb") as f:
                total += len(pickle.load(f))
        except Exception:
            pass
    return total


def _progress_watcher(staged_dir: Path, job_name: str, max_episodes: int, stop_event: threading.Event):
    last_count = -1
    while not stop_event.is_set():
        count = _count_staged_episodes(staged_dir)
        if count != last_count:
            bar_len = 30
            filled = int(bar_len * count / max(max_episodes, 1))
            bar = "#" * filled + "-" * (bar_len - filled)
            print(f"\r[{job_name}] episodes: {count:>4}/{max_episodes}  [{bar}]", end="", flush=True)
            last_count = count
        stop_event.wait(timeout=5)
    count = _count_staged_episodes(staged_dir)
    bar_len = 30
    filled = int(bar_len * count / max(max_episodes, 1))
    bar = "#" * filled + "-" * (bar_len - filled)
    print(f"\r[{job_name}] episodes: {count:>4}/{max_episodes}  [{bar}]")


def run_job(job: dict, num_envs: int, max_episodes: int, log_path: Path) -> bool:
    cmd = [
        str(ISAAC_PYTHON),
        str(RECORD_SCRIPT),
        "--task", job["task"],
        "--checkpoint", job["checkpoint"],
        "--output_dir", job["output_dir"],
        "--max_episodes", str(max_episodes),
        "--num_envs", str(num_envs),
        "--camera_angle", str(job["camera_angle"]),
    ]
    print(f"\n{'='*70}")
    print(f"[orchestrator] Starting job: {job['name']}")
    print(f"[orchestrator] Command: {' '.join(cmd)}")
    print(f"[orchestrator] Log: {log_path}")
    print(f"{'='*70}\n")

    ds_name = dataset_name_for(job["task"], job["camera_angle"])
    staged_dir = ISAACLAB_ROOT / job["output_dir"] / ds_name / "staged"

    log_path.parent.mkdir(parents=True, exist_ok=True)
    start = time.time()
    stop_event = threading.Event()
    watcher = threading.Thread(
        target=_progress_watcher,
        args=(staged_dir, job["name"], max_episodes, stop_event),
        daemon=True,
    )
    watcher.start()

    with open(log_path, "w", encoding="utf-8") as log_f:
        result = subprocess.run(
            cmd,
            cwd=str(ISAACLAB_ROOT),
            stdout=log_f,
            stderr=subprocess.STDOUT,
        )

    stop_event.set()
    watcher.join(timeout=10)
    elapsed = time.time() - start

    if result.returncode == 0:
        print(f"[orchestrator] OK {job['name']} completed in {elapsed/60:.1f} min")
        return True
    else:
        print(f"[orchestrator] FAIL {job['name']} (exit {result.returncode}) after {elapsed/60:.1f} min")
        print(f"               See log: {log_path}")
        return False


def main():
    parser = argparse.ArgumentParser(description="Collect all 6 RPD RLDS datasets sequentially.")
    parser.add_argument("--num_envs", type=int, default=32, help="Parallel envs per job")
    parser.add_argument("--max_episodes", type=int, default=500, help="Target successful episodes per job")
    parser.add_argument("--skip_done", action="store_true", default=True,
                        help="Skip jobs whose dataset already has enough episodes (default: True)")
    parser.add_argument("--no_skip", action="store_true", help="Re-collect all jobs regardless of existing data")
    args = parser.parse_args()

    if args.no_skip:
        args.skip_done = False

    logs_dir = ISAACLAB_ROOT / "logs" / "dataset_collection"
    logs_dir.mkdir(parents=True, exist_ok=True)

    print(f"[orchestrator] num_envs={args.num_envs}  max_episodes={args.max_episodes}")
    print(f"[orchestrator] Jobs to run: {[j['name'] for j in JOBS]}")
    print(f"[orchestrator] Logs dir: {logs_dir}")

    results = {}

    for job in JOBS:
        ds_name = dataset_name_for(job["task"], job["camera_angle"])
        out_dir = ISAACLAB_ROOT / job["output_dir"]

        if args.skip_done:
            existing = count_existing_episodes(out_dir, ds_name)
            if existing >= args.max_episodes and tfds_is_built(out_dir, ds_name):
                print(f"[orchestrator] SKIP {job['name']} — {existing} eps + TFDS already built")
                results[job["name"]] = "skipped"
                continue

        log_path = logs_dir / f"{job['name']}.log"
        ok = run_job(job, args.num_envs, args.max_episodes, log_path)
        results[job["name"]] = "ok" if ok else "FAILED"

    print(f"\n{'='*70}")
    print("[orchestrator] FINAL SUMMARY")
    print(f"{'='*70}")
    all_ok = True
    for job in JOBS:
        status = results.get(job["name"], "not_run")
        icon = "OK" if status in ("ok", "skipped") else "FAIL"
        print(f"  {icon} {job['name']:12s}  {status}")
        if status == "FAILED":
            all_ok = False
    print(f"{'='*70}")
    if all_ok:
        print("[orchestrator] All jobs completed successfully.")
    else:
        print("[orchestrator] Some jobs failed — check logs above.")
        sys.exit(1)


if __name__ == "__main__":
    main()
