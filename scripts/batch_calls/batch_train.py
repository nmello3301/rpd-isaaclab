"""Batch training runner for PickCube.

Reads runs.yaml and executes each run sequentially.
Reward weight overrides are passed to pick_cube_env_cfg.py via a
temporary JSON file pointed to by the RPD_REWARD_OVERRIDES env var.

Usage:
    python batch_train.py              # uses runs.yaml in the same directory
    python batch_train.py my_runs.yaml # uses a custom config file
"""

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import yaml

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

# batch_train.py -> batch_calls/ -> USED_FOR_THESIS/ -> self_implemented/ -> IsaacLab/
ISAACLAB_ROOT = Path(__file__).parent.parent.parent.parent.resolve()
TRAIN_SCRIPT = ISAACLAB_ROOT / "scripts" / "reinforcement_learning" / "rsl_rl" / "train.py"
# Default task — can be overridden per-yaml via a top-level "task:" key.
DEFAULT_TASK = "Isaac-RPD-PickCube-Franka-IK-Rel-v0"

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------

CLI_DEFAULTS = {
    "num_envs": 1024,
    "max_iterations": 2000,
    "seed": 42,
    "video": False,        # off by default — RTX renderer costs significant VRAM
    "video_length": 200,
    "video_interval": 2000,
}

# Run-level keys consumed by batch_train.py itself.
# Everything else in a run entry is forwarded to RPD_REWARD_OVERRIDES so the
# env cfg can read it — this covers both reward_mode and all reward params.
_RUN_CLI_KEYS = {
    "run_name", "seed", "num_envs", "max_iterations",
    "video", "video_length", "video_interval",
    "experiment_name",  # log root subfolder — logs/rsl_rl/<experiment_name>/
    "rewards",   # nested block (merged separately for backwards compat)
}

# Reference table of all recognised override keys and their defaults.
# Not used in logic — env cfg handles its own defaults via _ow.get(key, default).
REWARD_DEFAULTS = {
    # --- mode switch ---
    "reward_mode": "custom",          # "canonical" | "custom"
    # --- custom reward weights ---
    "reaching_cube": 2.0,
    "gripper_open_reward": 3.0,
    "gripper_close_reward": 25.0,
    "lift_reward": 15.0,
    "action_rate": -0.001,
    "joint_vel": -0.001,
    "success_bonus": 500.0,
    "grasp_zone_cm": 4.0,
    "approach_zone_cm": 10.0,
    "settle_time_s": 2.0,
    "goal_height_m": 0.20,
    "tolerance_goal": 0.04,
    "seconds_at_goal": 3.0,
    "curriculum_grasp_prob": 0.2,
    # --- canonical reward weights (NVIDIA defaults) ---
    "canonical_reaching_weight": 1.0,
    "canonical_reaching_std": 0.1,
    "canonical_lifting_weight": 15.0,
    "canonical_lifting_min_height": 0.04,
    "canonical_goal_tracking_weight": 16.0,
    "canonical_goal_tracking_std": 0.3,
    "canonical_goal_tracking_fine_weight": 5.0,
    "canonical_goal_tracking_fine_std": 0.05,
    "canonical_goal_min_height": 0.04,
    "canonical_action_rate_weight": -1e-4,
    "canonical_joint_vel_weight": -1e-4,
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _find_python() -> str:
    """Return the Python executable that has isaaclab on its path.

    Preference order:
      1. env_isaacsim venv sitting next to the IsaacLab checkout.
      2. sys.executable (fallback — works when the script is launched from
         inside the correct environment already).
    """
    candidate = ISAACLAB_ROOT.parent / "env_isaacsim" / "Scripts" / "python.exe"
    if candidate.exists():
        return str(candidate)
    return sys.executable


def build_command(run: dict, task: str) -> list[str]:
    cmd = [_find_python(), str(TRAIN_SCRIPT), "--task", task, "--headless"]

    cmd += ["--run_name", run["run_name"]]
    cmd += ["--num_envs", str(run.get("num_envs", CLI_DEFAULTS["num_envs"]))]
    cmd += ["--max_iterations", str(run.get("max_iterations", CLI_DEFAULTS["max_iterations"]))]
    cmd += ["--seed", str(run.get("seed", CLI_DEFAULTS["seed"]))]

    # Optional: override the log-root subfolder (logs/rsl_rl/<experiment_name>/).
    # Set via top-level "experiment_name:" in the yaml (propagated to every run by
    # main()) or per-run "experiment_name:" to use a different subfolder per run.
    if run.get("experiment_name"):
        cmd += ["--experiment_name", run["experiment_name"]]

    if run.get("video", CLI_DEFAULTS["video"]):
        cmd += [
            "--video",
            "--video_length", str(run.get("video_length", CLI_DEFAULTS["video_length"])),
            "--video_interval", str(run.get("video_interval", CLI_DEFAULTS["video_interval"])),
        ]

    return cmd


def run_training(run: dict, index: int, total: int, task: str) -> bool:
    name = run["run_name"]

    # Collect overrides: flat run-level params (minus CLI keys) + legacy nested rewards: block.
    # This handles both the flat format (reward_mode, reaching_cube, … at run level) and the
    # old nested format (run.rewards.reaching_cube: …) so both YAML layouts work.
    overrides = {k: v for k, v in run.items() if k not in _RUN_CLI_KEYS}
    overrides.update(run.get("rewards", {}))

    print(f"\n{'='*60}")
    print(f"Run {index}/{total}: {name}  [task: {task}]")
    if overrides:
        print(f"Overrides: {overrides}")
    print(f"Working directory: {ISAACLAB_ROOT}")
    print(f"{'='*60}\n")

    env = os.environ.copy()

    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump(overrides, f)
        overrides_path = f.name

    env["RPD_REWARD_OVERRIDES"] = overrides_path

    cmd = build_command(run, task)
    print("Command:", " ".join(cmd), "\n")

    start = time.time()
    result = subprocess.run(cmd, env=env, cwd=ISAACLAB_ROOT)
    elapsed = time.time() - start

    os.unlink(overrides_path)

    status = "DONE" if result.returncode == 0 else f"FAILED (exit {result.returncode})"
    print(f"\n[{name}] {status} — {elapsed/60:.1f} min\n")

    return result.returncode == 0


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    config_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "runs.yaml"

    if not config_path.exists():
        print(f"Config not found: {config_path}")
        sys.exit(1)

    with open(config_path, encoding="utf-8") as f:
        config = yaml.safe_load(f)

    # Task is read from the yaml top-level "task:" key; falls back to PickCube default.
    task = config.get("task", DEFAULT_TASK)

    # Optional top-level experiment_name: applies to every run unless the run
    # overrides it with its own "experiment_name:" key.
    global_experiment_name = config.get("experiment_name")

    runs = config.get("runs", [])
    if not runs:
        print("No runs defined in config.")
        sys.exit(0)

    if len(runs) > 10:
        print(f"Warning: {len(runs)} runs defined — capping at 10.")
        runs = runs[:10]

    # Propagate global experiment_name into each run (run-level key takes precedence).
    if global_experiment_name:
        for run in runs:
            run.setdefault("experiment_name", global_experiment_name)

    print(f"Starting batch: {len(runs)} run(s) from {config_path.name}  [task: {task}]")
    if global_experiment_name:
        print(f"Experiment folder: logs/rsl_rl/{global_experiment_name}/")

    results = []
    for i, run in enumerate(runs, start=1):
        if "run_name" not in run:
            print(f"Run {i} missing 'run_name', skipping.")
            continue
        success = run_training(run, i, len(runs), task)
        results.append((run["run_name"], success))

    print(f"\n{'='*60}")
    print("Batch complete:")
    for name, ok in results:
        print(f"  {'OK ' if ok else 'FAIL'} {name}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
