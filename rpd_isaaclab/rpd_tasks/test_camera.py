"""Verify the third-person RGB camera added to all RPD manipulation tasks.

Usage (headless shape check):
    python <path>/rpd_tasks/test_camera.py \
        --task Isaac-RPD-PickCube-Franka-IK-Rel-v0 --num_envs 1 --headless

Usage (visual inspection — opens the IsaacSim GUI):
    python <path>/rpd_tasks/test_camera.py \
        --task Isaac-RPD-PickCube-Franka-IK-Rel-v0 --num_envs 1

Exit code 0 = shape assertion passed; non-zero = failure.
"""

import argparse

from isaaclab.app import AppLauncher

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser(description="RPD camera shape verification.")
parser.add_argument(
    "--task",
    type=str,
    default="Isaac-RPD-PickCube-Franka-IK-Rel-v0",
    help="Gymnasium task ID to test.",
)
parser.add_argument("--num_envs", type=int, default=1, help="Number of parallel envs.")
parser.add_argument("--num_steps", type=int, default=5, help="Steps to run before sampling.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

# ---------------------------------------------------------------------------
# Launch simulation (must happen before any isaaclab/omni imports)
# ---------------------------------------------------------------------------
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# ---------------------------------------------------------------------------
# Now safe to import isaaclab runtime modules
# ---------------------------------------------------------------------------
import torch  # noqa: E402

import rpd_tasks  # noqa: F401, E402 — registers all RPD gym envs

from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import parse_env_cfg  # noqa: E402

# ---------------------------------------------------------------------------
# Create environment
# ---------------------------------------------------------------------------
env_cfg = parse_env_cfg(args_cli.task, num_envs=args_cli.num_envs)
env = ManagerBasedRLEnv(cfg=env_cfg)
env.reset()

# Run a few steps so the camera pipeline is fully initialised
for step in range(args_cli.num_steps):
    action = torch.zeros(env.action_space.shape, device=env.device)
    env.step(action)

# ---------------------------------------------------------------------------
# Inspect camera output
# ---------------------------------------------------------------------------
rgb: torch.Tensor = env.scene["camera"].data.output["rgb"]

print()
print("=" * 60)
print(f"Task         : {args_cli.task}")
print(f"Num envs     : {args_cli.num_envs}")
print(f"RGB shape    : {tuple(rgb.shape)}")
print(f"RGB dtype    : {rgb.dtype}")
print(f"RGB min/max  : {rgb.min().item()} / {rgb.max().item()}")
print("=" * 60)

expected = (args_cli.num_envs, 256, 256, 3)
assert tuple(rgb.shape) == expected, (
    f"Shape mismatch: expected {expected}, got {tuple(rgb.shape)}"
)
assert rgb.dtype == torch.uint8, f"dtype mismatch: expected torch.uint8, got {rgb.dtype}"
print("Shape assertion PASSED")
print()

env.close()
simulation_app.close()
import sys; sys.exit(0)  # bypass omni.syntheticdata shutdown crash on Windows
