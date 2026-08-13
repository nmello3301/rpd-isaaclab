"""Custom termination functions for RPD manipulation tasks."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import combine_frame_transforms

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def object_overshot_goal_x(
    env: ManagerBasedRLEnv,
    overshoot_m: float = 0.05,
    command_name: str = "object_pose",
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """Terminate (failure) when the cube overshoots the goal in the X axis by more
    than ``overshoot_m`` metres.

    The cube spawn is always at a smaller X than the goal (push direction = +X),
    so once cube_x > goal_x + overshoot_m the cube has been pushed past the target
    and recovery is unlikely.  Ending early gives the arm a fresh attempt rather
    than letting it continue a failed episode.

    This is a failure termination (time_out=False), so the episode does NOT count
    as a time-out and the terminal value bootstrap is zero.
    """
    robot: RigidObject = env.scene[robot_cfg.name]
    obj: RigidObject = env.scene[object_cfg.name]
    command = env.command_manager.get_command(command_name)
    des_pos_b = command[:, :3]
    des_pos_w, _ = combine_frame_transforms(
        robot.data.root_pos_w, robot.data.root_quat_w, des_pos_b
    )
    cube_x = obj.data.root_pos_w[:, 0]
    goal_x = des_pos_w[:, 0]
    return cube_x > (goal_x + overshoot_m)


def object_reached_goal(
    env: ManagerBasedRLEnv,
    command_name: str = "object_pose",
    threshold: float = 0.02,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """Terminate when the object is within ``threshold`` metres of the command goal.

    Used by PickCube, PushCube, PullCube, RollBall, PokeCube.
    """
    robot: RigidObject = env.scene[robot_cfg.name]
    obj: RigidObject = env.scene[object_cfg.name]
    command = env.command_manager.get_command(command_name)
    des_pos_b = command[:, :3]
    des_pos_w, _ = combine_frame_transforms(robot.data.root_pos_w, robot.data.root_quat_w, des_pos_b)
    dist = torch.norm(des_pos_w - obj.data.root_pos_w[:, :3], dim=1)
    return dist < threshold


def object_lifted_height(
    env: ManagerBasedRLEnv,
    min_lift: float = 0.10,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """Terminate (success) when the object z-position is at least ``min_lift``
    metres above its initial (default) z position.

    Only the z-axis is considered — no goal position required.
    """
    obj: RigidObject = env.scene[object_cfg.name]
    initial_z = obj.data.default_root_state[:, 2]
    current_z = obj.data.root_pos_w[:, 2]
    lift = current_z - initial_z

    if env.common_step_counter % env.max_episode_length == 0:
        print(
            f"[PickCube Debug | step {env.common_step_counter}] "
            f"mean_lift: {lift.mean():.4f} m (threshold={min_lift}) | "
            f"success: {(lift >= min_lift).float().mean():.3f}"
        )

    return lift >= min_lift


def object_picked_to_goal(
    env: ManagerBasedRLEnv,
    command_name: str = "object_pose",
    threshold: float = 0.025,
    gripper_open_val: float = 0.035,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    gripper_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Terminate when the object is within ``threshold`` metres of the 3-D goal
    AND the robot gripper is closed around the object.

    Args:
        threshold:       Max distance (m) between object and goal centre.
        gripper_open_val: Finger joint position above which the hand is
                          considered open (Franka fingers open at 0.04 m;
                          grasping a 5 cm cube yields ~0.025 m per finger).
        gripper_cfg:     SceneEntityCfg for the robot with ``joint_names``
                         set to the two finger joints, resolved by the manager.
    """
    robot: RigidObject = env.scene[robot_cfg.name]
    obj: RigidObject = env.scene[object_cfg.name]

    # -- distance to 3-D goal --
    command = env.command_manager.get_command(command_name)
    des_pos_b = command[:, :3]
    des_pos_w, _ = combine_frame_transforms(robot.data.root_pos_w, robot.data.root_quat_w, des_pos_b)
    dist = torch.norm(des_pos_w - obj.data.root_pos_w[:, :3], dim=1)
    at_goal = dist < threshold

    # -- grasp check: both finger joints below open threshold --
    robot_art: Articulation = env.scene[gripper_cfg.name]
    finger_pos = robot_art.data.joint_pos[:, gripper_cfg.joint_ids]
    is_grasping = finger_pos.max(dim=1).values < gripper_open_val

    # -- debug: print key values once per episode --
    if env.common_step_counter % env.max_episode_length == 0:
        print(
            f"[PickCube Debug | step {env.common_step_counter}] "
            f"dist_to_goal: {dist.mean():.4f} m (threshold={threshold}) | "
            f"at_goal: {at_goal.float().mean():.3f} | "
            f"finger_pos: {finger_pos.mean():.4f} m (open_val={gripper_open_val}) | "
            f"is_grasping: {is_grasping.float().mean():.3f} | "
            f"success: {(at_goal & is_grasping).float().mean():.3f}"
        )

    return at_goal & is_grasping


def cubes_stacked(
    env: ManagerBasedRLEnv,
    threshold: float = 0.025,
    upper_object_cfg: SceneEntityCfg = SceneEntityCfg("cube_red"),
    lower_object_cfg: SceneEntityCfg = SceneEntityCfg("cube_green"),
    cube_height: float = 0.05,
) -> torch.Tensor:
    """Terminate when the upper cube is resting on the lower cube.

    Success condition: upper cube centre is within ``threshold`` m of the
    expected stacked position (lower_centre + [0,0,cube_height]).
    """
    upper: RigidObject = env.scene[upper_object_cfg.name]
    lower: RigidObject = env.scene[lower_object_cfg.name]
    target_pos = lower.data.root_pos_w.clone()
    target_pos[:, 2] = lower.data.root_pos_w[:, 2] + cube_height
    dist = torch.norm(upper.data.root_pos_w - target_pos, dim=1)
    return dist < threshold


def cube_held_at_goal(
    env: ManagerBasedRLEnv,
    settle_time_s: float = 2.0,
    goal_height_m: float = 0.20,
    tolerance_goal: float = 0.04,
    seconds_at_goal: float = 3.0,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """Terminate (success) when cube stays within tolerance_goal of the fixed goal for seconds_at_goal.

    Goal position = cube's settled XY + (settled_z + goal_height_m) per env.
    Uses the same per-env counter as success_bonus reward — both stay in sync.
    """
    from rpd_tasks.common.mdp.rewards import _update_success_counter

    required_steps = max(1, round(seconds_at_goal / env.step_dt))
    steps = _update_success_counter(env, settle_time_s, goal_height_m, tolerance_goal, object_cfg)
    return steps >= required_steps


def object_lifted_and_grasped(
    env: ManagerBasedRLEnv,
    min_lift: float = 0.10,
    gripper_close_threshold: float = 0.035,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    finger_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Terminate (success) when cube is lifted >= min_lift AND gripper is closed.

    Grasp is detected via finger joint positions: both fingers below
    ``gripper_close_threshold`` (Franka open=0.04 m, grasping 5 cm cube ~0.025 m).
    Does not require a ContactSensor.
    """
    from isaaclab.assets import Articulation

    obj: RigidObject = env.scene[object_cfg.name]
    initial_z = obj.data.default_root_state[:, 2]
    is_lifted = (obj.data.root_pos_w[:, 2] - initial_z) >= min_lift

    robot: Articulation = env.scene[finger_cfg.name]
    finger_pos = robot.data.joint_pos[:, finger_cfg.joint_ids]
    is_grasping = finger_pos.max(dim=1).values < gripper_close_threshold

    return is_lifted & is_grasping


def object_lifted_while_grasped(
    env: ManagerBasedRLEnv,
    min_lift: float = 0.10,
    min_contact_force: float = 0.5,
    lin_thresh: float = 0.1,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    contact_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces"),
) -> torch.Tensor:
    """Terminate (success) when cube is grasped, lifted >= min_lift, and roughly static.

    Conditions (all must hold):
      1. Both finger links have contact force > min_contact_force on the cube.
      2. cube_z - spawn_z >= min_lift (10 cm by default).
      3. ||cube linear velocity|| < lin_thresh — cube is not still swinging.
    """
    from isaaclab.sensors import ContactSensor

    obj: RigidObject = env.scene[object_cfg.name]
    contact_sensor: ContactSensor = env.scene[contact_cfg.name]

    # 1. Grasp: both finger links must touch the cube
    force_matrix = contact_sensor.data.force_matrix_w  # (N, 2, 1, 3)
    force_mags = torch.norm(force_matrix, dim=-1).squeeze(-1)  # (N, 2)
    is_grasped = (force_mags > min_contact_force).all(dim=-1)  # (N,)

    # 2. Height
    initial_z = obj.data.default_root_state[:, 2]
    is_lifted = (obj.data.root_pos_w[:, 2] - initial_z) >= min_lift  # (N,)

    # 3. Static: cube linear speed below threshold
    lin_speed = torch.norm(obj.data.root_lin_vel_w, dim=1)  # (N,)
    is_static = lin_speed < lin_thresh  # (N,)

    return is_grasped & is_lifted & is_static


def peg_upright_at_height(
    env: ManagerBasedRLEnv,
    minimal_height: float = 0.10,
    upright_threshold: float = 0.85,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """Terminate when the peg is lifted above ``minimal_height`` AND is upright.

    Upright is measured as cos(angle_to_world_up) > ``upright_threshold``.
    """
    peg: RigidObject = env.scene[object_cfg.name]
    is_lifted = peg.data.root_pos_w[:, 2] > minimal_height
    quat = peg.data.root_quat_w
    x, y = quat[:, 1], quat[:, 2]
    alignment = 1.0 - 2.0 * (x * x + y * y)
    is_upright = alignment > upright_threshold
    return is_lifted & is_upright
