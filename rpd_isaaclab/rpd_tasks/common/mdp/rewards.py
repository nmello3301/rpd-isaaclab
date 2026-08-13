# -*- coding: utf-8 -*-
from __future__ import annotations

"""Custom reward functions for RPD manipulation tasks.

All functions follow the IsaacLab convention:
  - First argument is ``env: ManagerBasedRLEnv``
  - Remaining arguments are hyperparameters or SceneEntityCfg references
  - Return shape: (num_envs,)
"""

from typing import TYPE_CHECKING

import torch

from isaaclab.assets import RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import FrameTransformer
from isaaclab.utils.math import combine_frame_transforms

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


# ---------------------------------------------------------------------------
# Shared single-object rewards (used by PickCube, PushCube, PullCube, …)
# ---------------------------------------------------------------------------


def object_ee_distance(
    env: ManagerBasedRLEnv,
    std: float,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
) -> torch.Tensor:
    """Tanh-kernel reward for end-effector reaching the target object.

    reward = 1 - tanh(||ee_pos - obj_pos|| / std)
    """
    obj: RigidObject = env.scene[object_cfg.name]
    ee_frame: FrameTransformer = env.scene[ee_frame_cfg.name]
    obj_pos_w = obj.data.root_pos_w  # (N, 3)
    ee_pos_w = ee_frame.data.target_pos_w[..., 0, :]  # (N, 3)
    dist = torch.norm(obj_pos_w - ee_pos_w, dim=1)  # (N,)
    return 1.0 - torch.tanh(dist / std)


def object_ee_distance_on_table(
    env: ManagerBasedRLEnv,
    std: float,
    cube_min_height: float = 0.04,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
) -> torch.Tensor:
    """EE-to-cube reaching reward, gated to zero when cube falls below cube_min_height.

    Prevents the drop-exploit: the policy cannot farm reaching reward while the
    cube is falling off the table.  Returns the standard tanh-kernel reward when
    cube z >= cube_min_height, and 0.0 otherwise.
    """
    obj: RigidObject = env.scene[object_cfg.name]
    ee_frame: FrameTransformer = env.scene[ee_frame_cfg.name]
    obj_pos_w = obj.data.root_pos_w
    ee_pos_w = ee_frame.data.target_pos_w[..., 0, :]
    dist = torch.norm(obj_pos_w - ee_pos_w, dim=1)
    on_table = (obj_pos_w[:, 2] >= cube_min_height).float()
    return (1.0 - torch.tanh(dist / std)) * on_table


def object_goal_distance_on_table(
    env: ManagerBasedRLEnv,
    std: float,
    command_name: str,
    cube_min_height: float = 0.04,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """Tanh-kernel cube-to-goal distance reward, gated to zero when cube falls off table.

    Same as object_goal_distance_flat but multiplied by a binary on-table gate
    (cube z >= cube_min_height).  This eliminates the incentive to push the cube
    off the table: once the cube falls, this term immediately returns 0 until the
    episode resets and the cube is back on the table.
    """
    robot: RigidObject = env.scene[robot_cfg.name]
    obj: RigidObject = env.scene[object_cfg.name]
    command = env.command_manager.get_command(command_name)
    des_pos_b = command[:, :3]
    des_pos_w, _ = combine_frame_transforms(robot.data.root_pos_w, robot.data.root_quat_w, des_pos_b)
    dist = torch.norm(des_pos_w - obj.data.root_pos_w, dim=1)
    on_table = (obj.data.root_pos_w[:, 2] >= cube_min_height).float()
    return (1.0 - torch.tanh(dist / std)) * on_table


def object_is_lifted(
    env: ManagerBasedRLEnv,
    minimal_height: float,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """Binary reward: 1.0 when object center is above ``minimal_height``, else 0.0."""
    obj: RigidObject = env.scene[object_cfg.name]
    return torch.where(obj.data.root_pos_w[:, 2] > minimal_height, 1.0, 0.0)


def object_lift_proportional(
    env: ManagerBasedRLEnv,
    max_height: float,
    min_height: float = 0.0,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """Proportional reward that grows linearly with lift height.

    reward = clamp(current_z - initial_z, 0, max_height) / max_height

    Gated by ``min_height``: returns 0.0 until the cube is lifted above that
    threshold, preventing the agent from scoring by pushing along the table.
    """
    obj: RigidObject = env.scene[object_cfg.name]
    initial_z = obj.data.default_root_state[:, 2]
    lift = (obj.data.root_pos_w[:, 2] - initial_z).clamp(min=0.0, max=max_height)
    gate = (lift >= min_height).float()
    return gate * lift / max_height


def object_goal_distance(
    env: ManagerBasedRLEnv,
    std: float,
    minimal_height: float,
    command_name: str,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """Tanh-kernel reward for object tracking a 3-D command goal.

    Active only when the object is above ``minimal_height`` (i.e. lifted).
    Used by PickCube where the object must be airborne before tracking the goal.
    """
    robot: RigidObject = env.scene[robot_cfg.name]
    obj: RigidObject = env.scene[object_cfg.name]
    command = env.command_manager.get_command(command_name)
    des_pos_b = command[:, :3]  # in robot-root frame
    des_pos_w, _ = combine_frame_transforms(robot.data.root_pos_w, robot.data.root_quat_w, des_pos_b)
    dist = torch.norm(des_pos_w - obj.data.root_pos_w, dim=1)
    initial_z = obj.data.default_root_state[:, 2]
    is_lifted = (obj.data.root_pos_w[:, 2] - initial_z) > minimal_height
    return is_lifted * (1.0 - torch.tanh(dist / std))


def object_goal_distance_flat(
    env: ManagerBasedRLEnv,
    std: float,
    command_name: str,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """Tanh-kernel reward for object reaching a command goal, no height requirement.

    Used by PushCube, PullCube, RollBall and PokeCube where the object stays on the table.
    """
    robot: RigidObject = env.scene[robot_cfg.name]
    obj: RigidObject = env.scene[object_cfg.name]
    command = env.command_manager.get_command(command_name)
    des_pos_b = command[:, :3]
    des_pos_w, _ = combine_frame_transforms(robot.data.root_pos_w, robot.data.root_quat_w, des_pos_b)
    dist = torch.norm(des_pos_w - obj.data.root_pos_w, dim=1)
    return 1.0 - torch.tanh(dist / std)


# ---------------------------------------------------------------------------
# PickCube lift-success reward
# ---------------------------------------------------------------------------


def lift_success_time_normalized(
    env: ManagerBasedRLEnv,
    min_lift: float = 0.10,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """Reward for lifting the object ``min_lift`` metres above its initial z position.

    Normalized by remaining episode time so that completing the task sooner
    yields a higher reward:
        reward = is_lifted * (1 - current_step / max_episode_steps)
    """
    obj: RigidObject = env.scene[object_cfg.name]
    initial_z = obj.data.default_root_state[:, 2]
    is_lifted = (obj.data.root_pos_w[:, 2] - initial_z >= min_lift).float()
    episode_length = env.episode_length_buf.float().clamp(min=1)
    return is_lifted / episode_length


# ---------------------------------------------------------------------------
# LiftPegUpright rewards
# ---------------------------------------------------------------------------


def peg_upright(
    env: ManagerBasedRLEnv,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """Reward for the peg's local Z-axis aligning with the world Z-axis (upright).

    Derived from the rotation matrix column: R[:,2] = [2(xz+wy), 2(yz-wx), 1-2(x²+y²)].
    The z-component ``1 - 2*(x² + y²)`` equals cos(angle_to_world_up), clamped to [0,1].
    """
    peg: RigidObject = env.scene[object_cfg.name]
    quat = peg.data.root_quat_w  # (N, 4) as (w, x, y, z)
    x, y = quat[:, 1], quat[:, 2]
    alignment = 1.0 - 2.0 * (x * x + y * y)
    return torch.clamp(alignment, 0.0, 1.0)


def object_lifted_and_upright(
    env: ManagerBasedRLEnv,
    minimal_height: float,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """Combined reward: object must be lifted AND upright simultaneously.

    Multiplies the binary lift indicator by the upright alignment score.
    Designed for the LiftPegUpright task where full reward requires both.
    """
    peg: RigidObject = env.scene[object_cfg.name]
    is_lifted = (peg.data.root_pos_w[:, 2] > minimal_height).float()
    quat = peg.data.root_quat_w
    x, y = quat[:, 1], quat[:, 2]
    alignment = torch.clamp(1.0 - 2.0 * (x * x + y * y), 0.0, 1.0)
    return is_lifted * alignment


# ---------------------------------------------------------------------------
# StackCube rewards
# ---------------------------------------------------------------------------


def top_cube_over_bottom_cube(
    env: ManagerBasedRLEnv,
    std: float,
    upper_object_cfg: SceneEntityCfg = SceneEntityCfg("cube_red"),
    lower_object_cfg: SceneEntityCfg = SceneEntityCfg("cube_green"),
) -> torch.Tensor:
    """Reward for the upper cube being directly above the lower cube (XY alignment).

    Active only when the upper cube is higher than the lower cube center.
    """
    upper: RigidObject = env.scene[upper_object_cfg.name]
    lower: RigidObject = env.scene[lower_object_cfg.name]
    horizontal_dist = torch.norm(upper.data.root_pos_w[:, :2] - lower.data.root_pos_w[:, :2], dim=1)
    is_above = upper.data.root_pos_w[:, 2] > lower.data.root_pos_w[:, 2]
    return is_above.float() * (1.0 - torch.tanh(horizontal_dist / std))


def top_cube_on_bottom_cube(
    env: ManagerBasedRLEnv,
    std: float,
    upper_object_cfg: SceneEntityCfg = SceneEntityCfg("cube_red"),
    lower_object_cfg: SceneEntityCfg = SceneEntityCfg("cube_green"),
    cube_height: float = 0.05,
) -> torch.Tensor:
    """Reward for placing the upper cube onto the lower cube's top surface.

    Target position = lower cube center + (0, 0, cube_height).
    Active only when upper cube is above lower cube center.
    """
    upper: RigidObject = env.scene[upper_object_cfg.name]
    lower: RigidObject = env.scene[lower_object_cfg.name]
    target_pos = lower.data.root_pos_w.clone()
    target_pos[:, 2] = lower.data.root_pos_w[:, 2] + cube_height
    dist = torch.norm(upper.data.root_pos_w - target_pos, dim=1)
    is_above = upper.data.root_pos_w[:, 2] > lower.data.root_pos_w[:, 2]
    return is_above.float() * (1.0 - torch.tanh(dist / std))


# ---------------------------------------------------------------------------
# Tool-use rewards (PullCubeTool, PokeCube)
# ---------------------------------------------------------------------------


def tool_near_object(
    env: ManagerBasedRLEnv,
    std: float,
    tool_cfg: SceneEntityCfg = SceneEntityCfg("tool"),
    object_cfg: SceneEntityCfg = SceneEntityCfg("cube"),
) -> torch.Tensor:
    """Tanh-kernel reward for a tool (hook/rod) being close to the target object.

    Used as a proxy for tool-object contact in the absence of a contact sensor.
    """
    tool: RigidObject = env.scene[tool_cfg.name]
    obj: RigidObject = env.scene[object_cfg.name]
    dist = torch.norm(tool.data.root_pos_w - obj.data.root_pos_w, dim=1)
    return 1.0 - torch.tanh(dist / std)


# ---------------------------------------------------------------------------
# PickCube internal helpers — not exported as reward terms
# ---------------------------------------------------------------------------


def _finger_midpoint(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """(N, 3) midpoint between panda_leftfinger and panda_rightfinger."""
    from isaaclab.assets import Articulation

    robot: Articulation = env.scene[robot_cfg.name]
    finger_pos = robot.data.body_pos_w[:, robot_cfg.body_ids, :]  # (N, 2, 3)
    return (finger_pos[:, 0, :] + finger_pos[:, 1, :]) * 0.5  # (N, 3)


def _finger_separation(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """(N,) Euclidean separation between panda_leftfinger and panda_rightfinger."""
    from isaaclab.assets import Articulation

    robot: Articulation = env.scene[robot_cfg.name]
    finger_pos = robot.data.body_pos_w[:, robot_cfg.body_ids, :]  # (N, 2, 3)
    return torch.norm(finger_pos[:, 0, :] - finger_pos[:, 1, :], dim=1)  # (N,)


def _get_cube_goal(
    env: ManagerBasedRLEnv,
    settle_time_s: float,
    goal_height_m: float,
    object_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """(N, 3) goal = (cube_start_xy, cube_start_z + goal_height_m).

    cube_start is captured once per episode after settle_time_s seconds then frozen.
    Between reset and the capture step the previous episode's value is reused
    (or the initial spawn position on the very first episode).
    Cached by common_step_counter — safe to call from multiple reward terms.
    """
    obj: RigidObject = env.scene[object_cfg.name]
    settle_step = max(1, round(settle_time_s / env.step_dt))

    if not hasattr(env, "_pc_cube_start") or env._pc_cube_start.shape[0] != env.num_envs:
        env._pc_cube_start = obj.data.root_pos_w[:, :3].clone()
        env._pc_cube_goal = env._pc_cube_start.clone()
        env._pc_cube_goal[:, 2] = env._pc_cube_start[:, 2] + goal_height_m
        env._pc_goal_last_update = -1

    if env.common_step_counter != env._pc_goal_last_update:
        env._pc_goal_last_update = env.common_step_counter
        # Capture on step 1 (first step after reset), before any agent action
        # has moved the cube. Using settle_step (100 steps / 2 s) caused the goal
        # to be set above wherever the cube had been lifted to, producing runaway
        # targets (observed: agent pursues 1.2 m instead of 0.255 m).
        at_capture = env.episode_length_buf == 1
        if at_capture.any():
            env._pc_cube_start[at_capture] = obj.data.root_pos_w[at_capture, :3].clone()
            env._pc_cube_goal[at_capture] = env._pc_cube_start[at_capture].clone()
            env._pc_cube_goal[at_capture, 2] = env._pc_cube_start[at_capture, 2] + goal_height_m

    return env._pc_cube_goal


def _update_success_counter(
    env: ManagerBasedRLEnv,
    settle_time_s: float,
    goal_height_m: float,
    tolerance_goal: float,
    object_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Per-env counter: consecutive steps the cube has been within tolerance_goal of the goal.

    Returns a (N,) long tensor. Counter is 0 during the settling phase and resets
    to 0 whenever the cube leaves the goal radius.
    Idempotent within a single sim step (safe to call from both reward and termination).
    """
    obj: RigidObject = env.scene[object_cfg.name]
    settle_step = max(1, round(settle_time_s / env.step_dt))

    if not hasattr(env, "_pc_success_steps") or env._pc_success_steps.shape[0] != env.num_envs:
        env._pc_success_steps = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)
        env._pc_success_last_update = -1

    if env.common_step_counter == env._pc_success_last_update:
        return env._pc_success_steps
    env._pc_success_last_update = env.common_step_counter

    settling = env.episode_length_buf < settle_step
    after_settle = ~settling

    goal_pos = _get_cube_goal(env, settle_time_s, goal_height_m, object_cfg)
    dist = torch.norm(obj.data.root_pos_w[:, :3] - goal_pos, dim=1)
    at_goal = dist < tolerance_goal

    env._pc_success_steps[env.episode_length_buf <= 1] = 0
    env._pc_success_steps[after_settle & at_goal] += 1
    env._pc_success_steps[after_settle & ~at_goal] = 0

    return env._pc_success_steps


# ---------------------------------------------------------------------------
# PickCube reward terms
# ---------------------------------------------------------------------------


def reaching_cube(
    env: ManagerBasedRLEnv,
    normaliser: float = 0.5,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    robot_cfg: SceneEntityCfg = SceneEntityCfg(
        "robot", body_names=["panda_leftfinger", "panda_rightfinger"]
    ),
) -> torch.Tensor:
    """Proximity reward for the gripper midpoint approaching the cube.

    reward = clamp(1 - dist(midpoint, cube) / normaliser, 0, 1)

    Never negative: the agent cannot lose reward by moving away.
    """
    obj: RigidObject = env.scene[object_cfg.name]
    midpoint = _finger_midpoint(env, robot_cfg)
    dist = torch.norm(obj.data.root_pos_w[:, :3] - midpoint, dim=1)
    return (1.0 - dist / normaliser).clamp(0.0, 1.0)


def gripper_open_reward(
    env: ManagerBasedRLEnv,
    grasp_zone_m: float = 0.04,
    approach_zone_m: float = 0.10,
    open_scale: float = 0.08,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    robot_cfg: SceneEntityCfg = SceneEntityCfg(
        "robot", body_names=["panda_leftfinger", "panda_rightfinger"]
    ),
) -> torch.Tensor:
    """Encourages open gripper while the midpoint is in the approach zone.

    Active when:  grasp_zone_m <= dist(midpoint, cube) <= approach_zone_m
    reward = clamp(separation / open_scale, 0, 1)

    The >= at the lower bound ensures no overlap with gripper_close_reward
    (which uses strict < at the same boundary).
    """
    obj: RigidObject = env.scene[object_cfg.name]
    midpoint = _finger_midpoint(env, robot_cfg)
    dist = torch.norm(obj.data.root_pos_w[:, :3] - midpoint, dim=1)
    in_approach = ((dist >= grasp_zone_m) & (dist <= approach_zone_m)).float()
    sep = _finger_separation(env, robot_cfg)
    return in_approach * (sep / open_scale).clamp(0.0, 1.0)


def gripper_close_reward(
    env: ManagerBasedRLEnv,
    grasp_zone_m: float = 0.04,
    open_scale: float = 0.08,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    robot_cfg: SceneEntityCfg = SceneEntityCfg(
        "robot", body_names=["panda_leftfinger", "panda_rightfinger"]
    ),
) -> torch.Tensor:
    """Encourages finger closure whenever the cube is inside the grasp zone.

    Active when: dist(midpoint, cube) < grasp_zone_m
    No table-height dependency — fires regardless of whether the cube is on the
    table or airborne.
    """
    obj: RigidObject = env.scene[object_cfg.name]
    midpoint = _finger_midpoint(env, robot_cfg)
    dist = torch.norm(obj.data.root_pos_w[:, :3] - midpoint, dim=1)
    in_grasp = (dist < grasp_zone_m).float()
    sep = _finger_separation(env, robot_cfg)
    return in_grasp * (1.0 - sep / open_scale).clamp(0.0, 1.0)


def hold_reward(
    env: ManagerBasedRLEnv,
    grasp_zone_m: float = 0.04,
    max_finger_gap_m: float = 0.08,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    robot_cfg: SceneEntityCfg = SceneEntityCfg(
        "robot", body_names=["panda_leftfinger", "panda_rightfinger"]
    ),
) -> torch.Tensor:
    """Encourages maintained finger closure whenever the cube is inside the grasp zone.

    Active when: dist(midpoint, cube) < grasp_zone_m
    No table-height dependency — fires regardless of whether the cube is on the
    table or airborne.

    reward = in_grasp * clamp(1 - separation / max_finger_gap_m, 0, 1)
    """
    obj: RigidObject = env.scene[object_cfg.name]
    midpoint = _finger_midpoint(env, robot_cfg)
    dist = torch.norm(obj.data.root_pos_w[:, :3] - midpoint, dim=1)
    in_grasp = (dist < grasp_zone_m).float()
    sep = _finger_separation(env, robot_cfg)
    result = in_grasp * (1.0 - sep / max_finger_gap_m).clamp(0.0, 1.0)
    if torch.isnan(result).any() or torch.isinf(result).any():
        print("[hold_reward] WARNING: NaN or Inf detected in reward output")
    return result


def closure_pressure_reward(
    env: ManagerBasedRLEnv,
    grasp_zone_m: float = 0.04,
    approach_zone_m: float = 0.10,
    max_sep_m: float = 0.08,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    robot_cfg: SceneEntityCfg = SceneEntityCfg(
        "robot", body_names=["panda_leftfinger", "panda_rightfinger"]
    ),
) -> torch.Tensor:
    """Continuous gradient that smoothly drives finger closure as the gripper nears the cube.

    The optimal finger separation decreases linearly with distance:
        target_sep = max_sep * clamp(dist / grasp_zone, 0, 1)

    At approach_zone (10 cm): target_sep = max_sep (fully open) — approaching correctly.
    At grasp_zone   ( 4 cm): target_sep = max_sep (still open) — transition point.
    At 0 cm                : target_sep = 0       (fully closed) — cube grasped.

    reward = clamp(1 - |sep - target_sep| / max_sep, 0, 1)
           × clamp(1 - dist / approach_zone, 0, 1)

    The proximity factor fades the reward to zero beyond approach_zone so it
    does not interfere with long-range reaching behaviour.
    """
    obj: RigidObject = env.scene[object_cfg.name]
    midpoint = _finger_midpoint(env, robot_cfg)
    dist = torch.norm(obj.data.root_pos_w[:, :3] - midpoint, dim=1)
    sep = _finger_separation(env, robot_cfg)

    target_sep = max_sep_m * (dist / grasp_zone_m).clamp(0.0, 1.0)
    alignment = (1.0 - (sep - target_sep).abs() / max_sep_m).clamp(0.0, 1.0)
    proximity = (1.0 - dist / approach_zone_m).clamp(0.0, 1.0)

    return alignment * proximity


def lift_reward(
    env: ManagerBasedRLEnv,
    settle_time_s: float = 2.0,
    goal_height_m: float = 0.20,
    grasp_zone_m: float = 0.04,
    lift_normaliser_scale: float = 2.0,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    robot_cfg: SceneEntityCfg = SceneEntityCfg(
        "robot", body_names=["panda_leftfinger", "panda_rightfinger"]
    ),
) -> torch.Tensor:
    """Proportional reward for lifting the cube toward the goal, with overshoot penalty.

    Active only when the gripper midpoint is within grasp_zone_m of the cube.

    The normalisation denominator is ``goal_height_m * lift_normaliser_scale``.
    A value of 2.0 (default) keeps the gradient nonzero across the full lift
    trajectory.  Larger values widen the gradient further (more forgiving ramp);
    smaller values steepen it (sharper peak near the goal).

    Overshoot penalty: any height above goal_z subtracts proportionally using
    the same denominator, so the reward peaks at exactly goal_z and falls off
    symmetrically above it.

    Combined shape (before grasp gate, normaliser_scale = 2.0):
        cube at table  (dist ≈ goal_height_m) : reward ≈ 0.5
        cube at goal   (dist = 0)             : reward = 1.0  ← peak
        cube 10 cm above goal                 : reward ≈ 0.75
        cube 20 cm above goal                 : reward ≈ 0.5
    """
    obj: RigidObject = env.scene[object_cfg.name]
    midpoint = _finger_midpoint(env, robot_cfg)
    dist_to_cube = torch.norm(obj.data.root_pos_w[:, :3] - midpoint, dim=1)
    in_grasp = (dist_to_cube < grasp_zone_m).float()

    goal_pos = _get_cube_goal(env, settle_time_s, goal_height_m, object_cfg)
    cube_z = obj.data.root_pos_w[:, 2]
    goal_z = goal_pos[:, 2]

    normaliser = lift_normaliser_scale * goal_height_m
    dist_to_goal = torch.norm(obj.data.root_pos_w[:, :3] - goal_pos, dim=1)
    approach_reward = (1.0 - dist_to_goal / normaliser).clamp(0.0, 1.0)

    overshoot = (cube_z - goal_z).clamp(min=0.0)
    overshoot_penalty = overshoot / normaliser

    return in_grasp * (approach_reward - overshoot_penalty).clamp(0.0, 1.0)


def new_best_distance_reward(
    env: ManagerBasedRLEnv,
    std: float = 0.15,
    milestone_m: float = 0.02,
    command_name: str = "object_pose",
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """One-time bonus each time the cube crosses a new 2 cm milestone toward the goal.

    The distance to the goal is discretised into bands of width `milestone_m`
    (default 2 cm).  When the cube first enters a closer band the agent receives:

        reward = 1 - tanh(curr_dist / std)

    so bonuses grow progressively larger as the cube nears the goal:
      dist = 0.30 m  (band 15)  →  reward ≈ 0.04   (cube far from goal)
      dist = 0.10 m  (band  5)  →  reward ≈ 0.42   (real progress)
      dist = 0.03 m  (band  1)  →  reward ≈ 0.81   (cube nearly at goal)

    Each milestone band fires at most once per episode.  The band tracker
    resets at episode start.  Subsequent calls within the same sim step
    return the cached value.
    """
    robot: RigidObject = env.scene[robot_cfg.name]
    obj: RigidObject = env.scene[object_cfg.name]
    command = env.command_manager.get_command(command_name)
    des_pos_b = command[:, :3]
    des_pos_w, _ = combine_frame_transforms(
        robot.data.root_pos_w, robot.data.root_quat_w, des_pos_b
    )
    curr_dist = (des_pos_w - obj.data.root_pos_w[:, :3]).norm(dim=1)
    # Integer band index: lower = closer to goal
    curr_milestone = (curr_dist / milestone_m).long()

    if not hasattr(env, "_nbd_best_milestone") or env._nbd_best_milestone.shape[0] != env.num_envs:
        env._nbd_best_milestone = curr_milestone.clone()
        env._nbd_step = -1
        env._nbd_cache = torch.zeros(env.num_envs, device=env.device)

    if env.common_step_counter == env._nbd_step:
        return env._nbd_cache

    env._nbd_step = env.common_step_counter

    # Reset per-episode milestone tracker on the first step after reset
    reset_mask = env.episode_length_buf <= 1
    env._nbd_best_milestone[reset_mask] = curr_milestone[reset_mask]

    # Fire when entering a strictly closer band (not on reset step)
    improved = (curr_milestone < env._nbd_best_milestone) & ~reset_mask
    reward = torch.zeros(env.num_envs, device=env.device)
    reward[improved] = 1.0 - torch.tanh(curr_dist[improved] / std)
    env._nbd_best_milestone[improved] = curr_milestone[improved]

    env._nbd_cache = reward
    return reward


def gripper_contact_reward(
    env: ManagerBasedRLEnv,
    threshold: float = 0.08,
    sharpness: float = 20.0,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
) -> torch.Tensor:
    """Soft binary reward for EE-cube contact.

    Returns ~1.0 when EE centre is within ``threshold`` metres of the cube centre,
    ~0.0 when further away.  A sigmoid boundary provides a narrow gradient band
    near the contact surface so the agent can learn to reach without getting a
    dense reward signal across the full workspace.

    sharpness controls how step-like the sigmoid is:
      sharpness=10  → ~4 cm transition band
      sharpness=20  → ~2 cm transition band (default, nearly binary)
    """
    obj: RigidObject = env.scene[object_cfg.name]
    ee_frame: FrameTransformer = env.scene[ee_frame_cfg.name]
    ee_pos = ee_frame.data.target_pos_w[..., 0, :]
    dist = (ee_pos - obj.data.root_pos_w[:, :3]).norm(dim=1)
    return torch.sigmoid(sharpness * (threshold - dist))


def contact_gated_cube_progress(
    env: ManagerBasedRLEnv,
    contact_threshold: float = 0.08,
    command_name: str = "object_pose",
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """Per-step cube progress toward goal, only while the EE is in contact with the cube.

    reward = contact_gate × (dist(t-1) − dist(t))

    contact_gate = 1 when dist(ee, cube) < contact_threshold, else 0.

    Prevents the agent from scoring progress by tapping the cube once and
    retreating — it must maintain contact throughout the push.
    Zero on the first step of each episode.  Idempotent within a step.
    """
    robot: RigidObject = env.scene[robot_cfg.name]
    obj: RigidObject = env.scene[object_cfg.name]
    ee_frame: FrameTransformer = env.scene[ee_frame_cfg.name]

    cube_pos = obj.data.root_pos_w[:, :3]
    ee_pos = ee_frame.data.target_pos_w[..., 0, :]

    command = env.command_manager.get_command(command_name)
    des_pos_b = command[:, :3]
    des_pos_w, _ = combine_frame_transforms(
        robot.data.root_pos_w, robot.data.root_quat_w, des_pos_b
    )
    curr_dist = (des_pos_w - cube_pos).norm(dim=1)
    dist_ee_cube = (ee_pos - cube_pos).norm(dim=1)

    if (
        not hasattr(env, "_cgp_prev_dist")
        or env._cgp_prev_dist.shape[0] != env.num_envs
    ):
        env._cgp_prev_dist = curr_dist.clone()
        env._cgp_step = -1
        env._cgp_cache = torch.zeros(env.num_envs, device=env.device)

    if env.common_step_counter == env._cgp_step:
        return env._cgp_cache

    env._cgp_step = env.common_step_counter

    is_first = env.episode_length_buf <= 1
    in_contact = (dist_ee_cube < contact_threshold)

    progress = env._cgp_prev_dist - curr_dist
    progress[is_first] = 0.0
    result = in_contact.float() * progress

    env._cgp_prev_dist = curr_dist.clone()
    env._cgp_cache = result.clone()

    return result


def gripper_behind_cube_reward(
    env: ManagerBasedRLEnv,
    std: float = 0.1,
    command_name: str = "object_pose",
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """Reward for positioning the EE behind the cube relative to the goal direction.

    'Behind' means the EE is on the opposite side of the cube from the goal, so
    that a forward push moves the cube toward the target.

    reward = alignment × proximity
      alignment = dot(norm(cube − ee), norm(goal − cube))
                  +1.0 when EE is directly behind the cube
                  −1.0 when EE is directly in front (between cube and goal)
       proximity = 1 − tanh(||ee − cube|| / std)
                  scales the reward toward 1 as the EE approaches the cube,
                  so correct alignment matters most at contact range
    """
    robot: RigidObject = env.scene[robot_cfg.name]
    obj: RigidObject = env.scene[object_cfg.name]
    ee_frame: FrameTransformer = env.scene[ee_frame_cfg.name]

    cube_pos = obj.data.root_pos_w[:, :3]           # (N, 3)
    ee_pos = ee_frame.data.target_pos_w[..., 0, :]  # (N, 3)

    command = env.command_manager.get_command(command_name)
    des_pos_b = command[:, :3]
    goal_pos_w, _ = combine_frame_transforms(
        robot.data.root_pos_w, robot.data.root_quat_w, des_pos_b
    )

    # Unit vector: cube → goal (push direction)
    cube_to_goal = goal_pos_w - cube_pos
    cube_to_goal_unit = cube_to_goal / (cube_to_goal.norm(dim=1, keepdim=True) + 1e-6)

    # Unit vector: EE → cube
    ee_to_cube = cube_pos - ee_pos
    ee_to_cube_unit = ee_to_cube / (ee_to_cube.norm(dim=1, keepdim=True) + 1e-6)

    # Cosine similarity: +1 = EE directly behind cube, -1 = EE directly in front
    alignment = (ee_to_cube_unit * cube_to_goal_unit).sum(dim=1)  # (N,)

    # Proximity: amplifies reward when EE is close to the cube
    dist_ee_cube = (ee_pos - cube_pos).norm(dim=1)  # (N,)
    proximity = 1.0 - torch.tanh(dist_ee_cube / std)  # (N,) in [0, 1]

    return alignment * proximity


def object_goal_progress(
    env: ManagerBasedRLEnv,
    command_name: str = "object_pose",
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """Per-step progress toward goal: reward = dist(t-1) − dist(t).

    Positive when the object moved closer to goal this step, negative when it
    moved away.  Zero on the first step of each episode (no previous reference).

    Idempotent: repeated calls within the same sim step return a cached value so
    the reward manager can call it multiple times without double-counting.

    Works for any flat-table goal task (push, pull, slide, …) because it uses the
    command manager goal rather than a hard-coded direction.
    """
    robot: RigidObject = env.scene[robot_cfg.name]
    obj: RigidObject = env.scene[object_cfg.name]
    command = env.command_manager.get_command(command_name)
    des_pos_b = command[:, :3]
    des_pos_w, _ = combine_frame_transforms(
        robot.data.root_pos_w, robot.data.root_quat_w, des_pos_b
    )
    curr_dist = torch.norm(des_pos_w - obj.data.root_pos_w[:, :3], dim=1)

    if (
        not hasattr(env, "_obj_goal_prog_prev_dist")
        or env._obj_goal_prog_prev_dist.shape[0] != env.num_envs
    ):
        env._obj_goal_prog_prev_dist = curr_dist.clone()
        env._obj_goal_prog_step = -1
        env._obj_goal_prog_cache = torch.zeros(env.num_envs, device=env.device)

    if env.common_step_counter == env._obj_goal_prog_step:
        return env._obj_goal_prog_cache

    env._obj_goal_prog_step = env.common_step_counter

    is_first = env.episode_length_buf <= 1
    progress = env._obj_goal_prog_prev_dist - curr_dist
    progress[is_first] = 0.0

    env._obj_goal_prog_prev_dist = curr_dist.clone()
    env._obj_goal_prog_cache = progress.clone()

    return progress


def flat_goal_success_bonus(
    env: ManagerBasedRLEnv,
    command_name: str = "object_pose",
    threshold: float = 0.03,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """Sparse reward: 1.0 when the object reaches the flat (table-level) goal.

    Used by PushCube and PullCube. Since the episode terminates via
    ``object_reached_goal`` at the same threshold, this fires effectively once
    per episode on the success step, delivering a large one-shot bonus.
    """
    robot: RigidObject = env.scene[robot_cfg.name]
    obj: RigidObject = env.scene[object_cfg.name]
    command = env.command_manager.get_command(command_name)
    des_pos_b = command[:, :3]
    des_pos_w, _ = combine_frame_transforms(robot.data.root_pos_w, robot.data.root_quat_w, des_pos_b)
    dist = torch.norm(des_pos_w - obj.data.root_pos_w[:, :3], dim=1)
    return (dist < threshold).float()


def object_height_penalty(
    env: ManagerBasedRLEnv,
    min_height: float = 0.04,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """Binary penalty: 1.0 (multiplied by negative weight) when object center is below
    min_height. Used to punish the object falling off the table.

    With weight=-100 this fires a -100 per-step penalty whenever the cube goes
    below the table surface, making the drop-and-short-episode exploit unprofitable.
    """
    obj: RigidObject = env.scene[object_cfg.name]
    return (obj.data.root_pos_w[:, 2] < min_height).float()


def cube_past_goal_penalty(
    env: ManagerBasedRLEnv,
    command_name: str = "object_pose",
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """Per-step penalty proportional to how far the cube has passed the goal in X.

    penalty = clamp(cube_x − goal_x, 0, ∞)

    Fires every step the cube is past goal_x, not just at the terminal overshoot step.
    Because it accumulates each step, it is felt throughout the episode rather than
    being discounted to near-zero by γ^T.  Use a large negative weight (e.g. −500).

    Unlike object_overshot_penalty (binary, terminal), this is continuous and
    proportional — it teaches the policy to stop as soon as the cube crosses goal_x
    rather than waiting for the 5 cm termination threshold.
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
    return (cube_x - goal_x).clamp(min=0.0)


def object_overshot_penalty(
    env: ManagerBasedRLEnv,
    overshoot_m: float = 0.05,
    command_name: str = "object_pose",
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """Binary penalty: 1.0 when the cube overshoots the goal in the X axis by more
    than ``overshoot_m`` metres.

    Fires on the terminal step of an overshoot episode (episode also ends via the
    matching termination condition).  Use a large negative weight (e.g. -200) so the
    one-shot penalty is comparable in magnitude to the success bonus.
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
    return (cube_x > (goal_x + overshoot_m)).float()


def object_lifted_penalty(
    env: ManagerBasedRLEnv,
    max_height: float = 0.07,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """Binary penalty: 1.0 (multiplied by negative weight) when cube center exceeds
    max_height. Discourages the policy from picking up the cube.

    Cube rests at z=0.055 m; max_height=0.07 m triggers after 1.5 cm of lift,
    which catches any grasp-and-lift behaviour while allowing minor physics jitter.
    Use a large negative weight (e.g. -20) to make lifting unprofitable.
    """
    obj: RigidObject = env.scene[object_cfg.name]
    return (obj.data.root_pos_w[:, 2] > max_height).float()


def ee_above_cube_penalty(
    env: ManagerBasedRLEnv,
    margin: float = 0.0,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
) -> torch.Tensor:
    """Penalty proportional to how far the EE is above the cube height.

    penalty = clamp(ee_z − cube_z − margin, 0, ∞)

    Returns 0 when the EE is at or below cube_z + margin.
    Grows linearly above that threshold.
    Use with a negative weight (e.g. −20) to discourage overhead approaches.
    """
    obj: RigidObject = env.scene[object_cfg.name]
    ee_frame: FrameTransformer = env.scene[ee_frame_cfg.name]
    cube_z = obj.data.root_pos_w[:, 2]
    ee_z = ee_frame.data.target_pos_w[..., 0, 2]
    return (ee_z - cube_z - margin).clamp(min=0.0)


def ee_height_at_cube_reward(
    env: ManagerBasedRLEnv,
    target_height: float = 0.055,
    height_std: float = 0.03,
    proximity_std: float = 0.20,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
) -> torch.Tensor:
    """Reward the EE for matching the cube's height when nearby — promotes a side approach.

    reward = proximity × height_match
      proximity    = 1 − tanh(dist(ee, cube) / proximity_std)   peaks at 1 when touching
      height_match = 1 − tanh(|ee_z − target_height| / height_std)  peaks when at cube level

    With default target_height=0.055 m (cube resting z) and height_std=0.03 m:
      • EE at cube height  → height_match ≈ 1.0
      • EE 5 cm above cube → height_match ≈ 0.54  (gradient still useful)
      • EE 10 cm above cube → height_match ≈ 0.10 (near-zero, approach from above penalised)

    Combined with gripper_behind_cube_reward this shapes the full two-phase behaviour:
      1. Get behind the cube at table height.
      2. Push forward at low height — cube never leaves the table.
    """
    obj: RigidObject = env.scene[object_cfg.name]
    ee_frame: FrameTransformer = env.scene[ee_frame_cfg.name]

    cube_pos = obj.data.root_pos_w[:, :3]
    ee_pos = ee_frame.data.target_pos_w[..., 0, :]

    dist_ee_cube = (ee_pos - cube_pos).norm(dim=1)
    proximity = 1.0 - torch.tanh(dist_ee_cube / proximity_std)

    height_err = (ee_pos[:, 2] - target_height).abs()
    height_match = 1.0 - torch.tanh(height_err / height_std)

    return proximity * height_match


def gripper_closed_reward(
    env: ManagerBasedRLEnv,
    max_sep: float = 0.08,
    robot_cfg: SceneEntityCfg = SceneEntityCfg(
        "robot", body_names=["panda_leftfinger", "panda_rightfinger"]
    ),
) -> torch.Tensor:
    """Continuous reward for keeping the gripper fully closed.

    reward = 1 - clamp(separation / max_sep, 0, 1)

    = 1.0 when fingers are fully together (separation = 0)
    = 0.0 when fingers are fully open   (separation >= max_sep)

    Encourages a closed-gripper push strategy: the flat fingertip surface
    contacts the cube from the side rather than grasping over the top.
    """
    sep = _finger_separation(env, robot_cfg)
    return (1.0 - (sep / max_sep).clamp(0.0, 1.0))


def success_bonus(
    env: ManagerBasedRLEnv,
    settle_time_s: float = 2.0,
    goal_height_m: float = 0.20,
    tolerance_goal: float = 0.04,
    seconds_at_goal: float = 3.0,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """One-time binary bonus on the step the cube-held-at-goal condition fires.

    Returns 1.0 when the cube has been within tolerance_goal of cube_goal for
    seconds_at_goal consecutive seconds (after the settling phase).
    """
    required_steps = max(1, round(seconds_at_goal / env.step_dt))
    steps = _update_success_counter(
        env, settle_time_s, goal_height_m, tolerance_goal, object_cfg
    )
    return (steps >= required_steps).float()


# ---------------------------------------------------------------------------
# StackCube-specific rewards
# ---------------------------------------------------------------------------


def gripper_close_below_height(
    env: ManagerBasedRLEnv,
    grasp_zone_m: float = 0.04,
    gate_height_m: float = 0.10,
    open_scale: float = 0.08,
    object_cfg: SceneEntityCfg = SceneEntityCfg("cube_red"),
    robot_cfg: SceneEntityCfg = SceneEntityCfg(
        "robot", body_names=["panda_leftfinger", "panda_rightfinger"]
    ),
) -> torch.Tensor:
    """Gripper close reward gated OFF when the object is above gate_height_m.

    Prevents the absorbing state where the agent grips the lifted cube and
    stays still (since gripper_close keeps firing while holding aloft).
    Only rewards closure when the object is still near the table.
    """
    obj: RigidObject = env.scene[object_cfg.name]
    midpoint = _finger_midpoint(env, robot_cfg)
    dist = torch.norm(obj.data.root_pos_w[:, :3] - midpoint, dim=1)
    in_grasp = (dist < grasp_zone_m).float()
    below_gate = (obj.data.root_pos_w[:, 2] < gate_height_m).float()
    sep = _finger_separation(env, robot_cfg)
    return in_grasp * below_gate * (1.0 - sep / open_scale).clamp(0.0, 1.0)


def stacking_success_bonus(
    env: ManagerBasedRLEnv,
    threshold: float = 0.025,
    upper_object_cfg: SceneEntityCfg = SceneEntityCfg("cube_red"),
    lower_object_cfg: SceneEntityCfg = SceneEntityCfg("cube_blue"),
    cube_height: float = 0.05,
) -> torch.Tensor:
    """Binary reward: 1.0 every step the upper cube is stably placed on the lower.

    Since cubes_stacked termination fires immediately on success, this effectively
    acts as a one-time bonus (episode ends before the next step fires it again).
    """
    upper: RigidObject = env.scene[upper_object_cfg.name]
    lower: RigidObject = env.scene[lower_object_cfg.name]
    target_pos = lower.data.root_pos_w.clone()
    target_pos[:, 2] = lower.data.root_pos_w[:, 2] + cube_height
    dist = torch.norm(upper.data.root_pos_w - target_pos, dim=1)
    return (dist < threshold).float()


def gripper_open_at_placement(
    env: ManagerBasedRLEnv,
    std: float = 0.05,
    open_scale: float = 0.08,
    upper_object_cfg: SceneEntityCfg = SceneEntityCfg("cube_red"),
    lower_object_cfg: SceneEntityCfg = SceneEntityCfg("cube_blue"),
    cube_height: float = 0.05,
    robot_cfg: SceneEntityCfg = SceneEntityCfg(
        "robot", body_names=["panda_leftfinger", "panda_rightfinger"]
    ),
) -> torch.Tensor:
    """Reward opening the gripper when the upper cube is near the stacked position.

    Encourages the agent to release the cube at the goal rather than continuing
    to hold it (which would not satisfy the placement condition).
    """
    upper: RigidObject = env.scene[upper_object_cfg.name]
    lower: RigidObject = env.scene[lower_object_cfg.name]
    target_pos = lower.data.root_pos_w.clone()
    target_pos[:, 2] = lower.data.root_pos_w[:, 2] + cube_height
    dist = torch.norm(upper.data.root_pos_w - target_pos, dim=1)
    near_goal = 1.0 - torch.tanh(dist / std)
    sep = _finger_separation(env, robot_cfg)
    open_ratio = (sep / open_scale).clamp(0.0, 1.0)
    return near_goal * open_ratio
