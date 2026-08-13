"""StackCube-v2: lift a red cube and stack it on top of a blue cube.

Supports RPD reward override system via RPD_REWARD_OVERRIDES env var.
Three reward modes: rw_a (phase-sequential), rw_b (gripper-gated), rw_c (curriculum).

Scene entities
--------------
- ``cube_red``  : the cube to be picked and placed
- ``cube_blue`` : the base cube (stacking target, RGB 0,0,1)
"""

import json
import os
import sys
from dataclasses import MISSING

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg
from isaaclab.controllers.differential_ik_cfg import DifferentialIKControllerCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.envs.mdp.actions.actions_cfg import DifferentialInverseKinematicsActionCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.markers.config import FRAME_MARKER_CFG
from isaaclab.sensors import FrameTransformerCfg
from isaaclab.sensors.frame_transformer.frame_transformer_cfg import OffsetCfg
from isaaclab.sim.schemas.schemas_cfg import RigidBodyPropertiesCfg
from isaaclab.utils import configclass

from isaaclab_assets.robots.franka import FRANKA_PANDA_HIGH_PD_CFG

from rpd_tasks.common import mdp
from rpd_tasks.common.scene_cfg import ManipulationSceneCfg


# ---------------------------------------------------------------------------
# RPD reward overrides
# ---------------------------------------------------------------------------


def _load_reward_overrides() -> dict:
    path = os.environ.get("RPD_REWARD_OVERRIDES")
    if path and os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


_ow = _load_reward_overrides()
_reward_mode: str = _ow.get("reward_mode", "rw_a")


##
# Scene
##


@configclass
class StackCubeSceneCfg(ManipulationSceneCfg):
    cube_red: RigidObjectCfg = MISSING
    cube_blue: RigidObjectCfg = MISSING


##
# MDP settings
##


@configclass
class ActionsCfg:
    arm_action: mdp.JointPositionActionCfg | mdp.DifferentialInverseKinematicsActionCfg = MISSING
    gripper_action: mdp.BinaryJointPositionActionCfg = MISSING


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        joint_pos = ObsTerm(func=mdp.joint_pos_rel)
        joint_vel = ObsTerm(func=mdp.joint_vel_rel)
        cube_red_position = ObsTerm(
            func=mdp.object_position_in_robot_root_frame,
            params={"object_cfg": SceneEntityCfg("cube_red")},
        )
        cube_blue_position = ObsTerm(
            func=mdp.object_position_in_robot_root_frame,
            params={"object_cfg": SceneEntityCfg("cube_blue")},
        )
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class EventCfg:
    reset_all = EventTerm(func=mdp.reset_scene_to_default, mode="reset")
    reset_cube_red = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (0.0, 0.1), "y": (0.1, 0.25), "z": (0.0, 0.0)},
            "velocity_range": {},
            "asset_cfg": SceneEntityCfg("cube_red"),
        },
    )
    reset_cube_blue = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (0.0, 0.1), "y": (-0.25, -0.1), "z": (0.0, 0.0)},
            "velocity_range": {},
            "asset_cfg": SceneEntityCfg("cube_blue"),
        },
    )


# ---------------------------------------------------------------------------
# Reward configs -- three modes
# ---------------------------------------------------------------------------


@configclass
class RewardsCfgA:
    """RW_A: Phase-sequential dense rewards (reach->grasp->lift->align->place)."""

    reaching_red_cube: RewTerm = RewTerm(
        func=mdp.reaching_cube,
        params={
            "normaliser": 0.5,
            "object_cfg": SceneEntityCfg("cube_red"),
            "robot_cfg": SceneEntityCfg("robot", body_names=["panda_leftfinger", "panda_rightfinger"]),
        },
        weight=_ow.get("reaching_red_cube", 2.0),
    )
    gripper_open: RewTerm = RewTerm(
        func=mdp.gripper_open_reward,
        params={
            "grasp_zone_m": _ow.get("grasp_zone_cm", 4.0) / 100.0,
            "approach_zone_m": _ow.get("approach_zone_cm", 10.0) / 100.0,
            "object_cfg": SceneEntityCfg("cube_red"),
            "robot_cfg": SceneEntityCfg("robot", body_names=["panda_leftfinger", "panda_rightfinger"]),
        },
        weight=_ow.get("gripper_open_w", 2.0),
    )
    gripper_close: RewTerm = RewTerm(
        func=mdp.gripper_close_reward,
        params={
            "grasp_zone_m": _ow.get("grasp_zone_cm", 4.0) / 100.0,
            "object_cfg": SceneEntityCfg("cube_red"),
            "robot_cfg": SceneEntityCfg("robot", body_names=["panda_leftfinger", "panda_rightfinger"]),
        },
        weight=_ow.get("gripper_close_w", 30.0),
    )
    lift_red_cube: RewTerm = RewTerm(
        func=mdp.object_is_lifted,
        params={"minimal_height": _ow.get("lift_height_m", 0.06), "object_cfg": SceneEntityCfg("cube_red")},
        weight=_ow.get("lift_w", 15.0),
    )
    align_above_blue: RewTerm = RewTerm(
        func=mdp.top_cube_over_bottom_cube,
        params={
            "std": _ow.get("align_std", 0.05),
            "upper_object_cfg": SceneEntityCfg("cube_red"),
            "lower_object_cfg": SceneEntityCfg("cube_blue"),
        },
        weight=_ow.get("align_w", 10.0),
    )
    stack_reward: RewTerm = RewTerm(
        func=mdp.top_cube_on_bottom_cube,
        params={
            "std": _ow.get("stack_std", 0.04),
            "upper_object_cfg": SceneEntityCfg("cube_red"),
            "lower_object_cfg": SceneEntityCfg("cube_blue"),
            "cube_height": 0.05,
        },
        weight=_ow.get("stack_w", 25.0),
    )
    success_bonus: RewTerm = RewTerm(
        func=mdp.stacking_success_bonus,
        params={
            "threshold": _ow.get("success_threshold", 0.025),
            "upper_object_cfg": SceneEntityCfg("cube_red"),
            "lower_object_cfg": SceneEntityCfg("cube_blue"),
            "cube_height": 0.05,
        },
        weight=_ow.get("success_bonus", 200.0),
    )
    action_rate: RewTerm = RewTerm(func=mdp.action_rate_l2, weight=_ow.get("action_rate", -1e-4))
    joint_vel: RewTerm = RewTerm(
        func=mdp.joint_vel_l2,
        weight=_ow.get("joint_vel", -1e-4),
        params={"asset_cfg": SceneEntityCfg("robot")},
    )


@configclass
class RewardsCfgB:
    """RW_B: Gripper-gated -- close reward disabled above lift_gate_height_m."""

    reaching_red_cube: RewTerm = RewTerm(
        func=mdp.reaching_cube,
        params={
            "normaliser": 0.5,
            "object_cfg": SceneEntityCfg("cube_red"),
            "robot_cfg": SceneEntityCfg("robot", body_names=["panda_leftfinger", "panda_rightfinger"]),
        },
        weight=_ow.get("reaching_red_cube", 3.0),
    )
    gripper_open: RewTerm = RewTerm(
        func=mdp.gripper_open_reward,
        params={
            "grasp_zone_m": _ow.get("grasp_zone_cm", 4.0) / 100.0,
            "approach_zone_m": _ow.get("approach_zone_cm", 10.0) / 100.0,
            "object_cfg": SceneEntityCfg("cube_red"),
            "robot_cfg": SceneEntityCfg("robot", body_names=["panda_leftfinger", "panda_rightfinger"]),
        },
        weight=_ow.get("gripper_open_w", 2.0),
    )
    gripper_close_gated: RewTerm = RewTerm(
        func=mdp.gripper_close_below_height,
        params={
            "grasp_zone_m": _ow.get("grasp_zone_cm", 4.0) / 100.0,
            "gate_height_m": _ow.get("lift_gate_height_m", 0.10),
            "object_cfg": SceneEntityCfg("cube_red"),
            "robot_cfg": SceneEntityCfg("robot", body_names=["panda_leftfinger", "panda_rightfinger"]),
        },
        weight=_ow.get("gripper_close_w", 50.0),
    )
    lift_red_cube: RewTerm = RewTerm(
        func=mdp.object_is_lifted,
        params={"minimal_height": _ow.get("lift_height_m", 0.06), "object_cfg": SceneEntityCfg("cube_red")},
        weight=_ow.get("lift_w", 30.0),
    )
    align_above_blue: RewTerm = RewTerm(
        func=mdp.top_cube_over_bottom_cube,
        params={
            "std": _ow.get("align_std", 0.05),
            "upper_object_cfg": SceneEntityCfg("cube_red"),
            "lower_object_cfg": SceneEntityCfg("cube_blue"),
        },
        weight=_ow.get("align_w", 20.0),
    )
    stack_reward: RewTerm = RewTerm(
        func=mdp.top_cube_on_bottom_cube,
        params={
            "std": _ow.get("stack_std", 0.04),
            "upper_object_cfg": SceneEntityCfg("cube_red"),
            "lower_object_cfg": SceneEntityCfg("cube_blue"),
            "cube_height": 0.05,
        },
        weight=_ow.get("stack_w", 40.0),
    )
    open_at_placement: RewTerm = RewTerm(
        func=mdp.gripper_open_at_placement,
        params={
            "std": _ow.get("place_std", 0.05),
            "upper_object_cfg": SceneEntityCfg("cube_red"),
            "lower_object_cfg": SceneEntityCfg("cube_blue"),
            "cube_height": 0.05,
            "robot_cfg": SceneEntityCfg("robot", body_names=["panda_leftfinger", "panda_rightfinger"]),
        },
        weight=_ow.get("place_open_w", 15.0),
    )
    success_bonus: RewTerm = RewTerm(
        func=mdp.stacking_success_bonus,
        params={
            "threshold": _ow.get("success_threshold", 0.025),
            "upper_object_cfg": SceneEntityCfg("cube_red"),
            "lower_object_cfg": SceneEntityCfg("cube_blue"),
            "cube_height": 0.05,
        },
        weight=_ow.get("success_bonus", 500.0),
    )
    action_rate: RewTerm = RewTerm(func=mdp.action_rate_l2, weight=_ow.get("action_rate", -1e-4))
    joint_vel: RewTerm = RewTerm(
        func=mdp.joint_vel_l2,
        weight=_ow.get("joint_vel", -1e-4),
        params={"asset_cfg": SceneEntityCfg("robot")},
    )


@configclass
class RewardsCfgC:
    """RW_C: Curriculum -- align/stack start at weight 0, unlocked by CurriculumCfgC."""

    reaching_red_cube: RewTerm = RewTerm(
        func=mdp.reaching_cube,
        params={
            "normaliser": 0.5,
            "object_cfg": SceneEntityCfg("cube_red"),
            "robot_cfg": SceneEntityCfg("robot", body_names=["panda_leftfinger", "panda_rightfinger"]),
        },
        weight=_ow.get("reaching_red_cube", 3.0),
    )
    gripper_open: RewTerm = RewTerm(
        func=mdp.gripper_open_reward,
        params={
            "grasp_zone_m": _ow.get("grasp_zone_cm", 4.0) / 100.0,
            "approach_zone_m": _ow.get("approach_zone_cm", 10.0) / 100.0,
            "object_cfg": SceneEntityCfg("cube_red"),
            "robot_cfg": SceneEntityCfg("robot", body_names=["panda_leftfinger", "panda_rightfinger"]),
        },
        weight=_ow.get("gripper_open_w", 2.0),
    )
    gripper_close: RewTerm = RewTerm(
        func=mdp.gripper_close_reward,
        params={
            "grasp_zone_m": _ow.get("grasp_zone_cm", 4.0) / 100.0,
            "object_cfg": SceneEntityCfg("cube_red"),
            "robot_cfg": SceneEntityCfg("robot", body_names=["panda_leftfinger", "panda_rightfinger"]),
        },
        weight=_ow.get("gripper_close_w", 40.0),
    )
    lift_red_cube: RewTerm = RewTerm(
        func=mdp.object_is_lifted,
        params={"minimal_height": _ow.get("lift_height_m", 0.06), "object_cfg": SceneEntityCfg("cube_red")},
        weight=_ow.get("lift_w", 20.0),
    )
    align_above_blue: RewTerm = RewTerm(
        func=mdp.top_cube_over_bottom_cube,
        params={
            "std": _ow.get("align_std", 0.05),
            "upper_object_cfg": SceneEntityCfg("cube_red"),
            "lower_object_cfg": SceneEntityCfg("cube_blue"),
        },
        weight=0.0,  # unlocked by curriculum at step curriculum_align_step
    )
    stack_reward: RewTerm = RewTerm(
        func=mdp.top_cube_on_bottom_cube,
        params={
            "std": _ow.get("stack_std", 0.04),
            "upper_object_cfg": SceneEntityCfg("cube_red"),
            "lower_object_cfg": SceneEntityCfg("cube_blue"),
            "cube_height": 0.05,
        },
        weight=0.0,  # unlocked by curriculum at step curriculum_stack_step
    )
    success_bonus: RewTerm = RewTerm(
        func=mdp.stacking_success_bonus,
        params={
            "threshold": _ow.get("success_threshold", 0.025),
            "upper_object_cfg": SceneEntityCfg("cube_red"),
            "lower_object_cfg": SceneEntityCfg("cube_blue"),
            "cube_height": 0.05,
        },
        weight=0.0,  # unlocked with stack_reward
    )
    action_rate: RewTerm = RewTerm(func=mdp.action_rate_l2, weight=_ow.get("action_rate", -1e-4))
    joint_vel: RewTerm = RewTerm(
        func=mdp.joint_vel_l2,
        weight=_ow.get("joint_vel", -1e-4),
        params={"asset_cfg": SceneEntityCfg("robot")},
    )


@configclass
class TerminationsCfg:
    time_out: DoneTerm = DoneTerm(func=mdp.time_out, time_out=True)
    red_cube_dropping: DoneTerm = DoneTerm(
        func=mdp.root_height_below_minimum,
        params={"minimum_height": -0.05, "asset_cfg": SceneEntityCfg("cube_red")},
    )
    blue_cube_dropping: DoneTerm = DoneTerm(
        func=mdp.root_height_below_minimum,
        params={"minimum_height": -0.05, "asset_cfg": SceneEntityCfg("cube_blue")},
    )
    cubes_stacked: DoneTerm = DoneTerm(
        func=mdp.cubes_stacked,
        params={
            "threshold": 0.025,
            "upper_object_cfg": SceneEntityCfg("cube_red"),
            "lower_object_cfg": SceneEntityCfg("cube_blue"),
            "cube_height": 0.05,
        },
    )


@configclass
class CurriculumCfgBase:
    action_rate: CurrTerm = CurrTerm(
        func=mdp.modify_reward_weight,
        params={"term_name": "action_rate", "weight": -1e-1, "num_steps": 10000},
    )


@configclass
class CurriculumCfgC:
    """Curriculum for RW_C: unlock align->stack->success progressively."""

    action_rate: CurrTerm = CurrTerm(
        func=mdp.modify_reward_weight,
        params={"term_name": "action_rate", "weight": -1e-1, "num_steps": 10000},
    )
    enable_align: CurrTerm = CurrTerm(
        func=mdp.modify_reward_weight,
        params={
            "term_name": "align_above_blue",
            "weight": _ow.get("align_w", 15.0),
            "num_steps": _ow.get("curriculum_align_step", 600),
        },
    )
    enable_stack: CurrTerm = CurrTerm(
        func=mdp.modify_reward_weight,
        params={
            "term_name": "stack_reward",
            "weight": _ow.get("stack_w", 30.0),
            "num_steps": _ow.get("curriculum_stack_step", 1200),
        },
    )
    enable_success_bonus: CurrTerm = CurrTerm(
        func=mdp.modify_reward_weight,
        params={
            "term_name": "success_bonus",
            "weight": _ow.get("success_bonus", 300.0),
            "num_steps": _ow.get("curriculum_stack_step", 1200),
        },
    )
    reduce_gripper_close: CurrTerm = CurrTerm(
        func=mdp.modify_reward_weight,
        params={
            "term_name": "gripper_close",
            "weight": _ow.get("gripper_close_late_w", 5.0),
            "num_steps": _ow.get("curriculum_reduce_grasp_step", 1000),
        },
    )


##
# Environment
##


@configclass
class StackCubeEnvCfg(ManagerBasedRLEnvCfg):
    """Base config for StackCube."""

    scene: StackCubeSceneCfg = StackCubeSceneCfg(num_envs=4096, env_spacing=2.5)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    # rewards and curriculum are typed with the union; the active variant is selected below
    rewards: RewardsCfgA | RewardsCfgB | RewardsCfgC = RewardsCfgA()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    curriculum: CurriculumCfgBase | CurriculumCfgC = CurriculumCfgBase()
    commands = None

    def __post_init__(self):
        self.decimation = 2
        self.episode_length_s = 12.0
        self.sim.dt = 0.01
        self.sim.render_interval = self.decimation
        self.sim.physx.bounce_threshold_velocity = 0.01
        self.sim.physx.gpu_found_lost_aggregate_pairs_capacity = 1024 * 1024 * 4
        self.sim.physx.gpu_total_aggregate_pairs_capacity = 16 * 1024
        self.sim.physx.friction_correlation_distance = 0.00625
        # Apply reward mode from overrides
        if _reward_mode == "rw_b":
            self.rewards = RewardsCfgB()
        elif _reward_mode == "rw_c":
            self.rewards = RewardsCfgC()
            self.curriculum = CurriculumCfgC()
        # else rw_a is already set as default


@configclass
class FrankaStackCubeEnvCfg(StackCubeEnvCfg):
    """Franka Panda + IK-Rel for StackCube."""

    def __post_init__(self):
        super().__post_init__()

        self.scene.robot = FRANKA_PANDA_HIGH_PD_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

        self.actions.arm_action = DifferentialInverseKinematicsActionCfg(
            asset_name="robot",
            joint_names=["panda_joint.*"],
            body_name="panda_hand",
            controller=DifferentialIKControllerCfg(command_type="pose", use_relative_mode=True, ik_method="dls"),
            scale=0.5,
            body_offset=DifferentialInverseKinematicsActionCfg.OffsetCfg(pos=[0.0, 0.0, 0.107]),
        )
        self.actions.gripper_action = mdp.BinaryJointPositionActionCfg(
            asset_name="robot",
            joint_names=["panda_finger.*"],
            open_command_expr={"panda_finger_.*": 0.04},
            close_command_expr={"panda_finger_.*": 0.0},
        )

        _rigid_props = RigidBodyPropertiesCfg(
            solver_position_iteration_count=16,
            solver_velocity_iteration_count=1,
            max_angular_velocity=1000.0,
            max_linear_velocity=1000.0,
            max_depenetration_velocity=5.0,
            disable_gravity=False,
        )

        self.scene.cube_red = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/CubeRed",
            init_state=RigidObjectCfg.InitialStateCfg(pos=[0.5, 0.2, 0.055], rot=[1, 0, 0, 0]),
            spawn=sim_utils.CuboidCfg(
                size=(0.05, 0.05, 0.05),
                rigid_props=_rigid_props,
                mass_props=sim_utils.MassPropertiesCfg(mass=0.1),
                collision_props=sim_utils.CollisionPropertiesCfg(),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.0, 0.0)),
            ),
        )

        self.scene.cube_blue = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/CubeBlue",
            init_state=RigidObjectCfg.InitialStateCfg(pos=[0.5, -0.2, 0.055], rot=[1, 0, 0, 0]),
            spawn=sim_utils.CuboidCfg(
                size=(0.05, 0.05, 0.05),
                rigid_props=_rigid_props,
                mass_props=sim_utils.MassPropertiesCfg(mass=0.1),
                collision_props=sim_utils.CollisionPropertiesCfg(),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 0.0, 1.0)),
            ),
        )

        marker_cfg = FRAME_MARKER_CFG.copy()
        marker_cfg.markers["frame"].scale = (0.1, 0.1, 0.1)
        marker_cfg.prim_path = "/Visuals/FrameTransformer"
        self.scene.ee_frame = FrameTransformerCfg(
            prim_path="{ENV_REGEX_NS}/Robot/panda_link0",
            debug_vis=False,
            visualizer_cfg=marker_cfg,
            target_frames=[
                FrameTransformerCfg.FrameCfg(
                    prim_path="{ENV_REGEX_NS}/Robot/panda_hand",
                    name="end_effector",
                    offset=OffsetCfg(pos=[0.0, 0.0, 0.1034]),
                ),
            ],
        )


@configclass
class FrankaStackCubeEnvCfg_PLAY(FrankaStackCubeEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.observations.policy.enable_corruption = False
