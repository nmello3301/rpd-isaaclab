"""PickCube-v1: lift a cube to a 3-D goal position.

Closely mirrors Isaac-Lift-Cube-Franka-IK-Rel-v0 but uses a primitive
CuboidCfg object and registers under the RPD namespace.
"""

import json
import os
from dataclasses import MISSING

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, RigidObjectCfg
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


def _load_reward_overrides() -> dict:
    path = os.environ.get("RPD_REWARD_OVERRIDES")
    if path and os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


_ow = _load_reward_overrides()
_reward_mode: str = _ow.get("reward_mode", "custom")  # "canonical" | "custom"

# Shared gate values — used by gripper_close_reward and hold_reward so they are
# always in sync and reference the same thresholds.
_lift_gate_m: float = _ow.get("lift_gate_cm", 2.0) / 100.0
_table_height_m: float = _ow.get("table_height_m", 0.0)


##
# Scene
##


@configclass
class PickCubeSceneCfg(ManipulationSceneCfg):
    """Scene for PickCube: adds a single manipulable cube."""

    object: RigidObjectCfg = MISSING  # filled by Franka cfg


##
# MDP settings
##


@configclass
class CommandsCfg:
    object_pose = mdp.UniformPoseCommandCfg(
        asset_name="robot",
        body_name=MISSING,  # set by agent cfg
        resampling_time_range=(5.0, 5.0),
        debug_vis=True,
        ranges=mdp.UniformPoseCommandCfg.Ranges(
            pos_x=(0.4, 0.6),
            pos_y=(-0.25, 0.25),
            pos_z=(0.25, 0.5),
            roll=(0.0, 0.0),
            pitch=(0.0, 0.0),
            yaw=(0.0, 0.0),
        ),
    )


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
        object_position = ObsTerm(func=mdp.object_position_in_robot_root_frame)
        target_object_position = ObsTerm(func=mdp.generated_commands, params={"command_name": "object_pose"})
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class EventCfg:
    reset_all = EventTerm(func=mdp.reset_scene_to_default, mode="reset")
    reset_object_position = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-0.1, 0.1), "y": (-0.25, 0.25), "z": (0.0, 0.0)},
            "velocity_range": {},
            "asset_cfg": SceneEntityCfg("object"),
        },
    )
    # Curriculum: in grasp_prob fraction of resets, pre-position the gripper over
    # the cube with fingers open so the agent starts already in the approach zone.
    # Defined last so it fires after reset_all and reset_object_position.
    curriculum_grasp = EventTerm(
        func=mdp.curriculum_grasp_init,
        mode="reset",
        params={
            # canonical mode disables the curriculum regardless of the yaml value
            "grasp_prob": 0.0 if _reward_mode == "canonical" else _ow.get("curriculum_grasp_prob", 0.2),
            "grip_split": _ow.get("curriculum_grip_split", 0.5),
            "reward_mode": _reward_mode,
        },
    )


@configclass
class RewardsCfg:
    reaching_cube = RewTerm(
        func=mdp.reaching_cube,
        params={
            "normaliser": 0.5,
            "object_cfg": SceneEntityCfg("object"),
            "robot_cfg": SceneEntityCfg("robot", body_names=["panda_leftfinger", "panda_rightfinger"]),
        },
        weight=_ow.get("reaching_cube", 2.0),
    )

    gripper_open = RewTerm(
        func=mdp.gripper_open_reward,
        params={
            "grasp_zone_m": _ow.get("grasp_zone_cm", 4.0) / 100.0,
            "approach_zone_m": _ow.get("approach_zone_cm", 10.0) / 100.0,
        },
        weight=_ow.get("gripper_open_reward", 3.0),
    )

    gripper_close = RewTerm(
        func=mdp.gripper_close_reward,
        params={
            "grasp_zone_m": _ow.get("grasp_zone_cm", 4.0) / 100.0,
        },
        weight=_ow.get("gripper_close_reward", 25.0),
    )

    closure_pressure = RewTerm(
        func=mdp.closure_pressure_reward,
        params={
            "grasp_zone_m": _ow.get("grasp_zone_cm", 4.0) / 100.0,
            "approach_zone_m": _ow.get("approach_zone_cm", 10.0) / 100.0,
            "max_sep_m": _ow.get("max_finger_gap_m", 0.08),
        },
        weight=_ow.get("closure_pressure_reward", 0.0),
    )

    hold = RewTerm(
        func=mdp.hold_reward,
        params={
            "grasp_zone_m": _ow.get("grasp_zone_cm", 4.0) / 100.0,
            "max_finger_gap_m": _ow.get("max_finger_gap_m", 0.08),
        },
        weight=_ow.get("hold_reward", 0.0),
    )

    lift = RewTerm(
        func=mdp.lift_reward,
        params={
            "settle_time_s": _ow.get("settle_time_s", 2.0),
            "goal_height_m": _ow.get("goal_height_m", 0.20),
            "grasp_zone_m": _ow.get("grasp_zone_cm", 4.0) / 100.0,
            "lift_normaliser_scale": _ow.get("lift_normaliser_scale", 2.0),
            "robot_cfg": SceneEntityCfg("robot", body_names=["panda_leftfinger", "panda_rightfinger"]),
        },
        weight=_ow.get("lift_reward", 15.0),
    )

    action_rate = RewTerm(func=mdp.action_rate_l2, weight=_ow.get("action_rate", -1e-3))

    joint_vel = RewTerm(
        func=mdp.joint_vel_l2,
        weight=_ow.get("joint_vel", -1e-3),
        params={"asset_cfg": SceneEntityCfg("robot")},
    )

    success_bonus = RewTerm(
        func=mdp.success_bonus,
        params={
            "settle_time_s": _ow.get("settle_time_s", 2.0),
            "goal_height_m": _ow.get("goal_height_m", 0.20),
            "tolerance_goal": _ow.get("tolerance_goal", 0.04),
            "seconds_at_goal": _ow.get("seconds_at_goal", 3.0),
        },
        weight=_ow.get("success_bonus", 500.0),
    )


# ---------------------------------------------------------------------------
# Canonical reward set (mirrors Isaac-Lift-Cube-Franka-IK-Rel-v0 exactly)
# All weights and hyperparameters are configurable via runs.yaml using the
# canonical_* keys; NVIDIA defaults are used when the key is absent.
# ---------------------------------------------------------------------------


@configclass
class CanonicalRewardsCfg:
    """NVIDIA unmodified lift-task rewards for direct baseline comparison."""

    reaching_object = RewTerm(
        func=mdp.object_ee_distance,
        params={"std": _ow.get("canonical_reaching_std", 0.1)},
        weight=_ow.get("canonical_reaching_weight", 1.0),
    )

    lifting_object = RewTerm(
        func=mdp.object_is_lifted,
        params={"minimal_height": _ow.get("canonical_lifting_min_height", 0.04)},
        weight=_ow.get("canonical_lifting_weight", 15.0),
    )

    object_goal_tracking = RewTerm(
        func=mdp.object_goal_distance,
        params={
            "std": _ow.get("canonical_goal_tracking_std", 0.3),
            "minimal_height": _ow.get("canonical_goal_min_height", 0.04),
            "command_name": "object_pose",
        },
        weight=_ow.get("canonical_goal_tracking_weight", 16.0),
    )

    object_goal_tracking_fine_grained = RewTerm(
        func=mdp.object_goal_distance,
        params={
            "std": _ow.get("canonical_goal_tracking_fine_std", 0.05),
            "minimal_height": _ow.get("canonical_goal_min_height", 0.04),
            "command_name": "object_pose",
        },
        weight=_ow.get("canonical_goal_tracking_fine_weight", 5.0),
    )

    action_rate = RewTerm(
        func=mdp.action_rate_l2,
        weight=_ow.get("canonical_action_rate_weight", -1e-4),
    )

    joint_vel = RewTerm(
        func=mdp.joint_vel_l2,
        weight=_ow.get("canonical_joint_vel_weight", -1e-4),
        params={"asset_cfg": SceneEntityCfg("robot")},
    )


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    object_dropping = DoneTerm(
        func=mdp.root_height_below_minimum,
        params={"minimum_height": -0.05, "asset_cfg": SceneEntityCfg("object")},
    )
    object_at_goal = DoneTerm(
        func=mdp.cube_held_at_goal,
        params={
            "settle_time_s": _ow.get("settle_time_s", 2.0),
            "goal_height_m": _ow.get("goal_height_m", 0.20),
            "tolerance_goal": _ow.get("tolerance_goal", 0.04),
            "seconds_at_goal": _ow.get("seconds_at_goal", 3.0),
        },
    )


@configclass
class CurriculumCfg:
    pass


##
# Environment
##


@configclass
class PickCubeEnvCfg(ManagerBasedRLEnvCfg):
    """Base config for PickCube (robot/object filled by subclass)."""

    scene: PickCubeSceneCfg = PickCubeSceneCfg(num_envs=4096, env_spacing=2.5)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg | CanonicalRewardsCfg = (
        CanonicalRewardsCfg() if _reward_mode == "canonical" else RewardsCfg()
    )
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        self.decimation = 2
        self.episode_length_s = 5.0
        self.sim.dt = 0.01
        self.sim.render_interval = self.decimation
        self.sim.physx.bounce_threshold_velocity = 0.01
        self.sim.physx.gpu_found_lost_aggregate_pairs_capacity = 1024 * 1024 * 4
        self.sim.physx.gpu_total_aggregate_pairs_capacity = 16 * 1024
        self.sim.physx.friction_correlation_distance = 0.00625


@configclass
class FrankaPickCubeEnvCfg(PickCubeEnvCfg):
    """Franka Panda + IK-Rel control for PickCube."""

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

        self.commands.object_pose.body_name = "panda_hand"

        self.scene.object = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Object",
            init_state=RigidObjectCfg.InitialStateCfg(pos=[0.5, 0, 0.055], rot=[1, 0, 0, 0]),
            spawn=sim_utils.CuboidCfg(
                size=(0.05, 0.05, 0.05),
                rigid_props=RigidBodyPropertiesCfg(
                    solver_position_iteration_count=16,
                    solver_velocity_iteration_count=1,
                    max_angular_velocity=1000.0,
                    max_linear_velocity=1000.0,
                    max_depenetration_velocity=5.0,
                    disable_gravity=False,
                ),
                mass_props=sim_utils.MassPropertiesCfg(mass=0.1),
                collision_props=sim_utils.CollisionPropertiesCfg(),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.2, 0.4, 0.8)),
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
class FrankaPickCubeEnvCfg_PLAY(FrankaPickCubeEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.observations.policy.enable_corruption = False
