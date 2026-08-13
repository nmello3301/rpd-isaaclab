"""Shared scene configuration for all RPD manipulation tasks.

Defines a base scene with Franka Panda robot (MISSING), table, ground plane,
dome light, and a shared third-person RGB camera.  Individual task scene
configs extend this by adding objects.

Camera angle is selected at import time from the CLI flag --camera_angle N.
Default is angle 1.  Add new angles to _CAMERA_ANGLES below.
"""

import sys
from dataclasses import MISSING

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import CameraCfg, TiledCameraCfg
from isaaclab.sensors.frame_transformer.frame_transformer_cfg import FrameTransformerCfg
from isaaclab.sim.spawners.from_files.from_files_cfg import GroundPlaneCfg, UsdFileCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR

# ── Camera angle registry ──────────────────────────────────────────────────────
# Each entry: pos=(x, y, z) in metres, yaw/pitch/roll in degrees.
# Yaw:   positive = camera pans left  (CCW from above, around world Z).
# Pitch: positive = camera tilts down toward the table.
#
# Angle 1  –  side-front view from +X/+Y quadrant, looking back at robot base.
# Angle 2  –  front view from +X axis, looking straight back at robot base.
_CAMERA_ANGLES = {
    1: dict(pos=( 1.5,  0.6,  0.6), yaw=212.5, pitch=23.7, roll=0.0),
    2: dict(pos=( 1.1,  0.0,  1.2), yaw=180.0, pitch=63.7, roll=0.0),
}
_DEFAULT_CAMERA_ANGLE = 1


def _resolve_camera_angle() -> int:
    """Read --camera_angle N from sys.argv; fall back to default."""
    try:
        idx = sys.argv.index("--camera_angle")
        n = int(sys.argv[idx + 1])
    except (ValueError, IndexError):
        return _DEFAULT_CAMERA_ANGLE
    if n not in _CAMERA_ANGLES:
        raise ValueError(
            f"--camera_angle {n} is not defined. "
            f"Valid choices: {sorted(_CAMERA_ANGLES)}"
        )
    return n


def _camera_offset(angle_id: int) -> tuple:
    """Return (pos_tuple, rot_wxyz_tuple) for the given angle id."""
    from scipy.spatial.transform import Rotation
    a = _CAMERA_ANGLES[angle_id]
    r = Rotation.from_euler("ZYX", [a["yaw"], a["pitch"], a["roll"]], degrees=True)
    q = r.as_quat()  # (x, y, z, w)
    pos = (float(a["pos"][0]), float(a["pos"][1]), float(a["pos"][2]))
    rot = (float(q[3]), float(q[0]), float(q[1]), float(q[2]))  # (w, x, y, z)
    return pos, rot


_active_angle_id = _resolve_camera_angle()
_cam_pos, _cam_rot = _camera_offset(_active_angle_id)

# Only spawn the camera when --enable_cameras is explicitly passed.
# During training (no --enable_cameras) the camera prim is omitted entirely,
# saving VRAM and avoiding the RuntimeError from IsaacLab's camera sensor.
_cameras_enabled = "--enable_cameras" in sys.argv

_camera_cfg = (
    TiledCameraCfg(
        prim_path="{ENV_REGEX_NS}/Camera",
        width=256,
        height=256,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=24.0,
            focus_distance=400.0,
            horizontal_aperture=20.955,
            clipping_range=(0.1, 1.0e5),
        ),
        offset=TiledCameraCfg.OffsetCfg(
            pos=_cam_pos,
            rot=_cam_rot,
            convention="world",
        ),
    )
    if _cameras_enabled
    else None
)


@configclass
class ManipulationSceneCfg(InteractiveSceneCfg):
    """Base scene for RPD manipulation tasks.

    Concrete task scenes inherit this and add their object(s).
    The ``robot`` and ``ee_frame`` fields are MISSING and must be
    filled by the robot-specific (Franka) env cfg.

    The camera is only included when ``--enable_cameras`` is passed on the
    command line.  Training runs that do not use camera observations should
    omit the flag to avoid the VRAM cost of the Replicator pipeline.
    """

    # Robot articulation — populated by agent env cfg
    robot: ArticulationCfg = MISSING
    # End-effector FrameTransformer — populated by agent env cfg
    ee_frame: FrameTransformerCfg = MISSING

    # Seattle Lab Table (same as stock IsaacLab manipulation envs)
    table = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        init_state=AssetBaseCfg.InitialStateCfg(pos=[0.5, 0, 0], rot=[0.707, 0, 0, 0.707]),
        spawn=UsdFileCfg(usd_path=f"{ISAAC_NUCLEUS_DIR}/Props/Mounts/SeattleLabTable/table_instanceable.usd"),
    )

    # Ground plane (1.05 m below world origin so it is flush with the table base)
    plane = AssetBaseCfg(
        prim_path="/World/GroundPlane",
        init_state=AssetBaseCfg.InitialStateCfg(pos=[0, 0, -1.05]),
        spawn=GroundPlaneCfg(),
    )

    # Dome light
    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=3000.0),
    )

    # Third-person RGB camera — only present when --enable_cameras is passed.
    # None omits the prim entirely; IsaacLab skips None scene fields.
    camera = _camera_cfg
