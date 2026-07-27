from __future__ import annotations

import io
import threading
import time

import numpy as np
import rclpy
import viser
import yourdfpy
from rclpy.qos import (
    QoSDurabilityPolicy,
    QoSHistoryPolicy,
    QoSProfile,
    qos_profile_sensor_data,
)
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from viser.extras import ViserUrdf

from crisp_py.robot import Robot
from crisp_py.robot.robot_config import URConfig
from crisp_py.utils.geometry import Pose

# =========================================================================
# Mesh path resolution
# =========================================================================
PACKAGE_PATHS = {
    "ur_description": "/opt/ros/jazzy/share/ur_description",
    "rox_description": "/home/neobotix/ros2_workspace/install/rox_description/share/rox_description",
}


def resolve_package_path(fname: str) -> str:
    if fname.startswith("package://"):
        pkg, _, rest = fname[len("package://"):].partition("/")
        if pkg in PACKAGE_PATHS:
            return f"{PACKAGE_PATHS[pkg]}/{rest}"
    return fname


# =========================================================================
# Robot (crisp_py) -- provides end-effector pose + target commanding
# =========================================================================
rox_robot_config = URConfig(
    joint_names=[
        "arm1_elbow_joint",
        "arm1_shoulder_lift_joint",
        "arm1_shoulder_pan_joint",
        "arm1_wrist_1_joint",
        "arm1_wrist_2_joint",
        "arm1_wrist_3_joint",
    ],
    base_frame="arm1_base_link",
    target_frame="arm1_tool0",
    default_controller="scaled_joint_trajectory_controller",
)

robot = Robot(namespace="", robot_config=rox_robot_config, name="viser_robot_client")
robot.wait_until_ready()

# =========================================================================
# Merged joint state for visualization.
# /joint_states carries partial messages from multiple publishers (UR arm,
# drive relay, linear axis relay). Merge them statefully, like
# robot_state_publisher does -- crisp_py's zero-filled array would flicker.
# =========================================================================
_joint_positions: dict[str, float] = {}
_joint_lock = threading.Lock()


def _merge_joint_states(msg: JointState) -> None:
    with _joint_lock:
        for name, pos in zip(msg.name, msg.position):
            _joint_positions[name] = float(pos)


robot.node.create_subscription(
    JointState, "/joint_states", _merge_joint_states, qos_profile_sensor_data
)


def current_cfg() -> dict[str, float]:
    with _joint_lock:
        return dict(_joint_positions)


# =========================================================================
# URDF from the running system (/robot_description, latched)
# =========================================================================
def get_urdf_from_topic(topic: str = "/robot_description", timeout: float = 10.0) -> str:
    node = rclpy.create_node("urdf_fetcher")
    holder = {"xml": None}
    qos = QoSProfile(
        depth=1,
        durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
        history=QoSHistoryPolicy.KEEP_LAST,
    )
    node.create_subscription(String, topic, lambda m: holder.update(xml=m.data), qos)
    start = time.time()
    while holder["xml"] is None:
        rclpy.spin_once(node, timeout_sec=0.1)
        if time.time() - start > timeout:
            node.destroy_node()
            raise TimeoutError(f"No URDF received on {topic}")
    node.destroy_node()
    return holder["xml"]


urdf = yourdfpy.URDF.load(
    io.StringIO(get_urdf_from_topic()),
    load_meshes=True,
    build_scene_graph=True,
    load_collision_meshes=False,
    filename_handler=resolve_package_path,
)

# =========================================================================
# Viser
# =========================================================================
server = viser.ViserServer()
viser_urdf = ViserUrdf(
    server, urdf_or_path=urdf, load_meshes=True, load_collision_meshes=False
)

# Wait until at least the arm joints are known, then render the true config.
while not all(j in current_cfg() for j in rox_robot_config.joint_names):
    time.sleep(0.05)

viser_urdf.update_cfg(current_cfg())

# Grid (guarded against missing meshes)
scene = viser_urdf._urdf.scene or viser_urdf._urdf.collision_scene
grid_z = (
    float(scene.bounds[0, 2])
    if scene is not None and scene.bounds is not None
    else 0.0
)
server.scene.add_grid("/grid", width=2, height=2, position=(0.0, 0.0, grid_z))

# =========================================================================
# Frame handling.
# Display: tool pose comes straight from URDF forward kinematics (same math
# that places the meshes, so it can never be misaligned).
# Commands: gizmo world pose -> arm-base frame via T, whose direction is
# verified against FK at startup.
# =========================================================================
ROOT = viser_urdf._urdf.base_link


def tool_pose_world() -> tuple[np.ndarray, Rotation]:
    T = viser_urdf._urdf.get_transform("arm1_tool0", ROOT)
    return T[:3, 3].copy(), Rotation.from_matrix(T[:3, :3])


def _resolve_base_transform() -> np.ndarray:
    """Return T such that: p_world = T[:3,:3] @ p_armbase + T[:3,3].

    yourdfpy/trimesh argument order is ambiguous, so verify against FK.
    """
    p = robot.end_effector_pose  # in arm base frame
    fk_pos, _ = tool_pose_world()

    T_a = viser_urdf._urdf.get_transform("arm1_base_link", ROOT)
    T_b = viser_urdf._urdf.get_transform(ROOT, "arm1_base_link")

    err_a = np.linalg.norm(T_a[:3, :3] @ p.position + T_a[:3, 3] - fk_pos)
    err_b = np.linalg.norm(T_b[:3, :3] @ p.position + T_b[:3, 3] - fk_pos)
    T = T_a if err_a < err_b else T_b
    print(
        f"[frames] base-transform check: err_a={err_a:.4f} err_b={err_b:.4f} "
        f"-> using {'A' if err_a < err_b else 'B'} (residual should be ~0)"
    )
    if min(err_a, err_b) > 0.05:
        print(
            "[frames] WARNING: neither direction matches FK well. "
            "pose_broadcaster base_frame may not be arm1_base_link "
            "(try 'arm1_base'), or /current_pose and /joint_states disagree."
        )
    return T


T_WORLD_ARMBASE = _resolve_base_transform()
T_ARMBASE_WORLD = np.linalg.inv(T_WORLD_ARMBASE)


def world_to_armbase(position: np.ndarray, rotation: Rotation) -> Pose:
    pos = T_ARMBASE_WORLD[:3, :3] @ np.asarray(position) + T_ARMBASE_WORLD[:3, 3]
    rot = Rotation.from_matrix(T_ARMBASE_WORLD[:3, :3]) * rotation
    return Pose(position=pos, orientation=rot)


# =========================================================================
# End-effector gizmo -- placed by FK, guaranteed on the tool.
# Only commands the real robot if a crisp cartesian controller is ACTIVE;
# with scaled_joint_trajectory_controller active it is harmless.
# =========================================================================
start_pos, start_rot = tool_pose_world()
handle = server.scene.add_transform_controls(
    "/end_effector_target",
    position=start_pos,
    wxyz=start_rot.as_quat(scalar_first=True),
    scale=0.3,
    line_width=3.0,
)

_user_dragging = False


@handle.on_update
def _(event) -> None:
    global _user_dragging
    _user_dragging = True
    rot = Rotation.from_quat(handle.wxyz, scalar_first=True)
    robot.set_target(pose=world_to_armbase(np.array(handle.position), rot))


# =========================================================================
# Live mirror: real robot -> viser
# =========================================================================
while True:
    cfg = current_cfg()
    if cfg:
        viser_urdf.update_cfg(cfg)

    # Gizmo follows the real tool until the user grabs it.
    if not _user_dragging:
        pos, rot = tool_pose_world()
        handle.position = pos
        handle.wxyz = rot.as_quat(scalar_first=True)

    time.sleep(0.01)