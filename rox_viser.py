from __future__ import annotations

import io
import threading
import time

import numpy as np
import rclpy
import viser
import yourdfpy
from controller_manager_msgs.srv import ListControllers, SwitchController
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import SingleThreadedExecutor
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
# Controller manager clients.
#
# Two independent controller managers:
#   /controller_manager                 -> UR arm
#   /linear_axis/controller_manager     -> linear axis
#
# Own node + own executor thread, so service calls never fight with the
# executor crisp_py runs internally for robot.node.
# =========================================================================
ARM_CM_NS = "/controller_manager"
LINEAR_CM_NS = "/linear_axis/controller_manager"

_cm_node = rclpy.create_node("viser_controller_switcher")
_cm_exec = SingleThreadedExecutor()
_cm_exec.add_node(_cm_node)
threading.Thread(target=_cm_exec.spin, daemon=True, name="cm_exec").start()


class ControllerManagerClient:
    """Minimal list/switch client for one controller_manager."""

    def __init__(self, node, namespace: str):
        self.namespace = namespace
        cb = ReentrantCallbackGroup()
        self._list = node.create_client(
            ListControllers, f"{namespace}/list_controllers", callback_group=cb
        )
        self._switch = node.create_client(
            SwitchController, f"{namespace}/switch_controller", callback_group=cb
        )

    # -- plumbing ---------------------------------------------------------
    def _call(self, client, request, timeout: float = 8.0):
        """Async call + poll. The node is spun by our own executor thread,
        so we must NOT call spin_until_future_complete here."""
        if not client.service_is_ready() and not client.wait_for_service(timeout_sec=timeout):
            raise RuntimeError(f"service {client.srv_name} unavailable")
        future = client.call_async(request)
        deadline = time.time() + timeout
        while not future.done():
            if time.time() > deadline:
                raise TimeoutError(f"service {client.srv_name} timed out")
            time.sleep(0.01)
        return future.result()

    # -- api --------------------------------------------------------------
    def states(self) -> dict[str, str]:
        """{controller_name: 'active' | 'inactive' | 'unconfigured' | ...}"""
        resp = self._call(self._list, ListControllers.Request())
        # field is named `controller` (singular) in controller_manager_msgs
        entries = getattr(resp, "controller", None)
        if entries is None:
            entries = getattr(resp, "controllers", [])
        return {c.name: c.state for c in entries}

    def switch(
        self,
        activate: list[str],
        deactivate: list[str],
        strict: bool = True,
        timeout: float = 8.0,
    ) -> bool:
        req = SwitchController.Request()
        if hasattr(req, "activate_controllers"):  # Humble and newer
            req.activate_controllers = list(activate)
            req.deactivate_controllers = list(deactivate)
        else:  # Foxy / Galactic
            req.start_controllers = list(activate)
            req.stop_controllers = list(deactivate)
        req.strictness = (
            getattr(SwitchController.Request, "STRICT", 2)
            if strict
            else getattr(SwitchController.Request, "BEST_EFFORT", 1)
        )
        req.activate_asap = True
        resp = self._call(self._switch, req, timeout=timeout)
        return bool(resp is not None and resp.ok)


arm_cm = ControllerManagerClient(_cm_node, ARM_CM_NS)
linear_cm = ControllerManagerClient(_cm_node, LINEAR_CM_NS)

# Mutually exclusive arm modes. Everything listed here is deactivated when a
# different mode is selected -- these controllers all claim the same command
# interfaces, so only one may be active at a time.
ARM_MODES: dict[str, list[str]] = {
    "none (released)": [],
    "trajectory (position)": ["scaled_joint_trajectory_controller"],
    "cartesian impedance": ["cartesian_impedance_controller"],
    "joint impedance": ["joint_impedance_controller"],
    "gravity compensation": ["gravity_compensation"],
}
ARM_MANAGED = {name for names in ARM_MODES.values() for name in names}

# Modes in which the gizmo may command the robot (crisp CartesianController).
ARM_MODES_ACCEPTING_TARGETS = {
    "cartesian impedance",
    "joint impedance",
    "gravity compensation",
}

LINEAR_CONTROLLER = "linear_axis_controller"

_switch_lock = threading.Lock()
_arm_mode = "unknown"
_cartesian_active = False


def detect_arm_mode(states: dict[str, str]) -> str:
    active = {n for n, s in states.items() if s == "active"}
    for mode, names in ARM_MODES.items():
        if names and set(names) <= active:
            return mode
    return "none (released)"


def set_arm_mode(mode: str) -> tuple[bool, str]:
    """Exclusive switch: activate `mode`, deactivate every other managed one."""
    with _switch_lock:
        wanted = set(ARM_MODES[mode])
        states = arm_cm.states()

        missing = [n for n in wanted if n not in states]
        if missing:
            return False, f"not loaded: {', '.join(missing)}"
        unconfigured = [n for n in wanted if states[n] == "unconfigured"]
        if unconfigured:
            return False, f"unconfigured: {', '.join(unconfigured)}"

        active = {n for n, s in states.items() if s == "active"}
        deactivate = sorted((active & ARM_MANAGED) - wanted)
        activate = sorted(wanted - active)

        if not activate and not deactivate:
            return True, f"already in '{mode}'"
        ok = arm_cm.switch(activate, deactivate)
        return ok, ("switched to " if ok else "switch REJECTED for ") + f"'{mode}'"


def set_linear_axis(enabled: bool) -> tuple[bool, str]:
    with _switch_lock:
        states = linear_cm.states()
        if LINEAR_CONTROLLER not in states:
            return False, f"{LINEAR_CONTROLLER} not loaded"
        is_active = states[LINEAR_CONTROLLER] == "active"
        if is_active == enabled:
            return True, f"linear axis already {'active' if enabled else 'inactive'}"
        ok = linear_cm.switch(
            [LINEAR_CONTROLLER] if enabled else [],
            [] if enabled else [LINEAR_CONTROLLER],
        )
        return ok, ("linear axis " + ("activated" if enabled else "deactivated")) if ok else "linear axis switch REJECTED"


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
# Targets are only published while a crisp CartesianController is active.
# =========================================================================
start_pos, start_rot = tool_pose_world()
handle = server.scene.add_transform_controls(
    "/end_effector_target",
    position=start_pos,
    wxyz=start_rot.as_quat(scalar_first=True),
    scale=0.3,
    line_width=3.0,
)


def snap_gizmo_to_tool() -> None:
    pos, rot = tool_pose_world()
    handle.position = pos
    handle.wxyz = rot.as_quat(scalar_first=True)


# =========================================================================
# GUI
# =========================================================================
_gui_muted = False  # avoid feedback loops when we set widget values ourselves

with server.gui.add_folder("Controllers"):
    gui_arm_mode = server.gui.add_dropdown(
        "Arm mode", options=tuple(ARM_MODES.keys()), initial_value="none (released)"
    )
    gui_linear = server.gui.add_checkbox("Linear axis controller", initial_value=False)
    gui_refresh = server.gui.add_button("Refresh from controller_manager")
    gui_status = server.gui.add_markdown("_starting…_")

with server.gui.add_folder("End-effector target"):
    gui_follow = server.gui.add_checkbox("Gizmo follows tool", initial_value=True)
    gui_snap = server.gui.add_button("Snap gizmo to tool")


def _set_status(text: str) -> None:
    gui_status.content = text


def refresh_gui_from_ros() -> None:
    """Poll both controller managers and mirror the truth into the widgets."""
    global _gui_muted, _arm_mode, _cartesian_active
    try:
        arm_states = arm_cm.states()
    except Exception as exc:  # noqa: BLE001
        _set_status(f"⚠️ arm controller_manager: {exc}")
        return
    try:
        lin_states = linear_cm.states()
    except Exception as exc:  # noqa: BLE001
        lin_states = {}
        _set_status(f"⚠️ linear_axis controller_manager: {exc}")

    _arm_mode = detect_arm_mode(arm_states)
    _cartesian_active = _arm_mode in ARM_MODES_ACCEPTING_TARGETS
    lin_active = lin_states.get(LINEAR_CONTROLLER) == "active"

    _gui_muted = True
    try:
        if gui_arm_mode.value != _arm_mode:
            gui_arm_mode.value = _arm_mode
        if gui_linear.value != lin_active:
            gui_linear.value = lin_active
    finally:
        _gui_muted = False

    _set_status(
        f"**arm:** `{_arm_mode}` &nbsp;&nbsp; "
        f"**linear axis:** `{'active' if lin_active else 'inactive'}` &nbsp;&nbsp; "
        f"**targets:** `{'sent' if _cartesian_active else 'blocked'}`"
    )


@gui_arm_mode.on_update
def _(_event) -> None:
    if _gui_muted:
        return
    mode = gui_arm_mode.value
    _set_status(f"_switching arm to `{mode}`…_")
    try:
        ok, msg = set_arm_mode(mode)
    except Exception as exc:  # noqa: BLE001
        _set_status(f"⚠️ {exc}")
        refresh_gui_from_ros()
        return
    # Never leave a stale target behind: start from where the tool actually is.
    snap_gizmo_to_tool()
    gui_follow.value = True
    print(f"[controllers] {msg}")
    refresh_gui_from_ros()
    if not ok:
        _set_status(f"⚠️ {msg}")


@gui_linear.on_update
def _(_event) -> None:
    if _gui_muted:
        return
    want = gui_linear.value
    _set_status(f"_switching linear axis {'on' if want else 'off'}…_")
    try:
        ok, msg = set_linear_axis(want)
    except Exception as exc:  # noqa: BLE001
        _set_status(f"⚠️ {exc}")
        refresh_gui_from_ros()
        return
    print(f"[controllers] {msg}")
    refresh_gui_from_ros()
    if not ok:
        _set_status(f"⚠️ {msg}")


@gui_refresh.on_click
def _(_event) -> None:
    refresh_gui_from_ros()


@gui_snap.on_click
def _(_event) -> None:
    snap_gizmo_to_tool()
    gui_follow.value = True


@handle.on_update
def _(_event) -> None:
    gui_follow.value = False  # user took control
    if not _cartesian_active:
        return  # no crisp cartesian controller active -> do not command
    rot = Rotation.from_quat(handle.wxyz, scalar_first=True)
    robot.set_target(pose=world_to_armbase(np.array(handle.position), rot))


# Background poller: picks up switches made elsewhere (CLI, other nodes).
def _poll_controllers() -> None:
    while True:
        try:
            refresh_gui_from_ros()
        except Exception as exc:  # noqa: BLE001
            print(f"[controllers] poll failed: {exc}")
        time.sleep(2.0)


refresh_gui_from_ros()
threading.Thread(target=_poll_controllers, daemon=True, name="cm_poll").start()

# =========================================================================
# Live mirror: real robot -> viser
# =========================================================================
try:
    while True:
        cfg = current_cfg()
        if cfg:
            viser_urdf.update_cfg(cfg)

        if gui_follow.value:
            snap_gizmo_to_tool()

        time.sleep(0.01)
except KeyboardInterrupt:
    pass