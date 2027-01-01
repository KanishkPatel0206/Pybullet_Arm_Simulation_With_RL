#!/usr/bin/env python3
"""
kuka_rl_node.py  –  ROS2 Control Node Stub for Gazebo Ignition Fortress
========================================================================
Loads the exported ONNX PPO policy and drives a simulated KUKA iiwa arm
in Ignition Fortress (Gazebo 6) via ros2_control trajectory interfaces.

Package layout expected:
  kuka_reach_control/
  ├── kuka_reach_control/
  │   └── kuka_rl_node.py          ← this file
  ├── resource/
  ├── launch/
  │   └── kuka_rl_node.launch.py
  ├── package.xml
  └── setup.py

ROS2 Topics consumed
--------------------
  /joint_states   [sensor_msgs/JointState]
      joint positions + velocities for all 7 KUKA joints

  /target_pose    [geometry_msgs/PointStamped]
      3-D target position published by your scenario node

ROS2 Topics published
---------------------
  /kuka_arm_controller/joint_trajectory
      [trajectory_msgs/JointTrajectory]
      single-point trajectory commanding the velocity set-point
      derived from the PPO policy action.

How it maps to Ignition
-----------------------
  The exported PPO outputs 7 normalised velocity commands in [-1, 1].
  This node scales them by MAX_JOINT_VEL (rad/s), packs them into a
  JointTrajectory message with a 1-step horizon of DT seconds, and
  publishes at CONTROL_HZ.  The ros2_control joint_trajectory_controller
  in Ignition interprets this as a velocity set-point.

  For position control swap to a FollowJointTrajectory action client
  and integrate the velocity commands yourself.

Requirements (pip)
------------------
  onnxruntime-gpu   (or onnxruntime for CPU)
  numpy

Requirements (apt / colcon)
---------------------------
  ros-humble-ros2-control
  ros-humble-ros2-controllers
  ros-humble-joint-state-broadcaster
"""

import os
import sys
import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos  import QoSProfile, ReliabilityPolicy, DurabilityPolicy

from sensor_msgs.msg      import JointState
from geometry_msgs.msg    import PointStamped
from trajectory_msgs.msg  import JointTrajectory, JointTrajectoryPoint
from builtin_interfaces.msg import Duration

try:
    import onnxruntime as ort
except ImportError:
    print("[FATAL] onnxruntime not found.  Run:  pip install onnxruntime-gpu")
    sys.exit(1)


# ── Constants ────────────────────────────────────────────────────────
JOINT_NAMES = [
    "iiwa_joint_1", "iiwa_joint_2", "iiwa_joint_3",
    "iiwa_joint_4", "iiwa_joint_5", "iiwa_joint_6", "iiwa_joint_7",
]
NUM_JOINTS     = len(JOINT_NAMES)
OBS_DIM        = 23         # must match training: 7+7+3+3+3
MAX_JOINT_VEL  = 2.0        # rad/s  (same as env.py max_vel)
CONTROL_HZ     = 50.0       # policy runs at 50 Hz
DT             = 1.0 / CONTROL_HZ

# Default ONNX model path; override via ROS2 param 'model_path'
DEFAULT_MODEL  = os.path.join(
    os.path.dirname(__file__), "..", "..", "gazebo_export",
    "ppo_kuka_reach_policy.onnx"
)


# ── Node ─────────────────────────────────────────────────────────────
class KukaRLNode(Node):
    """
    Runs the PPO policy at CONTROL_HZ and publishes joint velocity
    commands to the ros2_control trajectory controller.
    """

    def __init__(self):
        super().__init__("kuka_rl_node")

        # ── Parameters ───────────────────────────────────────────────
        self.declare_parameter("model_path",     DEFAULT_MODEL)
        self.declare_parameter("success_thresh", 0.05)   # metres
        self.declare_parameter("max_joint_vel",  MAX_JOINT_VEL)

        model_path    = self.get_parameter("model_path").value
        self.thresh   = self.get_parameter("success_thresh").value
        self.max_vel  = self.get_parameter("max_joint_vel").value

        # ── Load ONNX policy ─────────────────────────────────────────
        self.get_logger().info(f"Loading ONNX policy: {model_path}")
        if not os.path.exists(model_path):
            self.get_logger().fatal(
                f"ONNX model not found at {model_path}.  "
                "Run export_policy.py first."
            )
            raise FileNotFoundError(model_path)

        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if ort.get_device() == "GPU"
            else ["CPUExecutionProvider"]
        )
        self.sess = ort.InferenceSession(model_path, providers=providers)
        self.get_logger().info(
            f"Policy loaded. Provider: {self.sess.get_providers()[0]}"
        )

        # ── State buffers ─────────────────────────────────────────────
        self.joint_pos  = np.zeros(NUM_JOINTS, dtype=np.float32)
        self.joint_vel  = np.zeros(NUM_JOINTS, dtype=np.float32)
        self.ee_pos     = np.zeros(3,          dtype=np.float32)  # see note below *
        self.target_pos = np.zeros(3,          dtype=np.float32)

        self._joint_state_received  = False
        self._target_pos_received   = False

        # ── QoS ──────────────────────────────────────────────────────
        sensor_qos = QoSProfile(
            reliability = ReliabilityPolicy.BEST_EFFORT,
            durability  = DurabilityPolicy.VOLATILE,
            depth       = 1,
        )

        # ── Subscribers ───────────────────────────────────────────────
        self.create_subscription(
            JointState, "/joint_states",
            self._joint_state_cb, sensor_qos
        )
        self.create_subscription(
            PointStamped, "/target_pose",
            self._target_pose_cb, 10
        )

        # ── Publisher ─────────────────────────────────────────────────
        self.traj_pub = self.create_publisher(
            JointTrajectory,
            "/kuka_arm_controller/joint_trajectory",
            10,
        )

        # ── Control loop ──────────────────────────────────────────────
        self.timer = self.create_timer(DT, self._control_loop)

        self.get_logger().info(
            f"KukaRLNode ready.  Control rate: {CONTROL_HZ:.0f} Hz"
        )

    # ── Callbacks ─────────────────────────────────────────────────────

    def _joint_state_cb(self, msg: JointState):
        """
        Cache the latest joint positions and velocities.
        Ignition publishes all joints; we reorder to match JOINT_NAMES.
        """
        name_to_idx = {n: i for i, n in enumerate(msg.name)}
        for our_idx, jname in enumerate(JOINT_NAMES):
            if jname in name_to_idx:
                src = name_to_idx[jname]
                self.joint_pos[our_idx] = msg.position[src]
                self.joint_vel[our_idx] = msg.velocity[src]
        self._joint_state_received = True

        # * In a real deployment, compute EE position via TF2 or FK:
        #   from tf2_ros import Buffer, TransformListener
        #   tf = Buffer(); ...
        #   t = tf.lookup_transform("world", "iiwa_link_7", Time())
        #   self.ee_pos = [t.transform.translation.x, .y, .z]
        #
        # For the stub we leave ee_pos as zeros; the policy still runs
        # but reaching accuracy will be reduced without correct FK.
        # TODO: replace with TF2 lookup of 'iiwa_link_7' in 'world' frame.

    def _target_pose_cb(self, msg: PointStamped):
        """Cache the 3-D target position."""
        self.target_pos = np.array(
            [msg.point.x, msg.point.y, msg.point.z], dtype=np.float32
        )
        self._target_pos_received = True

    # ── Control loop ──────────────────────────────────────────────────

    def _build_obs(self) -> np.ndarray:
        """
        Assemble the 23-dim observation vector matching env.py _get_obs().
        [joint_angles(7) | joint_vels(7) | ee_pos(3) | target_pos(3) | rel_pos(3)]
        """
        rel_pos = self.target_pos - self.ee_pos
        obs = np.concatenate([
            self.joint_pos,
            self.joint_vel,
            self.ee_pos,
            self.target_pos,
            rel_pos,
        ]).astype(np.float32)
        return obs

    def _infer(self, obs: np.ndarray) -> np.ndarray:
        """Run ONNX policy inference; returns 7-dim action in [-1, 1]."""
        inp = obs[np.newaxis, :]   # shape [1, 23]
        out = self.sess.run(["action"], {"obs": inp})
        action = out[0][0]        # shape [7]
        return np.clip(action, -1.0, 1.0)

    def _control_loop(self):
        """Timer callback: observe → infer → publish velocity command."""
        if not (self._joint_state_received and self._target_pos_received):
            # Not enough data yet; hold still
            return

        obs    = self._build_obs()
        action = self._infer(obs)

        # Scale normalised action to physical joint velocities
        target_vels = action * self.max_vel   # rad/s, shape [7]

        # Check proximity
        dist = float(np.linalg.norm(self.ee_pos - self.target_pos))
        if dist < self.thresh:
            self.get_logger().info(
                f"[SUCCESS] EE within {dist*100:.1f} cm of target. Holding position."
            )
            target_vels = np.zeros(NUM_JOINTS, dtype=np.float32)

        self._publish_velocity_command(target_vels)

    def _publish_velocity_command(self, velocities: np.ndarray):
        """
        Pack joint velocities into a single-point JointTrajectory and publish.
        The joint_trajectory_controller in ros2_control treats this as a
        velocity set-point for the next DT seconds.
        """
        msg = JointTrajectory()
        msg.header.stamp    = self.get_clock().now().to_msg()
        msg.joint_names     = JOINT_NAMES

        point = JointTrajectoryPoint()
        point.velocities    = velocities.tolist()
        point.positions     = []   # leave empty for pure velocity mode
        point.time_from_start = Duration(
            sec      = 0,
            nanosec  = int(DT * 1e9),
        )
        msg.points = [point]
        self.traj_pub.publish(msg)


# ── Entry point ───────────────────────────────────────────────────────
def main(args=None):
    rclpy.init(args=args)
    node = KukaRLNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()