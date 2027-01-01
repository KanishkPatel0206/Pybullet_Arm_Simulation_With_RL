"""
kuka_rl_node.launch.py  –  Launch file for Gazebo Ignition Fortress
=====================================================================
Starts:
  1. kuka_rl_node          ← PPO policy inference node
  2. joint_state_broadcaster ← publishes /joint_states from Gazebo
  3. kuka_arm_controller     ← joint_trajectory_controller

Usage
-----
  ros2 launch kuka_reach_control kuka_rl_node.launch.py \\
      model_path:=/abs/path/to/gazebo_export/ppo_kuka_reach_policy.onnx

  # Override target pose at runtime:
  ros2 topic pub /target_pose geometry_msgs/PointStamped \\
    "{header: {frame_id: 'world'}, point: {x: 0.5, y: 0.1, z: 0.4}}"
"""

import os
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, TimerAction
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    pkg_share = FindPackageShare("kuka_reach_control")

    # ── Launch arguments ─────────────────────────────────────────────
    model_path_arg = DeclareLaunchArgument(
        "model_path",
        default_value = PathJoinSubstitution([
            pkg_share, "gazebo_export", "ppo_kuka_reach_policy.onnx"
        ]),
        description   = "Absolute path to the exported ONNX policy file",
    )

    success_thresh_arg = DeclareLaunchArgument(
        "success_thresh",
        default_value = "0.05",
        description   = "Distance threshold (metres) to declare success",
    )

    # ── Nodes ────────────────────────────────────────────────────────

    # 1. PPO inference node
    kuka_rl_node = Node(
        package    = "kuka_reach_control",
        executable = "kuka_rl_node",
        name       = "kuka_rl_node",
        output     = "screen",
        parameters = [{
            "model_path":     LaunchConfiguration("model_path"),
            "success_thresh": LaunchConfiguration("success_thresh"),
            "max_joint_vel":  2.0,
        }],
    )

    # 2. Spawn controller manager (assumes Ignition bridge already running)
    #    Adjust controller_manager node name to match your Ignition setup.
    joint_state_broadcaster = ExecuteProcess(
        cmd = [
            "ros2", "control", "load_controller",
            "--set-state", "active",
            "joint_state_broadcaster",
        ],
        output = "screen",
    )

    kuka_arm_controller = ExecuteProcess(
        cmd = [
            "ros2", "control", "load_controller",
            "--set-state", "active",
            "kuka_arm_controller",
        ],
        output = "screen",
    )

    # Delay controller activation until Ignition has initialised
    delayed_controllers = TimerAction(
        period = 3.0,
        actions = [joint_state_broadcaster, kuka_arm_controller],
    )

    return LaunchDescription([
        model_path_arg,
        success_thresh_arg,
        # Give controllers time to spin up before the policy starts publishing
        TimerAction(period=4.0, actions=[kuka_rl_node]),
        delayed_controllers,
    ])