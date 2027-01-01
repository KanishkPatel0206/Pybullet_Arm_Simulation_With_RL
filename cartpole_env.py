import gymnasium as gym
from gymnasium import spaces
import pybullet as p
import pybullet_data
import numpy as np
import math


class PyBulletCartPoleEnv(gym.Env):
    """Custom PyBullet Environment for the classic CartPole problem."""
    metadata = {'render_modes': ['gui', 'direct']}

    def __init__(self, render_mode="direct"):
        super().__init__()
        self.render_mode = render_mode

        # Connect to PyBullet (each worker gets its own isolated client)
        if self.render_mode == "gui":
            self.client_id = p.connect(p.GUI)
        else:
            self.client_id = p.connect(p.DIRECT)

        # Allow PyBullet to find its built-in URDF models
        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=self.client_id)

        # Action Space: 0 (push left), 1 (push right)
        self.action_space = spaces.Discrete(2)

        # Observation Space: [cart_position, cart_velocity, pole_angle, pole_angular_velocity]
        high = np.array([2.4, np.inf, math.pi / 2, np.inf], dtype=np.float32)
        self.observation_space = spaces.Box(low=-high, high=high, dtype=np.float32)

        self.cartpole_id = None
        self.step_counter = 0

        # Physical Constants
        self.force_mag = 10.0
        self.theta_threshold_radians = 12 * 2 * math.pi / 360  # ~0.209 radians (12 degrees)
        self.x_threshold = 2.4

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        p.resetSimulation(physicsClientId=self.client_id)
        p.setGravity(0, 0, -9.81, physicsClientId=self.client_id)
        # Match standard Gymnasium physics stepping
        p.setTimeStep(1 / 50.0, physicsClientId=self.client_id)

        # Load the ground plane and the cartpole
        p.loadURDF("plane.urdf", physicsClientId=self.client_id)
        self.cartpole_id = p.loadURDF("cartpole.urdf", [0, 0, 0], physicsClientId=self.client_id)

        # CRITICAL: By default, PyBullet joints have motors trying to lock them in place.
        # We must disable these motors so the pole falls naturally and the cart moves freely.
        p.setJointMotorControl2(self.cartpole_id, 0, p.VELOCITY_CONTROL, force=0, physicsClientId=self.client_id)
        p.setJointMotorControl2(self.cartpole_id, 1, p.VELOCITY_CONTROL, force=0, physicsClientId=self.client_id)

        # Apply a tiny random starting jitter to the cart and pole
        initial_state = self.np_random.uniform(low=-0.05, high=0.05, size=(4,))

        # Joint 0 is the slider (cart), Joint 1 is the hinge (pole)
        p.resetJointState(self.cartpole_id, 0, targetValue=initial_state[0], targetVelocity=initial_state[1],
                          physicsClientId=self.client_id)
        p.resetJointState(self.cartpole_id, 1, targetValue=initial_state[2], targetVelocity=initial_state[3],
                          physicsClientId=self.client_id)

        self.step_counter = 0
        return self._get_obs(), {}

    def step(self, action):
        self.step_counter += 1

        # Map discrete action 0/1 to a continuous force vector (left/right)
        force = self.force_mag if action == 1 else -self.force_mag

        # Apply the physical push force to the cart (Joint 0)
        p.setJointMotorControl2(
            bodyUniqueId=self.cartpole_id,
            jointIndex=0,
            controlMode=p.TORQUE_CONTROL,
            force=force,
            physicsClientId=self.client_id
        )

        p.stepSimulation(physicsClientId=self.client_id)

        obs = self._get_obs()
        x, _, theta, _ = obs

        # The episode ends if the pole falls too far or the cart rolls off the edge
        terminated = bool(
            x < -self.x_threshold
            or x > self.x_threshold
            or theta < -self.theta_threshold_radians
            or theta > self.theta_threshold_radians
        )

        # Standard CartPole limits episodes to 500 steps
        truncated = bool(self.step_counter >= 500)

        # Reward is 1.0 for every step it stays alive
        reward = 1.0

        return obs, reward, terminated, truncated, {}

    def _get_obs(self):
        # Read the exact physics data from the PyBullet engine
        cart_state = p.getJointState(self.cartpole_id, 0, physicsClientId=self.client_id)
        pole_state = p.getJointState(self.cartpole_id, 1, physicsClientId=self.client_id)

        x = cart_state[0]
        x_dot = cart_state[1]
        theta = pole_state[0]
        theta_dot = pole_state[1]

        return np.array([x, x_dot, theta, theta_dot], dtype=np.float32)

    def close(self):
        try:
            p.disconnect(physicsClientId=self.client_id)
        except Exception:
            pass