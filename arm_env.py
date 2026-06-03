import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pybullet as pb
import pybullet_data
import time

class KukaReachEnv(gym.Env):
    """
    Custom Gymnasium Environment for a KUKA arm reaching a randomly generated 3D target.
    """
    def __init__(self, render_mode="direct"):
        super(KukaReachEnv, self).__init__()
        self.render_mode = render_mode
        self.max_steps = 500
        self.current_step = 0
        
        # Action space: 7 continuous joint velocities, normalized between [-1.0, 1.0]
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(7,), dtype=np.float32)
        
        # Observation space: 7 joint angles + 3 target coordinates = 10 values
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(10,), dtype=np.float32)
        
        # Connect to PyBullet based on the requested render mode
        if self.render_mode == "gui":
            self.client_id = pb.connect(pb.GUI)
            # Setup camera for a better view
            pb.resetDebugVisualizerCamera(cameraDistance=1.5, cameraYaw=45, cameraPitch=-30, cameraTargetPosition=[0, 0, 0.5], physicsClientId=self.client_id)
        else:
            self.client_id = pb.connect(pb.DIRECT)
            
        # Add pybullet_data path to locate built-in URDFs (like KUKA and plane)
        pb.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=self.client_id)
        
        self.kuka_id = None
        self.target_id = None
        self.target_pos = np.zeros(3)
        self.joint_indices = []
        
    def _get_obs(self):
        """Helper function to extract the current observation."""
        # Get the current joint states
        joint_states = pb.getJointStates(self.kuka_id, self.joint_indices, physicsClientId=self.client_id)
        # Extract joint angles
        joint_angles = [state[0] for state in joint_states]
        
        # Concatenate joint angles and the target 3D position
        obs = np.concatenate([joint_angles, self.target_pos]).astype(np.float32)
        return obs
        
    def reset(self, seed=None, options=None):
        """Resets the environment to an initial state."""
        super().reset(seed=seed)
        self.current_step = 0
        
        # If this is the first reset, initialize the simulation world
        if self.kuka_id is None:
            pb.resetSimulation(physicsClientId=self.client_id)
            pb.setGravity(0, 0, -9.81, physicsClientId=self.client_id)
            
            # Load the ground plane
            pb.loadURDF("plane.urdf", physicsClientId=self.client_id)
            
            # Load the KUKA iiwa arm URDF at the origin with a fixed base
            self.kuka_id = pb.loadURDF("kuka_iiwa/model.urdf", [0, 0, 0], useFixedBase=True, physicsClientId=self.client_id)
            
            # Identify the revolute joints we can control (should be 7 for KUKA iiwa)
            self.joint_indices = []
            for i in range(pb.getNumJoints(self.kuka_id, physicsClientId=self.client_id)):
                joint_info = pb.getJointInfo(self.kuka_id, i, physicsClientId=self.client_id)
                if joint_info[2] == pb.JOINT_REVOLUTE:  # Check if the joint is revolute
                    self.joint_indices.append(i)
                    
            # Create a visual red sphere to represent the 3D target coordinate
            visual_shape = pb.createVisualShape(shapeType=pb.GEOM_SPHERE, radius=0.05, rgbaColor=[1, 0, 0, 1], physicsClientId=self.client_id)
            self.target_id = pb.createMultiBody(baseMass=0, baseVisualShapeIndex=visual_shape, basePosition=[0, 0, 0], physicsClientId=self.client_id)
            
        # Reset all joints to angle 0 and velocity 0
        for j in self.joint_indices:
            pb.resetJointState(self.kuka_id, j, targetValue=0.0, targetVelocity=0.0, physicsClientId=self.client_id)
            
        # Generate a random reachable 3D coordinate for the target
        # The workspace is approximately a box in front of the arm
        x = self.np_random.uniform(0.3, 0.7)
        y = self.np_random.uniform(-0.4, 0.4)
        z = self.np_random.uniform(0.2, 0.6)
        self.target_pos = np.array([x, y, z])
        
        # Move the visual target sphere to the new coordinate
        pb.resetBasePositionAndOrientation(self.target_id, self.target_pos, [0, 0, 0, 1], physicsClientId=self.client_id)
        
        # Return initial observation and an empty info dictionary
        return self._get_obs(), {}
        
    def step(self, action):
        """Advances the environment by one step using the given action."""
        self.current_step += 1
        
        # Action comes in as normalized [-1, 1]. Scale it to physical velocity limits.
        max_vel = 2.0  # maximum joint velocity in rad/s
        target_velocities = action * max_vel
        
        # Apply the actions as velocity control commands to the arm's joints
        pb.setJointMotorControlArray(
            bodyUniqueId=self.kuka_id,
            jointIndices=self.joint_indices,
            controlMode=pb.VELOCITY_CONTROL,
            targetVelocities=target_velocities,
            physicsClientId=self.client_id
        )
        
        # Step the simulation forward
        pb.stepSimulation(physicsClientId=self.client_id)
        
        # If rendering, sleep to keep simulation roughly real-time
        if self.render_mode == "gui":
            time.sleep(1./240.)
            
        # Get the position of the end-effector (last revolute joint link)
        ee_idx = self.joint_indices[-1]
        ee_state = pb.getLinkState(self.kuka_id, ee_idx, physicsClientId=self.client_id)
        ee_pos = np.array(ee_state[0])  # 3D Cartesian position
        
        # --- Reward Calculation ---
        # 1. Distance penalty (alpha)
        distance = np.linalg.norm(ee_pos - self.target_pos)
        
        # 2. Velocity penalty (beta) to discourage jerky movements
        joint_states = pb.getJointStates(self.kuka_id, self.joint_indices, physicsClientId=self.client_id)
        joint_velocities = np.array([state[1] for state in joint_states])
        vel_penalty = np.linalg.norm(joint_velocities)
        
        alpha = 1.0
        beta = 0.1
        reward = -alpha * float(distance) - beta * float(vel_penalty)
        
        # Determine if the episode is terminated (end-effector is within success threshold)
        success_threshold = 0.05
        terminated = bool(distance < success_threshold)
        if terminated:
            reward += 50.0  # Large sparse bonus for success
            
        # Truncate episode if maximum steps exceeded
        truncated = bool(self.current_step >= self.max_steps)
        
        obs = self._get_obs()
        info = {}
        
        return obs, reward, terminated, truncated, info
        
    def close(self):
        """Disconnects the PyBullet client."""
        if hasattr(self, 'client_id') and self.client_id >= 0:
            pb.disconnect(physicsClientId=self.client_id)
            self.client_id = -1
