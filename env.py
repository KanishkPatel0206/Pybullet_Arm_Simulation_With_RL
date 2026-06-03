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
        
        # Observation space: 23 dimensions
        # 7 joint angles + 7 joint vels + 3 EE pos + 3 Target pos + 3 relative pos
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(23,), dtype=np.float32)
        
        # Connect to PyBullet
        if self.render_mode == "gui":
            self.client_id = pb.connect(pb.GUI)
            pb.resetDebugVisualizerCamera(
                cameraDistance=1.5, 
                cameraYaw=45, 
                cameraPitch=-30, 
                cameraTargetPosition=[0, 0, 0.5], 
                physicsClientId=self.client_id
            )
        else:
            self.client_id = pb.connect(pb.DIRECT)
            
        pb.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=self.client_id)
        
        self.kuka_id = None
        self.target_id = None
        self.target_pos = np.zeros(3, dtype=np.float32)
        self.joint_indices = []
        self.initial_state_id = None
        
    def _get_obs(self):
        """Helper function to extract the current observation."""
        # Get the current joint states
        joint_states = pb.getJointStates(self.kuka_id, self.joint_indices, physicsClientId=self.client_id)
        joint_angles = np.array([state[0] for state in joint_states], dtype=np.float32)
        joint_velocities = np.array([state[1] for state in joint_states], dtype=np.float32)
        
        # Get End-Effector (EE) state (last joint link)
        ee_idx = self.joint_indices[-1]
        ee_state = pb.getLinkState(self.kuka_id, ee_idx, physicsClientId=self.client_id)
        ee_pos = np.array(ee_state[0], dtype=np.float32)
        
        # Calculate relative vector from EE to target
        rel_pos = self.target_pos - ee_pos
        
        # Concatenate all state information
        obs = np.concatenate([
            joint_angles, 
            joint_velocities, 
            ee_pos, 
            self.target_pos, 
            rel_pos
        ]).astype(np.float32)
        
        return obs
        
    def reset(self, seed=None, options=None):
        """Resets the environment to an initial state."""
        super().reset(seed=seed)
        self.current_step = 0
        
        # First-time setup
        if self.kuka_id is None:
            pb.resetSimulation(physicsClientId=self.client_id)
            pb.setGravity(0, 0, -9.81, physicsClientId=self.client_id)
            
            pb.loadURDF("plane.urdf", physicsClientId=self.client_id)
            self.kuka_id = pb.loadURDF("kuka_iiwa/model.urdf", [0, 0, 0], useFixedBase=True, physicsClientId=self.client_id)
            
            for i in range(pb.getNumJoints(self.kuka_id, physicsClientId=self.client_id)):
                joint_info = pb.getJointInfo(self.kuka_id, i, physicsClientId=self.client_id)
                if joint_info[2] == pb.JOINT_REVOLUTE:
                    self.joint_indices.append(i)
                    
            visual_shape = pb.createVisualShape(shapeType=pb.GEOM_SPHERE, radius=0.05, rgbaColor=[1, 0, 0, 1], physicsClientId=self.client_id)
            self.target_id = pb.createMultiBody(baseMass=0, baseVisualShapeIndex=visual_shape, basePosition=[0, 0, 0], physicsClientId=self.client_id)
            
            # Save the pristine initial state so we can instantly restore it later
            self.initial_state_id = pb.saveState(physicsClientId=self.client_id)
        else:
            # Lightning-fast reset: restore the PyBullet state rather than reloading URDFs
            pb.restoreState(self.initial_state_id, physicsClientId=self.client_id)
            
        # Generate a random reachable 3D coordinate for the target
        x = self.np_random.uniform(0.3, 0.7)
        y = self.np_random.uniform(-0.4, 0.4)
        z = self.np_random.uniform(0.2, 0.6)
        self.target_pos = np.array([x, y, z], dtype=np.float32)
        
        # Move the visual target sphere to the new coordinate
        pb.resetBasePositionAndOrientation(self.target_id, self.target_pos, [0, 0, 0, 1], physicsClientId=self.client_id)
        
        return self._get_obs(), {}
        
    def step(self, action):
        """Advances the environment by one step using the given action."""
        self.current_step += 1
        
        max_vel = 2.0
        target_velocities = action * max_vel
        
        pb.setJointMotorControlArray(
            bodyUniqueId=self.kuka_id,
            jointIndices=self.joint_indices,
            controlMode=pb.VELOCITY_CONTROL,
            targetVelocities=target_velocities,
            physicsClientId=self.client_id
        )
        
        pb.stepSimulation(physicsClientId=self.client_id)
        
        if self.render_mode == "gui":
            time.sleep(1./240.)
            
        # Get EE position to compute reward
        ee_idx = self.joint_indices[-1]
        ee_state = pb.getLinkState(self.kuka_id, ee_idx, physicsClientId=self.client_id)
        ee_pos = np.array(ee_state[0])
        
        # --- Reward Shaping ---
        distance = float(np.linalg.norm(ee_pos - self.target_pos))
        
        # Penalize large control actions (encourages smooth movement)
        action_penalty = float(np.linalg.norm(action))
        
        # Base reward mapping
        alpha = 1.0
        beta = 0.05
        reward = -alpha * distance - beta * action_penalty
        
        # Success criteria
        success_threshold = 0.05
        terminated = bool(distance < success_threshold)
        
        if terminated:
            reward += 50.0  # Sparse bonus
            
        truncated = bool(self.current_step >= self.max_steps)
        
        obs = self._get_obs()
        info = {"is_success": terminated}
        
        return obs, reward, terminated, truncated, info
        
    def close(self):
        """Disconnects the PyBullet client."""
        if hasattr(self, 'client_id') and self.client_id >= 0:
            pb.disconnect(physicsClientId=self.client_id)
            self.client_id = -1