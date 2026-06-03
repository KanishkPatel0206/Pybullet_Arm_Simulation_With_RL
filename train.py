import os
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv
from arm_env import KukaReachEnv

def make_env():
    """Factory function for creating the custom KUKA environment."""
    def _init():
        # Using 'direct' (headless) mode for maximum speed during training
        return KukaReachEnv(render_mode="direct")
    return _init

if __name__ == '__main__':
    # Define the number of parallel environments for vectorized training
    num_envs = 8
    
    print(f"Creating {num_envs} vectorized environments...")
    # SubprocVecEnv runs environments in separate processes for faster data collection
    envs = SubprocVecEnv([make_env() for _ in range(num_envs)])
    
    # Initialize the PPO algorithm with a Multi-Layer Perceptron (MLP) policy
    print("Initializing PPO algorithm...")
    model = PPO(
        policy="MlpPolicy",
        env=envs,
        verbose=1,
        tensorboard_log="./ppo_kuka_tensorboard/"
    )
    
    # Train the model for 500,000 timesteps
    total_timesteps = 500_000
    print(f"Starting training for {total_timesteps} timesteps...")
    model.learn(total_timesteps=total_timesteps)
    
    # Save the trained model
    model_name = "ppo_kuka_reach"
    model.save(model_name)
    print(f"Training completed. Model saved as {model_name}.zip")
    
    # Clean up the environments
    envs.close()
