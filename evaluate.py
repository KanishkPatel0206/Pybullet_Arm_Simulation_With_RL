import time
from stable_baselines3 import PPO
from arm_env import KukaReachEnv

if __name__ == '__main__':
    # Instantiate a single KUKA environment with GUI mode for visual testing
    print("Initializing environment in GUI mode...")
    env = KukaReachEnv(render_mode="gui")
    
    # Load the trained model
    model_name = "ppo_kuka_reach"
    print(f"Loading trained model from {model_name}.zip...")
    
    try:
        model = PPO.load(model_name, env=env)
    except FileNotFoundError:
        print(f"Error: Could not find {model_name}.zip. Please run train.py first to train the agent.")
        env.close()
        exit(1)
        
    num_episodes = 10
    
    print(f"\nRunning {num_episodes} evaluation episodes...")
    for ep in range(num_episodes):
        obs, info = env.reset()
        done = False
        truncated = False
        episode_reward = 0.0
        
        while not (done or truncated):
            # The agent predicts the optimal action based on the current observation
            action, _states = model.predict(obs, deterministic=True)
            
            # Step the environment forward
            obs, reward, done, truncated, info = env.step(action)
            episode_reward += reward
            
        if done:
            print(f"Episode {ep + 1}/{num_episodes} - SUCCESS! Total Reward: {episode_reward:.2f}")
        elif truncated:
            print(f"Episode {ep + 1}/{num_episodes} - FAILED (Timeout). Total Reward: {episode_reward:.2f}")
            
    print("Evaluation completed.")
    env.close()
