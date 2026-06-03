import os

# --- CRITICAL FIX FOR WINDOWS GPU ---
# This prevents the "OMP: Error #15" crash when PyTorch and NumPy 
# both try to load their own OpenMP multi-threading libraries.
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor

# Import the custom environment from your env.py file
from env import KukaReachEnv

# --- Configuration ---
TOTAL_TIMESTEPS = 3_000_000
MODEL_PATH = "ppo_kuka_reach"
CHECKPOINT_DIR = "./checkpoints/"
TENSORBOARD_LOG = "./ppo_kuka_tensorboard/"

def main():
    # Ensure checkpoint directory exists
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    print("Creating GUI environment for visual training...")
    # 1. Initialize the environment with GUI enabled so you can watch it learn
    env = KukaReachEnv(render_mode="gui")
    
    # 2. Wrap it in a Monitor to log episode rewards/lengths to TensorBoard
    env = Monitor(env)
    
    # 3. Wrap it in a DummyVecEnv, which Stable-Baselines3 requires
    vec_env = DummyVecEnv([lambda: env])

    print("Initializing PPO algorithm...")
    model = PPO(
        policy="MlpPolicy",
        env=vec_env,
        verbose=1,
        batch_size=256,
        ent_coef=0.005,
        tensorboard_log=TENSORBOARD_LOG
    )

    # Save a checkpoint every 50,000 steps so you don't lose progress if it crashes
    checkpoint_callback = CheckpointCallback(
        save_freq=50_000,
        save_path=CHECKPOINT_DIR,
        name_prefix="ppo_kuka_gui"
    )

    print(f"Starting training for {TOTAL_TIMESTEPS} timesteps...")
    print("Note: Training with the GUI open is great for watching the learning process,")
    print("but it will take significantly longer than headless (direct) training.")
    print("Press Ctrl+C at any time to stop early and save the model.")
    
    try:
        # Start the training loop
        model.learn(total_timesteps=TOTAL_TIMESTEPS, callback=checkpoint_callback)
    except KeyboardInterrupt:
        # Graceful exit if you get tired of waiting and press Ctrl+C
        print("\nTraining interrupted manually by user. Saving current progress...")
    finally:
        # Save the final model regardless of how training stopped
        model.save(MODEL_PATH)
        print(f"Model saved successfully as {MODEL_PATH}.zip")
        vec_env.close()

if __name__ == '__main__':
    main()