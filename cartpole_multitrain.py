import os
import sys
import time

# Prevent OMP duplicate-library crash on Windows/Linux with MKL
os.environ["KMP_DUPLICATE_LIB_OK"] = "True"

# ──────────────────────────────────────────────────────────────────────
#  USER CONFIGURATION
# ──────────────────────────────────────────────────────────────────────
NUM_WORKERS = 4  # Exactly 4 parallel environments running simultaneously
TOTAL_TIMESTEPS = 500_000  # CartPole solves quickly; 500k is plenty
MODEL_SAVE_PATH = "./saved_models/ppo_bullet_cartpole"
CHECKPOINT_DIR = "./checkpoints/"
TENSORBOARD_LOG = "./ppo_cartpole_tensorboard/"
CHECKPOINT_FREQ = 50_000  # Save a checkpoint every N total steps
# ──────────────────────────────────────────────────────────────────────

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.utils import set_random_seed

# Import your custom PyBullet CartPole Environment
from cartpole_env import PyBulletCartPoleEnv


def make_env(rank: int, seed: int = 0):
    """
    Factory function returning a callable that creates one PyBulletCartPoleEnv.
    Each environment runs in its own isolated GUI window.
    """

    def _init():
        # Staggered start to prevent PyBullet/OpenGL window initialization race conditions
        time.sleep(rank * 1.5)

        # Force GUI mode for all parallel instances
        env = PyBulletCartPoleEnv(render_mode="gui")
        env.reset(seed=seed + rank)
        return env

    set_random_seed(seed)
    return _init


def main():
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)

    # Hardware diagnostics
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] PyTorch device : {device}")
    if device == "cuda":
        print(f"[INFO] GPU            : {torch.cuda.get_device_name(0)}")
    print(f"[INFO] Workers        : {NUM_WORKERS} (ALL GUI Parallel Windows)")
    print()

    # Build the vectorized environment stack
    print("Spawning parallel PyBullet GUI instances...")
    env_fns = [make_env(rank=i, seed=42) for i in range(NUM_WORKERS)]

    # SubprocVecEnv runs each window inside an entirely separate CPU process.
    # This prevents OpenGL context sharing errors and lets PyBullet execute cleanly.
    vec_env = SubprocVecEnv(env_fns, start_method="spawn")
    vec_env = VecMonitor(vec_env)

    # PPO Setup optimized for Discrete CartPole
    model = PPO(
        policy="MlpPolicy",
        env=vec_env,
        device=device,
        verbose=1,
        n_steps=1024,  # Gather 1024 steps per worker per rollout iteration
        batch_size=64,  # Minibatch size for the gradient steps
        n_epochs=10,  # Optimization epochs per rollout
        gamma=0.99,  # Discount factor
        gae_lambda=0.95,
        clip_range=0.2,
        learning_rate=3e-4,
        tensorboard_log=TENSORBOARD_LOG,
    )

    # Set up automatic backup checkpoints
    checkpoint_cb = CheckpointCallback(
        save_freq=max(CHECKPOINT_FREQ // NUM_WORKERS, 1),
        save_path=CHECKPOINT_DIR,
        name_prefix="ppo_cartpole_multi",
        verbose=1,
    )

    print(f"\nStarting training → {TOTAL_TIMESTEPS:,} timesteps across {NUM_WORKERS} GUI windows")
    print("TensorBoard: tensorboard --logdir", TENSORBOARD_LOG)
    print("Press Ctrl+C to stop early; the model will save automatically.\n")

    try:
        model.learn(
            total_timesteps=TOTAL_TIMESTEPS,
            callback=[checkpoint_cb],
            progress_bar=True,
        )
    except KeyboardInterrupt:
        print("\n[INFO] Training interrupted by user.")
    finally:
        # Guarantee saving the network weights even if you cancel training early via Ctrl+C
        model.save(MODEL_SAVE_PATH)
        print(f"\n[✓] Final model saved → {MODEL_SAVE_PATH}.zip")
        vec_env.close()


if __name__ == "__main__":
    # Absolutely required on Windows and macOS to manage multiprocessing cleanly
    import multiprocessing

    multiprocessing.freeze_support()
    main()