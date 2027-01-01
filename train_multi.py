"""
train_multi.py  –  Multi-arm parallel PPO training for KukaReachEnv
====================================================================
GUI-Only Mode: 4 parallel workers, all rendering to the screen.
"""

import os
import sys
import time  # <-- Added for staggered GUI startup

# Prevent OMP duplicate-library crash on Windows/Linux with MKL
os.environ["KMP_DUPLICATE_LIB_OK"] = "True"

# ──────────────────────────────────────────────────────────────────────
#  USER CONFIGURATION  (edit these)
# ──────────────────────────────────────────────────────────────────────
NUM_WORKERS   = 4        # Exactly 4 parallel environments (arms)
                         # All of these will run in GUI mode.

TOTAL_TIMESTEPS  = 5_000_000
MODEL_SAVE_PATH  = "./gazebo_export/ppo_kuka_reach"   # final model here
CHECKPOINT_DIR   = "./checkpoints/"
TENSORBOARD_LOG  = "./ppo_kuka_tensorboard/"
CHECKPOINT_FREQ  = 100_000   # save every N *total* steps across all workers
# ──────────────────────────────────────────────────────────────────────

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.utils import set_random_seed

# Adjust this import to wherever your env.py lives
from env import KukaReachEnv


def make_env(rank: int, seed: int = 0):
    """
    Factory function returning a callable that creates one KukaReachEnv.
    Forced strictly into GUI mode. No headless training allowed.
    """
    def _init():
        # Staggered start to prevent PyBullet/OpenGL race conditions
        time.sleep(rank * 1.5)

        # Force all environments to render visually
        env = KukaReachEnv(render_mode="gui")
        env.reset(seed=seed + rank)
        return env

    set_random_seed(seed)
    return _init


def main():
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)

    # ── Hardware diagnostics ─────────────────────────────────────────
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] PyTorch device : {device}")
    if device == "cuda":
        print(f"[INFO] GPU            : {torch.cuda.get_device_name(0)}")
        print(f"[INFO] VRAM available : {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    print(f"[INFO] Workers (arms) : {NUM_WORKERS}  (ALL GUI, No Headless)")
    print()

    # ── Build vectorised environment ─────────────────────────────────
    print("Spawning worker processes …")
    env_fns = [make_env(rank=i, seed=42) for i in range(NUM_WORKERS)]

    # SubprocVecEnv: each env lives in its own subprocess → no GIL, no
    # PyBullet global-state conflicts between arms.
    vec_env = SubprocVecEnv(env_fns, start_method="spawn")

    # VecMonitor wraps the whole vectorised stack and logs per-episode
    # rewards / lengths to TensorBoard automatically.
    vec_env = VecMonitor(vec_env)

    # Note: EvalCallback and eval_env have been removed to ensure we
    # do not spawn a 5th GUI window or accidentally run a headless env.

    # ── PPO hyperparameters tuned for multi-env + RTX 4050 ──────────
    model = PPO(
        policy          = "MlpPolicy",
        env             = vec_env,
        device          = device,
        verbose         = 1,
        # --- rollout ---
        n_steps         = 512,          # steps per worker before update
        batch_size      = 512,          # minibatch size for gradient step
        n_epochs        = 10,
        # --- objective ---
        gamma           = 0.99,
        gae_lambda      = 0.95,
        clip_range      = 0.2,
        ent_coef        = 0.005,        # mild entropy bonus → exploration
        vf_coef         = 0.5,
        max_grad_norm   = 0.5,
        # --- learning rate ---
        learning_rate   = 3e-4,
        # --- logging ---
        tensorboard_log = TENSORBOARD_LOG,
    )

    print(f"[INFO] Policy network : {sum(p.numel() for p in model.policy.parameters()):,} parameters")

    # ── Callbacks ───────────────────────────────────────────────────
    checkpoint_cb = CheckpointCallback(
        save_freq   = max(CHECKPOINT_FREQ // NUM_WORKERS, 1),  # per-worker freq
        save_path   = CHECKPOINT_DIR,
        name_prefix = "ppo_kuka_multi",
        verbose     = 1,
    )

    # ── Training loop ────────────────────────────────────────────────
    print(f"\nStarting training  →  {TOTAL_TIMESTEPS:,} timesteps across {NUM_WORKERS} GUI arms")
    print("TensorBoard: tensorboard --logdir", TENSORBOARD_LOG)
    print("Press Ctrl+C to stop early; model is saved regardless.\n")

    try:
        model.learn(
            total_timesteps = TOTAL_TIMESTEPS,
            callback        = [checkpoint_cb],
            progress_bar    = True,
        )
    except KeyboardInterrupt:
        print("\n[INFO] Training interrupted by user.")
    finally:
        model.save(MODEL_SAVE_PATH)
        print(f"\n[✓] Final model saved → {MODEL_SAVE_PATH}.zip")
        vec_env.close()


if __name__ == "__main__":
    # Required on Windows/macOS for multiprocessing with 'spawn' start method
    import multiprocessing
    multiprocessing.freeze_support()
    main()