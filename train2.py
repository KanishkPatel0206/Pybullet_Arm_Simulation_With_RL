import os
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import CheckpointCallback
from arm_env import KukaReachEnv


def make_env(rank=0, seed=0):
    def _init():
        env = KukaReachEnv(render_mode="gui")
        env.reset(seed=seed + rank)
        return env
    return _init


if __name__ == '__main__':
    print("Creating GUI environment...")
    envs = DummyVecEnv([make_env(rank=0)])

    print("Initializing PPO algorithm...")
    model = PPO(
        policy="MlpPolicy",
        env=envs,
        verbose=1,
        batch_size=256,
        ent_coef=0.005,
        tensorboard_log="./ppo_kuka_tensorboard/"
    )

    # Save a checkpoint every 100k steps so you can resume if you close the window
    checkpoint_callback = CheckpointCallback(
        save_freq=100_000,
        save_path="./checkpoints/",
        name_prefix="ppo_kuka"
    )

    # 3M steps — enough for the arm to actually learn reaching
    total_timesteps = 3_000_000
    print(f"Starting training for {total_timesteps} timesteps...")
    print("Watch the PyBullet window — arm will start reaching the red sphere around 1-2M steps.")
    model.learn(total_timesteps=total_timesteps, callback=checkpoint_callback)

    model_name = "ppo_kuka_reach"
    model.save(model_name)
    print(f"Training completed. Model saved as {model_name}.zip")

    envs.close()