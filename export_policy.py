"""
export_policy.py  –  Export trained PPO policy for Gazebo Ignition Fortress
=============================================================================
Produces two artefacts in ./gazebo_export/:

  ppo_kuka_reach.zip          ← Stable-Baselines3 native format (for Python inference)
  ppo_kuka_reach_policy.onnx  ← ONNX graph (for C++/ROS2 inference in Gazebo)

The ONNX model exposes:
  input  : "obs"    float32[1, 23]   (the 23-dim observation vector)
  output : "action" float32[1, 7]    (7 joint velocity commands, range ~[-1,1])

Usage
-----
  python export_policy.py [--model PATH] [--out-dir DIR]

  --model : path to .zip (without extension), default: ./gazebo_export/ppo_kuka_reach
  --out-dir: output folder,                   default: ./gazebo_export
"""

import argparse
import os
import sys
import numpy as np

import torch
import torch.nn as nn
from stable_baselines3 import PPO

# ── CLI ──────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--model",   default="./gazebo_export/ppo_kuka_reach",
                    help="Path to SB3 .zip (omit the .zip extension)")
parser.add_argument("--out-dir", default="./gazebo_export",
                    help="Folder to write exported artefacts into")
args = parser.parse_args()

os.makedirs(args.out_dir, exist_ok=True)
zip_path  = args.model + ".zip"
onnx_path = os.path.join(args.out_dir, "ppo_kuka_reach_policy.onnx")

# ── Load SB3 model ───────────────────────────────────────────────────
print(f"[1/3] Loading SB3 model from {zip_path} …")
if not os.path.exists(zip_path):
    sys.exit(f"[ERROR] Model not found at {zip_path}. Run train_multi.py first.")

model = PPO.load(zip_path)
model.policy.eval()
print(f"      Policy device : {next(model.policy.parameters()).device}")
print(f"      Obs  dim      : {model.observation_space.shape}")
print(f"      Act  dim      : {model.action_space.shape}")

# ── Verify .zip copy exists in out_dir ───────────────────────────────
print(f"\n[2/3] Verifying .zip in {args.out_dir} …")
dest_zip = os.path.join(args.out_dir, "ppo_kuka_reach.zip")
if os.path.abspath(zip_path) != os.path.abspath(dest_zip):
    import shutil
    shutil.copy2(zip_path, dest_zip)
    print(f"      Copied → {dest_zip}")
else:
    print(f"      Already in place: {dest_zip}")


# ── ONNX export ──────────────────────────────────────────────────────
print(f"\n[3/3] Exporting ONNX policy → {onnx_path} …")

# Extract just the actor (deterministic policy) from SB3's ActorCriticPolicy.
# We wrap it so it returns the *mean action* directly (no sampling noise).
class ActorOnly(nn.Module):
    """Thin wrapper that runs obs → latent_pi → mean_actions only."""
    def __init__(self, policy):
        super().__init__()
        self.policy = policy

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        # SB3 MlpPolicy internal path: features → latent_pi → mean_actions
        features    = self.policy.extract_features(obs, self.policy.pi_features_extractor)
        latent_pi   = self.policy.mlp_extractor.forward_actor(features)
        mean_action = self.policy.action_net(latent_pi)
        return mean_action


actor = ActorOnly(model.policy).to("cpu")
actor.eval()

obs_dim = model.observation_space.shape[0]  # 23
dummy   = torch.zeros(1, obs_dim, dtype=torch.float32)

with torch.no_grad():
    torch.onnx.export(
        actor,
        dummy,
        onnx_path,
        export_params   = True,
        opset_version   = 17,
        do_constant_folding = True,
        input_names     = ["obs"],
        output_names    = ["action"],
        dynamic_axes    = {
            "obs":    {0: "batch_size"},
            "action": {0: "batch_size"},
        },
        verbose = False,
    )

print(f"      ONNX saved → {onnx_path}")

# ── Quick sanity check ───────────────────────────────────────────────
try:
    import onnxruntime as ort
    sess    = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    out     = sess.run(["action"], {"obs": np.zeros((1, obs_dim), dtype=np.float32)})
    action  = out[0][0]
    print(f"\n[✓] ONNX sanity check passed.")
    print(f"    Zero-obs → action: {np.round(action, 4)}")
    print(f"    Action range  : [{action.min():.4f}, {action.max():.4f}]  (expected ≈ ±1)")
except ImportError:
    print("\n[!] onnxruntime not installed – skipping sanity check.")
    print("    Install with: pip install onnxruntime-gpu   (or onnxruntime for CPU)")

# ── Summary ──────────────────────────────────────────────────────────
print("\n" + "─" * 60)
print("  Export complete. Files in", args.out_dir)
print("─" * 60)
for fname in sorted(os.listdir(args.out_dir)):
    fpath = os.path.join(args.out_dir, fname)
    size  = os.path.getsize(fpath) / 1024
    print(f"    {fname:<40}  {size:>8.1f} KB")
print("─" * 60)
print("\nNext step → copy gazebo_export/ to your ROS2 workspace and run:")
print("  ros2 launch kuka_reach_control kuka_rl_node.launch.py")