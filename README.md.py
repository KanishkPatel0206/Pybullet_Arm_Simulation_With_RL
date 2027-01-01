# KUKA Reach – Multi-Arm PPO Training + Gazebo Ignition Export

## What's in this folder

| File | Purpose |
|---|---|
| `train_multi.py` | Multi-arm parallel PPO training (SubprocVecEnv) |
| `export_policy.py` | Export trained model → `.zip` + `.onnx` |
| `kuka_rl_node.py` | ROS2 node: loads ONNX, drives arm in Ignition Fortress |
| `kuka_rl_node.launch.py` | ROS2 launch file for the above |
| `requirements.txt` | Python dependencies |

`env.py` from your original project is unchanged — copy it into the same folder.

---

## 1 · Setup (CUDA conda environment)

```bash
# Activate your CUDA conda env first
conda activate <your_env>

# PyTorch with CUDA 12 (RTX 4050)
conda install pytorch torchvision torchaudio pytorch-cuda=12.1 \
      -c pytorch -c nvidia

# Everything else
pip install -r requirements.txt
```

---

## 2 · Train with multiple arms

```bash
python train_multi.py
```

**Edit the config block at the top of `train_multi.py`:**

```python
NUM_WORKERS   = 8    # parallel arms (each is its own subprocess + PyBullet)
NUM_GUI_ENVS  = 0    # 0 = headless (fastest); set to 4 to watch 4 GUI windows
TOTAL_TIMESTEPS = 5_000_000
```

**How the GUI modes work:**

| `NUM_GUI_ENVS` | Effect |
|---|---|
| `0` | All arms headless – fastest training on your hardware |
| `4` | First 4 arms open their own PyBullet GUI window; others headless |
| `NUM_WORKERS` | Every arm has its own window (slowest, most visual) |

Each worker runs in its own subprocess via `SubprocVecEnv`, so multiple
PyBullet windows never conflict. On your i5-13HX with 24 GB RAM, 8 headless
workers is the sweet spot: all physical cores busy, ~8–10 GB RAM used, GPU
does all PPO gradient updates.

**Monitor training:**
```bash
tensorboard --logdir ./ppo_kuka_tensorboard
# open http://localhost:6006
```

---

## 3 · Export for Gazebo

```bash
python export_policy.py
```

Outputs to `./gazebo_export/`:
- `ppo_kuka_reach.zip` — SB3 native (Python inference / continue training)
- `ppo_kuka_reach_policy.onnx` — portable ONNX (C++ / ROS2 inference)

The ONNX model signature:
- **Input:** `obs` — `float32[1, 23]` (7 joint angles + 7 joint vels + 3 EE pos + 3 target pos + 3 rel pos)
- **Output:** `action` — `float32[1, 7]` (normalised joint velocity commands ∈ [-1, 1])

---

## 4 · ROS2 + Ignition Fortress integration

### 4a · Copy files into your ROS2 workspace

```bash
cp kuka_rl_node.py       ~/ros2_ws/src/kuka_reach_control/kuka_reach_control/
cp kuka_rl_node.launch.py ~/ros2_ws/src/kuka_reach_control/launch/
cp -r gazebo_export/      ~/ros2_ws/src/kuka_reach_control/
colcon build --packages-select kuka_reach_control
source install/setup.bash
```

### 4b · Launch

```bash
# Start Ignition Fortress with your KUKA world first, then:
ros2 launch kuka_reach_control kuka_rl_node.launch.py \
    model_path:=$(pwd)/gazebo_export/ppo_kuka_reach_policy.onnx
```

### 4c · Publish a target

```bash
ros2 topic pub /target_pose geometry_msgs/PointStamped \
  "{header: {frame_id: 'world'}, point: {x: 0.5, y: 0.1, z: 0.4}}"
```

### 4d · One TODO in the node

Search for `# TODO` in `kuka_rl_node.py`. The stub sets `ee_pos = [0,0,0]`
because computing FK in ROS2 requires a TF2 lookup. Replace it with:

```python
from tf2_ros import Buffer, TransformListener
# In __init__: self.tf_buffer = Buffer(); TransformListener(self.tf_buffer, self)
# In _joint_state_cb:
t = self.tf_buffer.lookup_transform("world", "iiwa_link_7", rclpy.time.Time())
self.ee_pos = np.array([t.transform.translation.x,
                        t.transform.translation.y,
                        t.transform.translation.z], dtype=np.float32)
```

---

## 5 · LM Studio model for your laptop (i5-13HX, RTX 4050 6 GB, 24 GB RAM)

Your GPU has 6 GB VRAM, so you need quantised models that fit. Best options:

### Best all-round pick
**Qwen2.5-Coder-7B-Instruct Q4_K_M** (~4.4 GB VRAM)
- Excellent at Python, ROS2, robotics code
- Fits entirely on GPU → fast tokens/s
- LM Studio model ID: `bartowski/Qwen2.5-Coder-7B-Instruct-GGUF`

### Smarter but slightly slower
**Mistral-Nemo-12B Q4_K_M** (~7.2 GB) — offloads ~2 GB to RAM, still fast
- Better reasoning for architecture questions
- LM Studio: `bartowski/Mistral-Nemo-Instruct-2407-GGUF`

### Fastest (fits fully, lowest latency)
**Phi-3.5-mini-instruct Q5_K_M** (~2.8 GB VRAM)
- Good for quick code completions / shell commands
- LM Studio: `bartowski/Phi-3.5-mini-instruct-GGUF`

### Setup in LM Studio
1. Download LM Studio → lmstudio.ai
2. Search for model name above in the Discover tab
3. Download the `Q4_K_M` variant (balance of speed + quality)
4. Load it → use the local API at `http://localhost:1234/v1` (OpenAI-compatible)

For robotics code assistance, use Qwen2.5-Coder-7B. It understands ROS2,
PyBullet, and RL training loops well.

---

## Architecture diagram

```
Training time
─────────────
SubprocVecEnv
  ├── Worker 0  KukaReachEnv(gui)    ┐
  ├── Worker 1  KukaReachEnv(gui)    │  each in its own
  ├── Worker 2  KukaReachEnv(direct) │  subprocess
  ├── ...                            │
  └── Worker 7  KukaReachEnv(direct) ┘
        │  rollout batches (n_steps=512 × 8 workers = 4096 samples)
        ▼
    PPO Agent (RTX 4050 / CUDA)
        │  policy update (Adam, 10 epochs)
        ▼
    ppo_kuka_reach.zip + .onnx

Inference time (Ignition Fortress)
───────────────────────────────────
/joint_states ──► kuka_rl_node ──► ONNX policy ──► /kuka_arm_controller/joint_trajectory
/target_pose  ──►      │
                       └──► success check → hold on reach
```