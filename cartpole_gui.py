import gymnasium as gym
import numpy as np
import random
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
from ursina import *

# ==========================================
# 1. PYTORCH DEEP Q-NETWORK (CUDA ENABLED)
# ==========================================
# Automatically use CUDA if available, otherwise fallback to CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Neural Network running on: {device}")


class DQN(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(DQN, self).__init__()
        # A proper Deep Neural Network replacing the basic Q-Table
        self.network = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim)
        )

    def forward(self, x):
        return self.network(x)


# Hyperparameters for Deep RL
BATCH_SIZE = 64
GAMMA = 0.99
EPSILON_START = 1.0
EPSILON_END = 0.01
EPSILON_DECAY = 0.995
LEARNING_RATE = 1e-3
MEMORY_SIZE = 10000

# ==========================================
# 2. URSINA 3D ENGINE SETUP
# ==========================================
app = Ursina(title="CartPole 3D - CUDA Deep RL")

# Setup 3D Camera and Lighting
camera.position = (0, 2, -15)
camera.look_at((0, 1, 0))
DirectionalLight(y=2, z=-3, rotation=(45, -45, 45), shadows=True)
AmbientLight(color=color.rgba(100, 100, 100, 0.1))

# Create 3D Entities
ground = Entity(model='plane', scale=(20, 1, 5), color=color.dark_gray, texture='white_cube')
track = Entity(model='cube', scale=(10, 0.1, 0.5), color=color.black, y=0.05)

# The Cart
cart = Entity(model='cube', scale=(1.5, 0.75, 1), color=color.azure, y=0.5)

# The Pole (Shifted origin so it pivots at the bottom, not the center)
pole = Entity(model='cube', scale=(0.2, 3, 0.2), color=color.orange, origin_y=-0.5)

# UI Elements
info_text = Text(text="Initializing...", position=(-0.85, 0.45), scale=1.5)

# ==========================================
# 3. RL ENVIRONMENT & AGENT INITIALIZATION
# ==========================================
env = gym.make('CartPole-v1')
state_dim = env.observation_space.shape[0]
action_dim = env.action_space.n

# Initialize the Neural Network on the GPU
policy_net = DQN(state_dim, action_dim).to(device)
optimizer = optim.Adam(policy_net.parameters(), lr=LEARNING_RATE)
loss_fn = nn.MSELoss()

replay_buffer = deque(maxlen=MEMORY_SIZE)
epsilon = EPSILON_START
episode = 1
total_reward = 0

# Initial state setup
state, _ = env.reset()


def act(state):
    """Epsilon-greedy action selection"""
    global epsilon
    if random.random() <= epsilon:
        return env.action_space.sample()  # Explore
    else:
        with torch.no_grad():
            # Convert state to tensor and send to CUDA
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
            q_values = policy_net(state_tensor)
            return q_values.argmax().item()  # Exploit


def train_network():
    """Samples from replay buffer and trains the neural network via CUDA"""
    if len(replay_buffer) < BATCH_SIZE:
        return

    # Sample a mini-batch
    batch = random.sample(replay_buffer, BATCH_SIZE)
    states, actions, rewards, next_states, dones = zip(*batch)

    # Convert tuples to tensors and send to CUDA instantly
    states = torch.FloatTensor(np.array(states)).to(device)
    actions = torch.LongTensor(actions).unsqueeze(1).to(device)
    rewards = torch.FloatTensor(rewards).unsqueeze(1).to(device)
    next_states = torch.FloatTensor(np.array(next_states)).to(device)
    dones = torch.FloatTensor(dones).unsqueeze(1).to(device)

    # Current Q Values
    current_q_values = policy_net(states).gather(1, actions)

    # Next Q Values (Max)
    with torch.no_grad():
        max_next_q_values = policy_net(next_states).max(1)[0].unsqueeze(1)
        # Bellman Equation mapping
        expected_q_values = rewards + (GAMMA * max_next_q_values * (1 - dones))

    # Compute loss and perform backpropagation
    loss = loss_fn(current_q_values, expected_q_values)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()


# ==========================================
# 4. MAIN LOOP (Physics, RL, and 3D Render)
# ==========================================
def update():
    """Ursina calls this function every frame"""
    global state, epsilon, episode, total_reward

    # Train faster by doing multiple RL steps per visual frame
    steps_per_frame = 5

    for _ in range(steps_per_frame):
        action = act(state)
        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated

        # Penalize the agent for dropping the pole to speed up learning
        if done and total_reward < 499:
            reward = -10

            # Store transition in replay buffer
        replay_buffer.append((state, action, reward, next_state, done))
        state = next_state
        total_reward += 1

        # Train the Deep Neural Network on the GPU
        train_network()

        if done:
            state, _ = env.reset()
            epsilon = max(EPSILON_END, epsilon * EPSILON_DECAY)
            info_text.text = f"Episode: {episode}\nLast Score: {total_reward}\nEpsilon: {epsilon:.2f}\nDevice: {device}"
            episode += 1
            total_reward = 0
            break  # Exit the multi-step loop to render the reset

    # --- 3D RENDERING ---
    # Update the visual 3D elements based on the Gymnasium state
    # state[0] is cart position, state[2] is pole angle in radians
    cart_x = state[0]
    pole_angle_rad = state[2]

    # Smoothly move 3D models to match the physics engine
    cart.x = cart_x
    pole.x = cart_x

    # Ursina uses degrees for rotation, Gymnasium uses radians
    pole.rotation_z = math.degrees(pole_angle_rad)


# Run the 3D Engine
app.run()