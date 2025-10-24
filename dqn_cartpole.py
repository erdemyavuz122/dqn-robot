import gymnasium as gym
from gymnasium import spaces
import numpy as np
from stable_baselines3 import DQN

# Basit 2D ortam: robot hedefe ulaşmaya çalışıyor
class RobotEnv(gym.Env):
    def __init__(self):
        super(RobotEnv, self).__init__()
        # Gözlem uzayı: robotun (x, y) ve hedefin (x, y) konumu
        self.observation_space = spaces.Box(low=0, high=10, shape=(4,), dtype=np.float32)
        # Eylem uzayı: yukarı, aşağı, sola, sağa
        self.action_space = spaces.Discrete(4)
        self.reset()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.robot_pos = np.random.uniform(0, 10, size=(2,))
        self.target_pos = np.random.uniform(0, 10, size=(2,))
        obs = np.concatenate([self.robot_pos, self.target_pos])
        return obs, {}

    def step(self, action):
        # Hareket büyüklüğü
        step_size = 0.5
        if action == 0:   # Yukarı
            self.robot_pos[1] += step_size
        elif action == 1: # Aşağı
            self.robot_pos[1] -= step_size
        elif action == 2: # Sola
            self.robot_pos[0] -= step_size
        elif action == 3: # Sağa
            self.robot_pos[0] += step_size

        # Konumları sınırlayalım
        self.robot_pos = np.clip(self.robot_pos, 0, 10)

        # Mesafe
        distance = np.linalg.norm(self.robot_pos - self.target_pos)

        # Ödül fonksiyonu
        reward = -distance  # hedefe yaklaşınca ödül artar

        # Hedefe ulaşma durumu
        done = distance < 0.5

        obs = np.concatenate([self.robot_pos, self.target_pos])
        return obs, reward, done, False, {}

    def render(self):
        print(f"Robot: {self.robot_pos}, Target: {self.target_pos}")

# Ortamı kaydet
gym.register(id='RobotTarget-v0', entry_point=RobotEnv)

# Ortamı oluştur
env = gym.make('RobotTarget-v0')

# DQN modelini tanımla
model = DQN(
    "MlpPolicy",
    env,
    learning_rate=1e-3,
    buffer_size=50000,
    verbose=1,
    tensorboard_log="./dqn_robot_logs/"
)

# Eğit
model.learn(total_timesteps=20000)

# Eğitim sonrası ortalama ödülü ölçelim
total_rewards = []
for episode in range(10):
    obs, _ = env.reset()
    episode_reward = 0
    done = False
    while not done:
        action, _ = model.predict(obs)
        obs, reward, done, _, _ = env.step(action)
        episode_reward += reward
    total_rewards.append(episode_reward)

print(f"Ortalama ödül: {np.mean(total_rewards):.2f}")

# Test
obs, _ = env.reset()
for _ in range(50):
    action, _ = model.predict(obs)
    obs, reward, done, _, _ = env.step(action)
    env.render()
    if done:
        print("🎯 Hedefe ulaşıldı!")
        break
