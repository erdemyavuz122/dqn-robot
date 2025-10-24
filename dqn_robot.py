import gymnasium as gym
from gymnasium import spaces
import numpy as np
from stable_baselines3 import DQN
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import EvalCallback
import os


# ===============================
# 1) Özel Robot Ortamı (Obstacle'lı)
# ===============================
class SimpleRobotEnv(gym.Env):
    """
    2D grid: robot (🔵) hedefe (🟢) ulaşmaya çalışır, engeller (⬛) var.
    Gözlem: [robot_x, robot_y, target_x, target_y]  (float32)
    Aksiyonlar: 0=up, 1=down, 2=left, 3=right
    """
    metadata = {"render.modes": ["human"]}

    def __init__(self, grid_size=10, obstacle_count=5, max_steps=100, seed_val=None):
        super().__init__()
        self.grid_size = grid_size
        self.obstacle_count = obstacle_count
        self.max_steps = max_steps
        self.rng = np.random.default_rng(seed_val)

        # Aksiyon ve gözlem uzayları
        self.action_space = spaces.Discrete(4)
        self.observation_space = spaces.Box(
            low=0.0, high=float(grid_size - 1), shape=(4,), dtype=np.float32
        )

        # İç durum
        self.robot_pos = None
        self.target_pos = None
        self.obstacles = None
        self.steps = 0
        self.prev_dist = None

    def _sample_pos(self):
        # (x, y) integer konum
        return self.rng.integers(0, self.grid_size, size=2, dtype=np.int32)

    def _place_obstacles(self):
        obs = set()
        while len(obs) < self.obstacle_count:
            pos = tuple(self._sample_pos().tolist())
            if (pos != tuple(self.robot_pos)) and (pos != tuple(self.target_pos)):
                obs.add(pos)
        return obs

    def _get_obs(self):
        # float32 döndür
        return np.concatenate([self.robot_pos, self.target_pos]).astype(np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        self.robot_pos = self._sample_pos()
        self.target_pos = self._sample_pos()
        while np.array_equal(self.robot_pos, self.target_pos):
            self.target_pos = self._sample_pos()

        self.obstacles = self._place_obstacles()
        self.steps = 0
        self.prev_dist = np.linalg.norm(self.robot_pos - self.target_pos).astype(np.float32)

        return self._get_obs(), {}

    def step(self, action):
        x, y = self.robot_pos.astype(np.int32)

        if action == 0:   # up (y-1)
            y -= 1
        elif action == 1: # down (y+1)
            y += 1
        elif action == 2: # left (x-1)
            x -= 1
        elif action == 3: # right (x+1)
            x += 1

        # Sınırlar
        x = int(np.clip(x, 0, self.grid_size - 1))
        y = int(np.clip(y, 0, self.grid_size - 1))

        new_pos = (x, y)

        # Varsayılan küçük adım cezası
        reward = -0.05
        terminated = False

        info = {}
        # Engel çarpması
        if new_pos in self.obstacles:
            reward = -10.0
            terminated = True
            info["is_success"] = False
        else:
            self.robot_pos = np.array([x, y], dtype=np.int32)
            new_dist = np.linalg.norm(self.robot_pos - self.target_pos).astype(np.float32)
            reward += (self.prev_dist - new_dist) * 0.5
            self.prev_dist = new_dist

            if new_dist < 0.5:
                reward += 10.0
                terminated = True
                info["is_success"] = True
            else:
                info["is_success"] = False

        self.steps += 1
        truncated = False
        if self.steps >= self.max_steps and not terminated:
            reward += -1.0
            truncated = True
            # timeout başarısız sayılabilir
            info["is_success"] = False

        return self._get_obs(), float(reward), terminated, truncated, info
    def render(self):
        grid = np.full((self.grid_size, self.grid_size), '⬜', dtype='<U1')
        for ox, oy in self.obstacles:
            grid[oy, ox] = '⬛'
        tx, ty = self.target_pos
        rx, ry = self.robot_pos
        grid[int(ty), int(tx)] = '🟢'
        grid[int(ry), int(rx)] = '🔵'
        print("\n".join("".join(row) for row in grid))
        print()


# ===============================
# 2) Eğitim + Değerlendirme
# ===============================
if __name__ == "__main__":
    # Eğitim ve değerlendirme ortamlarını hazırla
    train_env = SimpleRobotEnv(grid_size=8, obstacle_count=6, max_steps=80, seed_val=42)
    check_env(train_env, warn=True)
    train_env = Monitor(train_env)  # episodik istatistikler için

    eval_env = SimpleRobotEnv(grid_size=8, obstacle_count=6, max_steps=80, seed_val=999)
    eval_env = Monitor(eval_env)

    # EvalCallback: en iyi modeli sakla
    os.makedirs("./dqn_robot_ckpt", exist_ok=True)
    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path="./dqn_robot_ckpt",
        log_path="./dqn_eval_logs",
        eval_freq=5_000,
        n_eval_episodes=10,
        deterministic=True
    )

    # DQN modeli (sağlam ayarlar)
    model = DQN(
        policy="MlpPolicy",
        env=train_env,
        learning_rate=1e-3,
        buffer_size=50_000,
        learning_starts=1_000,
        batch_size=64,
        gamma=0.99,
        train_freq=4,
        target_update_interval=500,
        exploration_fraction=0.3,     # epsilon lineer azalacak
        exploration_final_eps=0.05,   # minimum epsilon
        verbose=1,
        tensorboard_log="./dqn_robot_logs/"
    )

    # Eğitim
    model.learn(total_timesteps=100_000, callback=eval_cb)  # 100k iyi başlagıç

    # En iyi modeli yükle (EvalCallback kaydettiyse)
    best_path = "./dqn_robot_ckpt/best_model.zip"
    if os.path.exists(best_path):
        model = DQN.load(best_path, env=train_env)
        print("✅ En iyi model yüklendi:", best_path)
    else:
        print("ℹ️ Best model bulunamadı, son eğitim modelini kullanıyorum.")

    # Kısa bir test (başarı oranı)
    successes = 0
    episodes = 20
    for ep in range(episodes):
        obs, _ = train_env.reset()
        done = False
        truncated = False
        ep_success = False

        while not (done or truncated):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, truncated, info = train_env.step(action)
            # Monitor sarılı olsa da info aynen geçer
            if info.get("is_success", False):
                ep_success = True

        if ep_success:
            successes += 1

    print(f"🎯 Test başarı oranı: {successes}/{episodes} = {successes / episodes:.2%}")

    print("Loglar: ./dqn_robot_logs/  |  En iyi model: ./dqn_robot_ckpt/best_model.zip")
