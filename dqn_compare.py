import time
import numpy as np
import networkx as nx
from stable_baselines3 import DQN
from dqn_robot import SimpleRobotEnv  # kendi ortamını import ediyoruz

# -----------------------------
# 1️⃣ Klasik Algoritmalar
# -----------------------------

def build_graph(env: SimpleRobotEnv):
    """Grid haritasını Graph olarak kur (engeller hariç)"""
    G = nx.grid_2d_graph(env.grid_size, env.grid_size)
    # Engel olan düğümleri sil
    for obs in env.obstacles:
        if obs in G:
            G.remove_node(obs)
    return G

def run_a_star(env):
    G = build_graph(env)
    start = tuple(env.robot_pos)
    goal = tuple(env.target_pos)

    try:
        t0 = time.time()
        path = nx.astar_path(G, start, goal, heuristic=lambda a, b: np.linalg.norm(np.array(a) - np.array(b)))
        t1 = time.time()
        return len(path), t1 - t0
    except nx.NetworkXNoPath:
        return None, None

def run_dijkstra(env):
    G = build_graph(env)
    start = tuple(env.robot_pos)
    goal = tuple(env.target_pos)

    try:
        t0 = time.time()
        path = nx.shortest_path(G, start, goal)
        t1 = time.time()
        return len(path), t1 - t0
    except nx.NetworkXNoPath:
        return None, None


# -----------------------------
# 2️⃣ RL Ajanı (önceden eğitilmiş model)
# -----------------------------
def run_rl(env, model):
    obs, _ = env.reset()
    done, truncated = False, False
    steps = 0
    start_time = time.time()

    while not (done or truncated) and steps < 200:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, truncated, _ = env.step(action)
        steps += 1

    duration = time.time() - start_time
    success = done
    return steps, duration, success


# -----------------------------
# 3️⃣ Karşılaştırma Deneyi
# -----------------------------
if __name__ == "__main__":
    env = SimpleRobotEnv(grid_size=8, obstacle_count=8, max_steps=100)
    model = DQN.load("./dqn_robot_ckpt/best_model.zip")

    trials = 20
    results = {"A*": [], "Dijkstra": [], "RL": []}

    for i in range(trials):
        obs, _ = env.reset()
        # RL ajanı
        rl_steps, rl_time, rl_success = run_rl(env, model)

        # A* ve Dijkstra aynı ortamda test ediliyor (aynı robot & hedef & engeller)
        a_star_len, a_star_time = run_a_star(env)
        dijkstra_len, dijkstra_time = run_dijkstra(env)

        results["A*"].append((a_star_len, a_star_time))
        results["Dijkstra"].append((dijkstra_len, dijkstra_time))
        results["RL"].append((rl_steps, rl_time, rl_success))

    # -----------------------------
    # 4️⃣ Sonuçların Özeti
    # -----------------------------
    a_star_lengths = [x[0] for x in results["A*"] if x[0]]
    dijkstra_lengths = [x[0] for x in results["Dijkstra"] if x[0]]
    rl_steps_all = [x[0] for x in results["RL"] if x[2]]  # sadece başarılı RL bölümleri

    print("\n🔹 Ortalama Yol Uzunluğu (basamak sayısı):")
    print(f"A*: {np.mean(a_star_lengths):.2f}")
    print(f"Dijkstra: {np.mean(dijkstra_lengths):.2f}")
    print(f"RL (başarılı epizodlar): {np.mean(rl_steps_all):.2f}")

    print("\n🔹 Ortalama Hesaplama Süresi (saniye):")
    print(f"A*: {np.mean([x[1] for x in results['A*'] if x[1]]):.6f}")
    print(f"Dijkstra: {np.mean([x[1] for x in results['Dijkstra'] if x[1]]):.6f}")
    print(f"RL: {np.mean([x[1] for x in results['RL'] if x[1]]):.6f}")

    success_rate = np.mean([1 if x[2] else 0 for x in results["RL"]])
    print(f"\n🎯 RL Başarı Oranı: {success_rate*100:.1f}%")
