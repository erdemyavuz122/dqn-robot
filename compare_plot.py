import matplotlib.pyplot as plt
import numpy as np

# Algorithms
algorithms = ['A*', 'Dijkstra', 'RL (DQN)']

# Criteria (normalized on a 0–10 scale)
criteria = [
    'Computation Speed',
    'Path Optimality',
    'Adaptability',
    'Generalization Ability',
    'Noise Tolerance'
]

# Normalized values (10 = best)
data = np.array([
    [10, 10, 3, 2, 1],   # A*
    [9, 10, 3, 2, 1],    # Dijkstra
    [7, 9, 10, 10, 9]    # RL (DQN)
])

# Compute angles
num_vars = len(criteria)
angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
data = np.concatenate((data, data[:, [0]]), axis=1)
angles += angles[:1]

# Create radar plot
fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))

# Plot each algorithm
colors = ['skyblue', 'lightgreen', 'salmon']
for i, algo in enumerate(algorithms):
    ax.plot(angles, data[i], color=colors[i], linewidth=2, label=algo)
    ax.fill(angles, data[i], color=colors[i], alpha=0.25)

# Axis labels
ax.set_xticks(angles[:-1])
ax.set_xticklabels(criteria, fontsize=10)
ax.set_yticks([2, 4, 6, 8, 10])
ax.set_yticklabels(['2', '4', '6', '8', '10'])
ax.set_title('Multi-Dimensional Comparison of A*, Dijkstra, and RL (DQN)', fontsize=13, fontweight='bold', pad=20)
ax.legend(loc='upper right', bbox_to_anchor=(1.25, 1.15))

plt.tight_layout()
plt.show()
