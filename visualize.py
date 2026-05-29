"""
K-d Tree Visualization Script
===============================
Generates publication-quality graphs for poster presentation.

Graphs produced:
1. Search Time vs Dataset Size (k-d tree vs brute force)
2. Search Time vs Dimensionality (curse of dimensionality)
3. Build Time vs Dataset Size
4. Nodes Visited vs Dataset Size (showing O(log n) behavior)
5. k-NN Performance Comparison
6. 2D k-d Tree Structure Visualization
7. Speedup Factor Chart
8. Nodes Visited Distribution

Author: CSE 375 - Advanced Algorithms (Spring 2026)
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
import csv
import os
import sys

from kdtree import KDTree, generate_random_points

# ============================================================================
# Configuration
# ============================================================================
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
GRAPHS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "graphs")

# Poster-friendly style
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['DejaVu Sans', 'Arial', 'Helvetica'],
    'font.size': 14,
    'axes.titlesize': 18,
    'axes.labelsize': 16,
    'xtick.labelsize': 13,
    'ytick.labelsize': 13,
    'legend.fontsize': 13,
    'figure.dpi': 200,
    'savefig.dpi': 300,
    'axes.grid': True,
    'grid.alpha': 0.3,
    'axes.spines.top': False,
    'axes.spines.right': False,
})

# Color palette (poster-friendly)
COLORS = {
    'kdtree': '#2563EB',      # Blue
    'bruteforce': '#DC2626',   # Red
    'speedup': '#059669',      # Green
    'nodes': '#7C3AED',        # Purple
    'build': '#D97706',        # Amber
    'accent': '#EC4899',       # Pink
    'bg': '#F8FAFC',           # Light background
}


def load_csv(filename):
    """Load CSV file into list of dicts with numeric conversion."""
    filepath = os.path.join(RESULTS_DIR, filename)
    results = []
    with open(filepath, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            converted = {}
            for k, v in row.items():
                try:
                    converted[k] = float(v)
                except ValueError:
                    converted[k] = v
            results.append(converted)
    return results


def ensure_dirs():
    os.makedirs(GRAPHS_DIR, exist_ok=True)


# ============================================================================
# Graph 1: Search Time vs Dataset Size
# ============================================================================
def plot_search_time_vs_size():
    """Log-log plot of search time vs dataset size."""
    data = load_csv("exp1_size_scaling.csv")
    
    n_vals = [d['n'] for d in data]
    kd_times = [d['kd_search_ms'] for d in data]
    bf_times = [d['bf_search_ms'] for d in data]
    
    fig, ax = plt.subplots(figsize=(10, 7))
    fig.patch.set_facecolor('white')
    
    ax.loglog(n_vals, kd_times, 'o-', color=COLORS['kdtree'], linewidth=2.5,
              markersize=8, label='K-d Tree', markerfacecolor='white',
              markeredgewidth=2, markeredgecolor=COLORS['kdtree'])
    ax.loglog(n_vals, bf_times, 's-', color=COLORS['bruteforce'], linewidth=2.5,
              markersize=8, label='Brute Force', markerfacecolor='white',
              markeredgewidth=2, markeredgecolor=COLORS['bruteforce'])
    
    ax.set_xlabel('Dataset Size (n)', fontweight='bold')
    ax.set_ylabel('Average Search Time (ms)', fontweight='bold')
    ax.set_title('Nearest Neighbor Search Time vs Dataset Size\n(Dimension = 3)', 
                 fontweight='bold', pad=15)
    ax.legend(loc='upper left', framealpha=0.9, edgecolor='gray')
    
    # Add annotation for speedup at largest size
    last = data[-1]
    ax.annotate(f'{last["speedup"]:.0f}x faster',
                xy=(last['n'], last['kd_search_ms']),
                xytext=(last['n'] / 5, last['kd_search_ms'] * 3),
                arrowprops=dict(arrowstyle='->', color=COLORS['speedup'], lw=2),
                fontsize=14, fontweight='bold', color=COLORS['speedup'])
    
    ax.grid(True, alpha=0.3, which='both')
    plt.tight_layout()
    plt.savefig(os.path.join(GRAPHS_DIR, "01_search_time_vs_size.png"))
    plt.close()
    print("  ✓ Graph 1: Search Time vs Dataset Size")


# ============================================================================
# Graph 2: Search Time vs Dimensionality
# ============================================================================
def plot_search_time_vs_dim():
    """Shows the curse of dimensionality."""
    data = load_csv("exp2_dimension_scaling.csv")
    
    dims = [d['dim'] for d in data]
    kd_times = [d['kd_search_ms'] for d in data]
    bf_times = [d['bf_search_ms'] for d in data]
    
    fig, ax1 = plt.subplots(figsize=(10, 7))
    fig.patch.set_facecolor('white')
    
    ax1.semilogy(dims, kd_times, 'o-', color=COLORS['kdtree'], linewidth=2.5,
                 markersize=8, label='K-d Tree', markerfacecolor='white',
                 markeredgewidth=2)
    ax1.semilogy(dims, bf_times, 's-', color=COLORS['bruteforce'], linewidth=2.5,
                 markersize=8, label='Brute Force', markerfacecolor='white',
                 markeredgewidth=2)
    
    ax1.set_xlabel('Number of Dimensions (k)', fontweight='bold')
    ax1.set_ylabel('Average Search Time (ms)', fontweight='bold')
    ax1.set_title('Nearest Neighbor Search Time vs Dimensionality\n(n = 50,000) — Curse of Dimensionality',
                  fontweight='bold', pad=15)
    
    # Add shaded region where k-d tree loses advantage
    crossover_idx = None
    for i, d in enumerate(data):
        if d['speedup'] < 2.0:
            crossover_idx = i
            break
    
    if crossover_idx:
        ax1.axvspan(dims[crossover_idx], dims[-1], alpha=0.1, color='red',
                    label='Diminishing Advantage Zone')
    
    ax1.legend(loc='upper left', framealpha=0.9, edgecolor='gray')
    ax1.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(GRAPHS_DIR, "02_search_time_vs_dim.png"))
    plt.close()
    print("  ✓ Graph 2: Search Time vs Dimensionality")


# ============================================================================
# Graph 3: Build Time vs Dataset Size
# ============================================================================
def plot_build_time():
    """Build time showing O(n log n) behavior."""
    data = load_csv("exp3_build_time.csv")
    
    n_vals = [d['n'] for d in data]
    build_times = [d['build_time_ms'] for d in data]
    
    fig, ax = plt.subplots(figsize=(10, 7))
    fig.patch.set_facecolor('white')
    
    ax.loglog(n_vals, build_times, 'o-', color=COLORS['build'], linewidth=2.5,
              markersize=8, label='Measured Build Time', markerfacecolor='white',
              markeredgewidth=2, markeredgecolor=COLORS['build'])
    
    # Theoretical O(n log n) reference line
    n_arr = np.array(n_vals)
    theoretical = n_arr * np.log2(n_arr)
    # Scale to match
    scale = build_times[len(build_times)//2] / theoretical[len(theoretical)//2]
    ax.loglog(n_vals, theoretical * scale, '--', color='gray', linewidth=1.5,
              label='O(n log n) reference', alpha=0.7)
    
    ax.set_xlabel('Dataset Size (n)', fontweight='bold')
    ax.set_ylabel('Build Time (ms)', fontweight='bold')
    ax.set_title('K-d Tree Construction Time vs Dataset Size\n(Dimension = 3)',
                 fontweight='bold', pad=15)
    ax.legend(loc='upper left', framealpha=0.9, edgecolor='gray')
    ax.grid(True, alpha=0.3, which='both')
    
    plt.tight_layout()
    plt.savefig(os.path.join(GRAPHS_DIR, "03_build_time.png"))
    plt.close()
    print("  ✓ Graph 3: Build Time vs Dataset Size")


# ============================================================================
# Graph 4: Nodes Visited vs Dataset Size
# ============================================================================
def plot_nodes_visited():
    """Shows O(log n) search behavior via nodes visited."""
    data = load_csv("exp6_nodes_visited.csv")
    
    n_vals = [d['n'] for d in data]
    avg_nodes = [d['avg_nodes_visited'] for d in data]
    min_nodes = [d['min_nodes_visited'] for d in data]
    max_nodes = [d['max_nodes_visited'] for d in data]
    log2_n = [d['log2_n'] for d in data]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
    fig.patch.set_facecolor('white')
    
    # Left: Nodes visited vs n
    ax1.semilogx(n_vals, avg_nodes, 'o-', color=COLORS['nodes'], linewidth=2.5,
                 markersize=8, label='Avg Nodes Visited', markerfacecolor='white',
                 markeredgewidth=2)
    ax1.fill_between(n_vals, min_nodes, max_nodes, alpha=0.15, color=COLORS['nodes'],
                     label='Min-Max Range')
    
    # Theoretical O(log n) reference
    scale = avg_nodes[len(avg_nodes)//2] / log2_n[len(log2_n)//2]
    theoretical_log = [l * scale for l in log2_n]
    ax1.semilogx(n_vals, theoretical_log, '--', color='gray', linewidth=1.5,
                 label='O(log n) reference', alpha=0.7)
    
    ax1.set_xlabel('Dataset Size (n)', fontweight='bold')
    ax1.set_ylabel('Nodes Visited', fontweight='bold')
    ax1.set_title('Nodes Visited During NN Search\n(Dimension = 3)', fontweight='bold', pad=15)
    ax1.legend(loc='upper left', framealpha=0.9, edgecolor='gray')
    ax1.grid(True, alpha=0.3)
    
    # Right: Fraction of dataset visited
    fractions = [d['fraction_of_n_pct'] for d in data]
    colors = [COLORS['nodes'] if f < 5 else COLORS['bruteforce'] for f in fractions]
    bars = ax2.bar(range(len(n_vals)), fractions, color=colors, alpha=0.8, edgecolor='white')
    ax2.set_xticks(range(len(n_vals)))
    ax2.set_xticklabels([f"{int(n):,}" for n in n_vals], rotation=45, ha='right')
    ax2.set_xlabel('Dataset Size (n)', fontweight='bold')
    ax2.set_ylabel('% of Dataset Visited', fontweight='bold')
    ax2.set_title('Fraction of Dataset Visited\n(Dimension = 3)', fontweight='bold', pad=15)
    
    # Add value labels
    for bar, frac in zip(bars, fractions):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                 f'{frac:.1f}%', ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    ax2.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(os.path.join(GRAPHS_DIR, "04_nodes_visited.png"))
    plt.close()
    print("  ✓ Graph 4: Nodes Visited Analysis")


# ============================================================================
# Graph 5: Speedup Factor
# ============================================================================
def plot_speedup():
    """Speedup chart - impressive numbers for poster."""
    data = load_csv("exp1_size_scaling.csv")
    
    n_vals = [d['n'] for d in data]
    speedups = [d['speedup'] for d in data]
    
    fig, ax = plt.subplots(figsize=(10, 7))
    fig.patch.set_facecolor('white')
    
    bars = ax.bar(range(len(n_vals)), speedups, color=COLORS['speedup'], 
                  alpha=0.85, edgecolor='white', linewidth=1.5)
    
    # Gradient effect
    for i, bar in enumerate(bars):
        bar.set_alpha(0.6 + 0.4 * i / len(bars))
    
    ax.set_xticks(range(len(n_vals)))
    ax.set_xticklabels([f"{int(n):,}" for n in n_vals], rotation=45, ha='right')
    ax.set_xlabel('Dataset Size (n)', fontweight='bold')
    ax.set_ylabel('Speedup Factor (×)', fontweight='bold')
    ax.set_title('K-d Tree Speedup Over Brute Force\n(Dimension = 3, Nearest Neighbor)',
                 fontweight='bold', pad=15)
    
    # Add value labels
    for bar, speedup in zip(bars, speedups):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f'{speedup:.1f}×', ha='center', va='bottom', fontsize=12, fontweight='bold',
                color=COLORS['speedup'])
    
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(os.path.join(GRAPHS_DIR, "05_speedup.png"))
    plt.close()
    print("  ✓ Graph 5: Speedup Factor")


# ============================================================================
# Graph 6: k-NN Performance
# ============================================================================
def plot_knn_performance():
    """k-NN performance for different k values."""
    data = load_csv("exp4_knn.csv")
    
    k_vals = [int(d['k']) for d in data]
    kd_times = [d['kd_search_ms'] for d in data]
    bf_times = [d['bf_search_ms'] for d in data]
    speedups = [d['speedup'] for d in data]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
    fig.patch.set_facecolor('white')
    
    # Left: Search times
    x = np.arange(len(k_vals))
    width = 0.35
    
    bars1 = ax1.bar(x - width/2, kd_times, width, color=COLORS['kdtree'],
                    label='K-d Tree', alpha=0.85, edgecolor='white')
    bars2 = ax1.bar(x + width/2, bf_times, width, color=COLORS['bruteforce'],
                    label='Brute Force', alpha=0.85, edgecolor='white')
    
    ax1.set_xticks(x)
    ax1.set_xticklabels([str(k) for k in k_vals])
    ax1.set_xlabel('k (Number of Neighbors)', fontweight='bold')
    ax1.set_ylabel('Average Search Time (ms)', fontweight='bold')
    ax1.set_title('k-NN Search Time Comparison\n(n = 50,000, dim = 3)', fontweight='bold', pad=15)
    ax1.legend(framealpha=0.9, edgecolor='gray')
    ax1.grid(True, alpha=0.3, axis='y')
    
    # Right: Speedup
    ax2.bar(x, speedups, color=COLORS['speedup'], alpha=0.85, edgecolor='white')
    ax2.set_xticks(x)
    ax2.set_xticklabels([str(k) for k in k_vals])
    ax2.set_xlabel('k (Number of Neighbors)', fontweight='bold')
    ax2.set_ylabel('Speedup Factor (×)', fontweight='bold')
    ax2.set_title('K-d Tree Speedup for k-NN\n(n = 50,000, dim = 3)', fontweight='bold', pad=15)
    
    for i, (xi, sp) in enumerate(zip(x, speedups)):
        ax2.text(xi, sp + 0.3, f'{sp:.1f}×', ha='center', va='bottom',
                 fontsize=12, fontweight='bold', color=COLORS['speedup'])
    
    ax2.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(os.path.join(GRAPHS_DIR, "06_knn_performance.png"))
    plt.close()
    print("  ✓ Graph 6: k-NN Performance")


# ============================================================================
# Graph 7: 2D K-d Tree Visualization
# ============================================================================
def plot_2d_tree_structure():
    """
    Visualize the k-d tree partitioning in 2D space.
    This is the most visually impressive graph for the poster.
    """
    np.random.seed(42)
    points = np.random.uniform(0, 100, size=(30, 2))
    
    tree = KDTree(points)
    query = np.array([55, 45])
    result = tree.nearest_neighbor(query)
    
    fig, axes = plt.subplots(1, 2, figsize=(18, 8))
    fig.patch.set_facecolor('white')
    
    # ---- Left: Tree partitioning ----
    ax1 = axes[0]
    ax1.set_xlim(-2, 102)
    ax1.set_ylim(-2, 102)
    
    # Draw partitions
    def draw_partitions(node, x_min, x_max, y_min, y_max, ax):
        if node is None:
            return
        
        if node.axis == 0:  # vertical split
            ax.plot([node.point[0], node.point[0]], [y_min, y_max],
                    color='#94A3B8', linewidth=1, alpha=0.6, linestyle='-')
            draw_partitions(node.left, x_min, node.point[0], y_min, y_max, ax)
            draw_partitions(node.right, node.point[0], x_max, y_min, y_max, ax)
        else:  # horizontal split
            ax.plot([x_min, x_max], [node.point[1], node.point[1]],
                    color='#94A3B8', linewidth=1, alpha=0.6, linestyle='--')
            draw_partitions(node.left, x_min, x_max, y_min, node.point[1], ax)
            draw_partitions(node.right, x_min, x_max, node.point[1], y_max, ax)
    
    draw_partitions(tree.root, 0, 100, 0, 100, ax1)
    
    # Draw points
    ax1.scatter(points[:, 0], points[:, 1], c=COLORS['kdtree'], s=60, 
                zorder=5, edgecolors='white', linewidth=1.5, label='Data Points')
    
    # Draw query point
    ax1.scatter([query[0]], [query[1]], c=COLORS['bruteforce'], s=150,
                marker='*', zorder=6, edgecolors='black', linewidth=1,
                label='Query Point')
    
    # Draw nearest neighbor
    ax1.scatter([result.point[0]], [result.point[1]], c=COLORS['speedup'], s=120,
                marker='D', zorder=6, edgecolors='black', linewidth=1,
                label='Nearest Neighbor')
    
    # Draw distance line
    ax1.plot([query[0], result.point[0]], [query[1], result.point[1]],
             color=COLORS['accent'], linewidth=2, linestyle='--', alpha=0.8)
    
    # Draw search radius circle
    circle = plt.Circle((query[0], query[1]), result.distance, fill=False,
                        color=COLORS['accent'], linewidth=1.5, linestyle=':', alpha=0.6)
    ax1.add_patch(circle)
    
    ax1.set_xlabel('X coordinate', fontweight='bold')
    ax1.set_ylabel('Y coordinate', fontweight='bold')
    ax1.set_title('K-d Tree Space Partitioning\n(30 points in 2D)', fontweight='bold', pad=15)
    ax1.legend(loc='upper right', framealpha=0.9, edgecolor='gray')
    ax1.set_aspect('equal')
    
    # ---- Right: Tree structure ----
    ax2 = axes[1]
    ax2.set_xlim(-1, 1)
    ax2.set_ylim(-0.1, 1.1)
    ax2.axis('off')
    
    # Draw tree nodes (limited depth for clarity)
    def draw_tree_nodes(node, x, y, dx, depth, max_depth, ax):
        if node is None or depth > max_depth:
            return
        
        # Node color based on axis
        color = COLORS['kdtree'] if node.axis == 0 else COLORS['accent']
        
        # Draw children first (edges)
        child_y = y - 0.18
        if node.left is not None and depth < max_depth:
            ax.plot([x, x - dx], [y, child_y], color='#94A3B8', linewidth=1.5, zorder=1)
            draw_tree_nodes(node.left, x - dx, child_y, dx * 0.5, depth + 1, max_depth, ax)
        
        if node.right is not None and depth < max_depth:
            ax.plot([x, x + dx], [y, child_y], color='#94A3B8', linewidth=1.5, zorder=1)
            draw_tree_nodes(node.right, x + dx, child_y, dx * 0.5, depth + 1, max_depth, ax)
        
        # Draw node
        ax.scatter([x], [y], c=color, s=200, zorder=5, edgecolors='white', linewidth=2)
        label = f"({node.point[0]:.0f},{node.point[1]:.0f})"
        ax.text(x, y + 0.04, label, ha='center', va='bottom', fontsize=8,
                fontweight='bold', color='#1E293B')
    
    draw_tree_nodes(tree.root, 0, 1.0, 0.35, 0, 4, ax2)
    
    # Legend
    ax2.scatter([], [], c=COLORS['kdtree'], s=100, label='Split on X-axis')
    ax2.scatter([], [], c=COLORS['accent'], s=100, label='Split on Y-axis')
    ax2.legend(loc='lower center', framealpha=0.9, edgecolor='gray', ncol=2)
    ax2.set_title('K-d Tree Structure\n(Top 5 levels shown)', fontweight='bold', pad=15)
    
    plt.tight_layout()
    plt.savefig(os.path.join(GRAPHS_DIR, "07_2d_tree_visualization.png"))
    plt.close()
    print("  ✓ Graph 7: 2D Tree Visualization")


# ============================================================================
# Graph 8: Dimension Scaling - % Nodes Visited
# ============================================================================
def plot_dimension_nodes():
    """Shows how % nodes visited increases with dimensionality."""
    data = load_csv("exp2_dimension_scaling.csv")
    
    dims = [int(d['dim']) for d in data]
    fractions = [d['fraction_visited_pct'] for d in data]
    speedups = [d['speedup'] for d in data]
    
    fig, ax1 = plt.subplots(figsize=(10, 7))
    fig.patch.set_facecolor('white')
    
    color1 = COLORS['nodes']
    color2 = COLORS['speedup']
    
    ax1.bar(range(len(dims)), fractions, color=color1, alpha=0.75, edgecolor='white',
            label='% Nodes Visited')
    ax1.set_xlabel('Number of Dimensions', fontweight='bold')
    ax1.set_ylabel('% of Dataset Visited', fontweight='bold', color=color1)
    ax1.tick_params(axis='y', labelcolor=color1)
    ax1.set_xticks(range(len(dims)))
    ax1.set_xticklabels([str(d) for d in dims])
    
    ax2 = ax1.twinx()
    ax2.plot(range(len(dims)), speedups, 'o-', color=color2, linewidth=2.5,
             markersize=8, label='Speedup', markerfacecolor='white', markeredgewidth=2)
    ax2.set_ylabel('Speedup Factor (×)', fontweight='bold', color=color2)
    ax2.tick_params(axis='y', labelcolor=color2)
    
    # Add threshold line at speedup = 1
    ax2.axhline(y=1, color='red', linestyle='--', alpha=0.5, linewidth=1)
    ax2.text(len(dims) - 1.5, 1.3, 'Break-even line', color='red', fontsize=11, alpha=0.7)
    
    ax1.set_title('Curse of Dimensionality: Nodes Visited & Speedup\n(n = 50,000)',
                  fontweight='bold', pad=15)
    
    # Combined legend
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left', framealpha=0.9)
    
    ax1.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(os.path.join(GRAPHS_DIR, "08_dimension_curse.png"))
    plt.close()
    print("  ✓ Graph 8: Curse of Dimensionality")


# ============================================================================
# Graph 9: Step-by-step NN Search Visualization
# ============================================================================
def plot_nn_search_steps():
    """
    Step-by-step visualization of the nearest neighbor search algorithm.
    Shows how the algorithm prunes branches.
    """
    np.random.seed(42)
    points = np.array([
        [30, 40], [5, 25], [10, 12], [70, 70], [50, 30],
        [35, 45], [80, 40], [60, 80], [90, 60], [20, 35],
        [45, 55], [65, 20], [15, 60], [55, 10], [75, 85],
        [25, 75], [85, 25], [40, 65], [10, 50], [95, 45]
    ], dtype=np.float64)
    
    tree = KDTree(points)
    query = np.array([52, 42])
    
    # Track search path
    search_path = []
    best_history = []
    
    def trace_nn(node, query, best, path):
        if node is None:
            return
        path.append(node.point.copy())
        
        dist = np.sqrt(np.sum((node.point - query) ** 2))
        if dist < best[1]:
            best[0] = node.point.copy()
            best[1] = dist
        best_history.append((best[0].copy(), best[1]))
        
        axis = node.axis
        diff = query[axis] - node.point[axis]
        
        if diff <= 0:
            near, far = node.left, node.right
        else:
            near, far = node.right, node.left
        
        trace_nn(near, query, best, path)
        if abs(diff) < best[1]:
            trace_nn(far, query, best, path)
    
    best = [None, float('inf')]
    trace_nn(tree.root, query, best, search_path)
    
    fig, ax = plt.subplots(figsize=(10, 10))
    fig.patch.set_facecolor('white')
    
    ax.set_xlim(-5, 105)
    ax.set_ylim(-5, 105)
    
    # Draw partitions
    def draw_partitions(node, x_min, x_max, y_min, y_max, ax):
        if node is None:
            return
        if node.axis == 0:
            ax.plot([node.point[0], node.point[0]], [y_min, y_max],
                    color='#CBD5E1', linewidth=0.8, alpha=0.5)
            draw_partitions(node.left, x_min, node.point[0], y_min, y_max, ax)
            draw_partitions(node.right, node.point[0], x_max, y_min, y_max, ax)
        else:
            ax.plot([x_min, x_max], [node.point[1], node.point[1]],
                    color='#CBD5E1', linewidth=0.8, alpha=0.5, linestyle='--')
            draw_partitions(node.left, x_min, x_max, y_min, node.point[1], ax)
            draw_partitions(node.right, x_min, x_max, node.point[1], y_max, ax)
    
    draw_partitions(tree.root, 0, 100, 0, 100, ax)
    
    # Non-visited points (gray)
    visited_set = set([tuple(p) for p in search_path])
    for p in points:
        if tuple(p) not in visited_set:
            ax.scatter([p[0]], [p[1]], c='#CBD5E1', s=60, zorder=3, 
                      edgecolors='#94A3B8', linewidth=1)
    
    # Draw search path
    for i in range(len(search_path) - 1):
        ax.annotate('', xy=search_path[i+1], xytext=search_path[i],
                    arrowprops=dict(arrowstyle='->', color=COLORS['kdtree'],
                                   lw=1.5, alpha=0.4))
    
    # Visited points with order numbers
    for i, p in enumerate(search_path):
        ax.scatter([p[0]], [p[1]], c=COLORS['kdtree'], s=100, zorder=5,
                  edgecolors='white', linewidth=2)
        ax.text(p[0] + 2, p[1] + 2, str(i+1), fontsize=10, fontweight='bold',
                color=COLORS['kdtree'], zorder=6)
    
    # Query point
    ax.scatter([query[0]], [query[1]], c=COLORS['bruteforce'], s=200, marker='*',
              zorder=7, edgecolors='black', linewidth=1, label='Query')
    ax.text(query[0] + 3, query[1] - 4, 'Query', fontsize=12, fontweight='bold',
            color=COLORS['bruteforce'])
    
    # Nearest neighbor
    ax.scatter([best[0][0]], [best[0][1]], c=COLORS['speedup'], s=150, marker='D',
              zorder=7, edgecolors='black', linewidth=1, label='Nearest')
    
    # Distance circle
    circle = plt.Circle((query[0], query[1]), best[1], fill=False,
                        color=COLORS['accent'], linewidth=2, linestyle=':', alpha=0.7)
    ax.add_patch(circle)
    
    ax.set_xlabel('X coordinate', fontweight='bold')
    ax.set_ylabel('Y coordinate', fontweight='bold')
    ax.set_title(f'Nearest Neighbor Search Trace\n'
                 f'Visited {len(search_path)}/{len(points)} nodes '
                 f'(pruned {len(points)-len(search_path)} nodes)',
                 fontweight='bold', pad=15)
    ax.legend(loc='upper right', framealpha=0.9, edgecolor='gray', fontsize=12)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.2)
    
    plt.tight_layout()
    plt.savefig(os.path.join(GRAPHS_DIR, "09_nn_search_trace.png"))
    plt.close()
    print("  ✓ Graph 9: NN Search Step-by-Step Trace")


# ============================================================================
# Graph 10: Comprehensive Comparison Table (as image)
# ============================================================================
def plot_comparison_table():
    """Create a visual comparison table between k-d tree and brute force."""
    fig, ax = plt.subplots(figsize=(12, 5))
    fig.patch.set_facecolor('white')
    ax.axis('off')
    
    table_data = [
        ['Metric', 'K-d Tree', 'Brute Force (Linear)'],
        ['Build Time', 'O(n log n)', 'O(1) (no preprocessing)'],
        ['NN Search (avg)', 'O(log n)', 'O(n)'],
        ['NN Search (worst)', 'O(n)', 'O(n)'],
        ['k-NN Search', 'O(k log n)', 'O(n + k log k)'],
        ['Range Search', 'O(√n + k)', 'O(n)'],
        ['Space', 'O(n)', 'O(n)'],
        ['Insert', 'O(log n)', 'O(1)'],
        ['Best for', 'Low dimensions (k < 20)', 'High dimensions / small n'],
    ]
    
    table = ax.table(cellText=table_data, loc='center', cellLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(13)
    table.scale(1.2, 2.0)
    
    # Style header row
    for j in range(3):
        cell = table[0, j]
        cell.set_facecolor('#1E293B')
        cell.set_text_props(color='white', fontweight='bold', fontsize=14)
    
    # Style data rows
    for i in range(1, len(table_data)):
        table[i, 0].set_facecolor('#F1F5F9')
        table[i, 0].set_text_props(fontweight='bold')
        table[i, 1].set_facecolor('#EFF6FF')  # Light blue
        table[i, 2].set_facecolor('#FEF2F2')  # Light red
    
    ax.set_title('Algorithm Complexity Comparison: K-d Tree vs Brute Force',
                 fontweight='bold', fontsize=16, pad=20)
    
    plt.tight_layout()
    plt.savefig(os.path.join(GRAPHS_DIR, "10_comparison_table.png"))
    plt.close()
    print("  ✓ Graph 10: Comparison Table")


# ============================================================================
# Main
# ============================================================================
def main():
    print("╔══════════════════════════════════════════════════════════════════╗")
    print("║       K-d Tree Visualizations for Poster                       ║")
    print("╚══════════════════════════════════════════════════════════════════╝")
    
    ensure_dirs()
    
    print("\nGenerating graphs...")
    
    try:
        plot_search_time_vs_size()
    except Exception as e:
        print(f"  ✗ Graph 1 failed: {e}")
    
    try:
        plot_search_time_vs_dim()
    except Exception as e:
        print(f"  ✗ Graph 2 failed: {e}")
    
    try:
        plot_build_time()
    except Exception as e:
        print(f"  ✗ Graph 3 failed: {e}")
    
    try:
        plot_nodes_visited()
    except Exception as e:
        print(f"  ✗ Graph 4 failed: {e}")
    
    try:
        plot_speedup()
    except Exception as e:
        print(f"  ✗ Graph 5 failed: {e}")
    
    try:
        plot_knn_performance()
    except Exception as e:
        print(f"  ✗ Graph 6 failed: {e}")
    
    try:
        plot_2d_tree_structure()
    except Exception as e:
        print(f"  ✗ Graph 7 failed: {e}")
    
    try:
        plot_dimension_nodes()
    except Exception as e:
        print(f"  ✗ Graph 8 failed: {e}")
    
    try:
        plot_nn_search_steps()
    except Exception as e:
        print(f"  ✗ Graph 9 failed: {e}")
    
    try:
        plot_comparison_table()
    except Exception as e:
        print(f"  ✗ Graph 10 failed: {e}")
    
    print(f"\n✓ All graphs saved to: {GRAPHS_DIR}")
    print("  These images can be directly included in your poster template.")


if __name__ == "__main__":
    main()
