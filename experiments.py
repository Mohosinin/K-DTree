"""
K-d Tree Experiments & Benchmarks
==================================
This script runs comprehensive experiments comparing k-d tree performance
against brute force search across various parameters:

1. Dataset size scaling (fixed dimensions)
2. Dimensionality scaling (fixed dataset size)
3. Query performance (nodes visited analysis)
4. Build time comparison
5. k-NN performance
6. Range search performance

All results are saved as CSV tables and PNG graphs for poster inclusion.

Author: CSE 375 - Advanced Algorithms (Spring 2026)
"""

import numpy as np
import time
import csv
import os
import sys
from kdtree import KDTree, BruteForceSearch, generate_random_points, verify_correctness

# ============================================================================
# Configuration
# ============================================================================
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
NUM_QUERIES = 200  # Number of queries per experiment
SEED = 42

# Dataset sizes to test
DATASET_SIZES = [100, 500, 1000, 5000, 10000, 50000, 100000, 500000]

# Dimensions to test
DIMENSIONS = [2, 3, 5, 7, 10, 15, 20]

# Fixed parameters
FIXED_DIM = 3      # Fixed dimension for size scaling experiments
FIXED_SIZE = 10000  # Fixed size for dimension scaling experiments


def ensure_output_dir():
    os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================================
# Experiment 1: Search Time vs Dataset Size (Fixed Dimension)
# ============================================================================
def experiment_1_size_scaling():
    """
    Compare k-d tree vs brute force search time as dataset size increases.
    Fixed dimension = 3.
    """
    print("\n" + "=" * 70)
    print("EXPERIMENT 1: Search Time vs Dataset Size (Dim = {})".format(FIXED_DIM))
    print("=" * 70)
    
    results = []
    
    for n in DATASET_SIZES:
        print(f"\n  Testing n = {n:>7,} ...", end=" ", flush=True)
        
        # Generate data
        points = generate_random_points(n, FIXED_DIM, seed=SEED)
        queries = generate_random_points(NUM_QUERIES, FIXED_DIM, seed=SEED + 1)
        
        # Build k-d tree
        kd_build_start = time.perf_counter()
        kdtree = KDTree(points)
        kd_build_time = time.perf_counter() - kd_build_start
        
        # Build brute force
        bf = BruteForceSearch(points)
        
        # Benchmark k-d tree search
        kd_times = []
        kd_nodes = []
        for q in queries:
            t0 = time.perf_counter()
            result = kdtree.nearest_neighbor(q)
            t1 = time.perf_counter()
            kd_times.append(t1 - t0)
            kd_nodes.append(result.nodes_visited)
        
        kd_avg_time = np.mean(kd_times) * 1000  # ms
        kd_avg_nodes = np.mean(kd_nodes)
        
        # Benchmark brute force search
        bf_times = []
        for q in queries:
            t0 = time.perf_counter()
            bf.nearest_neighbor(q)
            t1 = time.perf_counter()
            bf_times.append(t1 - t0)
        
        bf_avg_time = np.mean(bf_times) * 1000  # ms
        
        speedup = bf_avg_time / kd_avg_time if kd_avg_time > 0 else float('inf')
        
        results.append({
            'n': n,
            'kd_build_ms': kd_build_time * 1000,
            'kd_search_ms': kd_avg_time,
            'bf_search_ms': bf_avg_time,
            'speedup': speedup,
            'kd_nodes_visited': kd_avg_nodes,
            'tree_depth': kdtree.get_tree_depth(),
            'theoretical_log_n': np.log2(n)
        })
        
        print(f"KD: {kd_avg_time:.4f}ms | BF: {bf_avg_time:.4f}ms | "
              f"Speedup: {speedup:.1f}x | Nodes: {kd_avg_nodes:.0f}/{n}")
    
    # Save results
    save_csv(results, "exp1_size_scaling.csv")
    print(f"\n  Results saved to {os.path.join(OUTPUT_DIR, 'exp1_size_scaling.csv')}")
    
    return results


# ============================================================================
# Experiment 2: Search Time vs Dimensionality (Fixed Size)
# ============================================================================
def experiment_2_dimension_scaling():
    """
    Compare k-d tree vs brute force as dimensionality increases.
    Fixed size = 50,000. This demonstrates the "curse of dimensionality".
    """
    print("\n" + "=" * 70)
    print("EXPERIMENT 2: Search Time vs Dimensionality (n = {:,})".format(FIXED_SIZE))
    print("  (Using fewer queries for high dimensions to avoid timeouts)")
    print("=" * 70)
    
    results = []
    
    for dim in DIMENSIONS:
        print(f"\n  Testing dim = {dim:>3} ...", end=" ", flush=True)
        
        points = generate_random_points(FIXED_SIZE, dim, seed=SEED)
        # Fewer queries for high dimensions to avoid timeouts
        num_q = 50 if dim >= 10 else NUM_QUERIES
        queries = generate_random_points(num_q, dim, seed=SEED + 1)
        
        # Build k-d tree
        kd_build_start = time.perf_counter()
        kdtree = KDTree(points)
        kd_build_time = time.perf_counter() - kd_build_start
        
        bf = BruteForceSearch(points)
        
        # Benchmark k-d tree
        kd_times = []
        kd_nodes = []
        for q in queries:
            t0 = time.perf_counter()
            result = kdtree.nearest_neighbor(q)
            t1 = time.perf_counter()
            kd_times.append(t1 - t0)
            kd_nodes.append(result.nodes_visited)
        
        kd_avg_time = np.mean(kd_times) * 1000
        kd_avg_nodes = np.mean(kd_nodes)
        
        # Benchmark brute force
        bf_times = []
        for q in queries:
            t0 = time.perf_counter()
            bf.nearest_neighbor(q)
            t1 = time.perf_counter()
            bf_times.append(t1 - t0)
        
        bf_avg_time = np.mean(bf_times) * 1000
        speedup = bf_avg_time / kd_avg_time if kd_avg_time > 0 else float('inf')
        
        # Fraction of nodes visited
        fraction_visited = kd_avg_nodes / FIXED_SIZE * 100
        
        results.append({
            'dim': dim,
            'kd_build_ms': kd_build_time * 1000,
            'kd_search_ms': kd_avg_time,
            'bf_search_ms': bf_avg_time,
            'speedup': speedup,
            'kd_nodes_visited': kd_avg_nodes,
            'fraction_visited_pct': fraction_visited,
            'tree_depth': kdtree.get_tree_depth()
        })
        
        print(f"KD: {kd_avg_time:.4f}ms | BF: {bf_avg_time:.4f}ms | "
              f"Speedup: {speedup:.1f}x | Visited: {fraction_visited:.1f}%")
    
    save_csv(results, "exp2_dimension_scaling.csv")
    print(f"\n  Results saved to {os.path.join(OUTPUT_DIR, 'exp2_dimension_scaling.csv')}")
    
    return results


# ============================================================================
# Experiment 3: Build Time vs Dataset Size
# ============================================================================
def experiment_3_build_time():
    """
    Measure k-d tree construction time vs dataset size.
    """
    print("\n" + "=" * 70)
    print("EXPERIMENT 3: Build Time vs Dataset Size (Dim = {})".format(FIXED_DIM))
    print("=" * 70)
    
    results = []
    
    for n in DATASET_SIZES:
        print(f"\n  Testing n = {n:>7,} ...", end=" ", flush=True)
        
        points = generate_random_points(n, FIXED_DIM, seed=SEED)
        
        # Multiple trials for accuracy
        build_times = []
        for trial in range(5):
            t0 = time.perf_counter()
            kdtree = KDTree(points)
            t1 = time.perf_counter()
            build_times.append(t1 - t0)
        
        avg_build = np.mean(build_times) * 1000
        theoretical = n * np.log2(n)  # O(n log n)
        
        results.append({
            'n': n,
            'build_time_ms': avg_build,
            'theoretical_n_log_n': theoretical,
            'tree_depth': kdtree.get_tree_depth(),
            'log2_n': np.log2(n)
        })
        
        print(f"Build: {avg_build:.2f}ms | Depth: {kdtree.get_tree_depth()} | "
              f"log2(n): {np.log2(n):.1f}")
    
    save_csv(results, "exp3_build_time.csv")
    print(f"\n  Results saved to {os.path.join(OUTPUT_DIR, 'exp3_build_time.csv')}")
    
    return results


# ============================================================================
# Experiment 4: k-NN Performance
# ============================================================================
def experiment_4_knn():
    """
    Compare k-NN search performance for different values of k.
    """
    print("\n" + "=" * 70)
    print("EXPERIMENT 4: k-NN Performance (n = {:,}, dim = {})".format(FIXED_SIZE, FIXED_DIM))
    print("=" * 70)
    
    k_values = [1, 3, 5, 10, 20, 50]
    
    points = generate_random_points(FIXED_SIZE, FIXED_DIM, seed=SEED)
    queries = generate_random_points(NUM_QUERIES, FIXED_DIM, seed=SEED + 1)
    
    kdtree = KDTree(points)
    bf = BruteForceSearch(points)
    
    results = []
    
    for k in k_values:
        print(f"\n  Testing k = {k:>3} ...", end=" ", flush=True)
        
        kd_times = []
        kd_nodes = []
        for q in queries:
            t0 = time.perf_counter()
            result = kdtree.k_nearest_neighbors(q, k=k)
            t1 = time.perf_counter()
            kd_times.append(t1 - t0)
            kd_nodes.append(result[0].nodes_visited if result else 0)
        
        bf_times = []
        for q in queries:
            t0 = time.perf_counter()
            bf.k_nearest_neighbors(q, k=k)
            t1 = time.perf_counter()
            bf_times.append(t1 - t0)
        
        kd_avg = np.mean(kd_times) * 1000
        bf_avg = np.mean(bf_times) * 1000
        speedup = bf_avg / kd_avg if kd_avg > 0 else float('inf')
        
        results.append({
            'k': k,
            'kd_search_ms': kd_avg,
            'bf_search_ms': bf_avg,
            'speedup': speedup,
            'kd_nodes_visited': np.mean(kd_nodes)
        })
        
        print(f"KD: {kd_avg:.4f}ms | BF: {bf_avg:.4f}ms | Speedup: {speedup:.1f}x")
    
    save_csv(results, "exp4_knn.csv")
    print(f"\n  Results saved to {os.path.join(OUTPUT_DIR, 'exp4_knn.csv')}")
    
    return results


# ============================================================================
# Experiment 5: Correctness Verification
# ============================================================================
def experiment_5_correctness():
    """
    Comprehensive correctness verification across dimensions and sizes.
    """
    print("\n" + "=" * 70)
    print("EXPERIMENT 5: Correctness Verification")
    print("=" * 70)
    
    results = []
    test_configs = [
        (100, 2), (1000, 2), (10000, 2),
        (100, 3), (1000, 3), (10000, 3),
        (100, 5), (1000, 5), (10000, 5),
        (100, 10), (1000, 10),
        (100, 20), (1000, 20),
    ]
    
    all_passed = True
    
    for n, dim in test_configs:
        points = generate_random_points(n, dim, seed=SEED)
        queries = generate_random_points(50, dim, seed=SEED + 1)
        
        kdtree = KDTree(points)
        bf = BruteForceSearch(points)
        
        correct = verify_correctness(kdtree, bf, queries)
        status = "PASS" if correct else "FAIL"
        if not correct:
            all_passed = False
        
        results.append({
            'n': n,
            'dim': dim,
            'num_queries': 50,
            'status': status
        })
        
        print(f"  n={n:>6,}, dim={dim:>3}: {status}")
    
    save_csv(results, "exp5_correctness.csv")
    print(f"\n  Overall: {'ALL PASSED ✓' if all_passed else 'SOME FAILED ✗'}")
    
    return results, all_passed


# ============================================================================
# Experiment 6: Nodes Visited Analysis
# ============================================================================
def experiment_6_nodes_visited():
    """
    Detailed analysis of nodes visited during search to show O(log n) behavior.
    """
    print("\n" + "=" * 70)
    print("EXPERIMENT 6: Nodes Visited Analysis (Dim = {})".format(FIXED_DIM))
    print("=" * 70)
    
    results = []
    
    for n in DATASET_SIZES:
        print(f"\n  Testing n = {n:>7,} ...", end=" ", flush=True)
        
        points = generate_random_points(n, FIXED_DIM, seed=SEED)
        queries = generate_random_points(NUM_QUERIES, FIXED_DIM, seed=SEED + 1)
        
        kdtree = KDTree(points)
        
        nodes_list = []
        for q in queries:
            result = kdtree.nearest_neighbor(q)
            nodes_list.append(result.nodes_visited)
        
        avg_nodes = np.mean(nodes_list)
        min_nodes = np.min(nodes_list)
        max_nodes = np.max(nodes_list)
        std_nodes = np.std(nodes_list)
        median_nodes = np.median(nodes_list)
        
        results.append({
            'n': n,
            'avg_nodes_visited': avg_nodes,
            'median_nodes_visited': median_nodes,
            'min_nodes_visited': min_nodes,
            'max_nodes_visited': max_nodes,
            'std_nodes_visited': std_nodes,
            'log2_n': np.log2(n),
            'fraction_of_n_pct': avg_nodes / n * 100,
            'tree_depth': kdtree.get_tree_depth()
        })
        
        print(f"Avg: {avg_nodes:.0f} | Med: {median_nodes:.0f} | "
              f"Min: {min_nodes} | Max: {max_nodes} | "
              f"log2(n): {np.log2(n):.1f} | Visited: {avg_nodes/n*100:.2f}%")
    
    save_csv(results, "exp6_nodes_visited.csv")
    print(f"\n  Results saved to {os.path.join(OUTPUT_DIR, 'exp6_nodes_visited.csv')}")
    
    return results


# ============================================================================
# Helper Functions
# ============================================================================
def save_csv(results, filename):
    """Save results list of dicts as CSV."""
    filepath = os.path.join(OUTPUT_DIR, filename)
    if not results:
        return
    
    keys = results[0].keys()
    with open(filepath, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(results)


# ============================================================================
# Main
# ============================================================================
def main():
    print("╔══════════════════════════════════════════════════════════════════╗")
    print("║       K-d Tree Experiments & Benchmarks                        ║")
    print("║       CSE 375 - Advanced Algorithms (Spring 2026)              ║")
    print("╚══════════════════════════════════════════════════════════════════╝")
    
    ensure_output_dir()
    
    # Run all experiments
    exp1 = experiment_1_size_scaling()
    exp2 = experiment_2_dimension_scaling()
    exp3 = experiment_3_build_time()
    exp4 = experiment_4_knn()
    exp5_results, exp5_passed = experiment_5_correctness()
    exp6 = experiment_6_nodes_visited()
    
    # Print summary table
    print("\n\n" + "=" * 70)
    print("SUMMARY OF ALL EXPERIMENTS")
    print("=" * 70)
    
    # Summary Table 1: Size Scaling
    print("\n┌─────────────────────────────────────────────────────────────────┐")
    print("│ Table 1: NN Search Time vs Dataset Size (dim=3)               │")
    print("├──────────┬───────────────┬───────────────┬─────────┬───────────┤")
    print("│    n     │ K-d Tree (ms) │ Brute Force   │ Speedup │  Nodes    │")
    print("│          │               │    (ms)       │         │  Visited  │")
    print("├──────────┼───────────────┼───────────────┼─────────┼───────────┤")
    for r in exp1:
        print(f"│ {r['n']:>8,} │ {r['kd_search_ms']:>13.4f} │ {r['bf_search_ms']:>13.4f} │ {r['speedup']:>7.1f}x │ {r['kd_nodes_visited']:>9.0f} │")
    print("└──────────┴───────────────┴───────────────┴─────────┴───────────┘")
    
    # Summary Table 2: Dimension Scaling
    print("\n┌─────────────────────────────────────────────────────────────────────┐")
    print("│ Table 2: NN Search Time vs Dimensionality (n=50,000)              │")
    print("├──────┬───────────────┬───────────────┬─────────┬──────────────────┤")
    print("│ Dim  │ K-d Tree (ms) │ Brute Force   │ Speedup │ % Nodes Visited │")
    print("│      │               │    (ms)       │         │                 │")
    print("├──────┼───────────────┼───────────────┼─────────┼──────────────────┤")
    for r in exp2:
        print(f"│ {r['dim']:>4} │ {r['kd_search_ms']:>13.4f} │ {r['bf_search_ms']:>13.4f} │ {r['speedup']:>7.1f}x │ {r['fraction_visited_pct']:>15.1f}% │")
    print("└──────┴───────────────┴───────────────┴─────────┴──────────────────┘")
    
    # Summary Table 3: Build Time
    print("\n┌─────────────────────────────────────────────────────────┐")
    print("│ Table 3: K-d Tree Build Time vs Dataset Size (dim=3)  │")
    print("├──────────┬────────────────┬───────────┬────────────────┤")
    print("│    n     │ Build Time(ms) │ Depth     │ log₂(n)        │")
    print("├──────────┼────────────────┼───────────┼────────────────┤")
    for r in exp3:
        print(f"│ {r['n']:>8,} │ {r['build_time_ms']:>14.2f} │ {r['tree_depth']:>9} │ {r['log2_n']:>14.1f} │")
    print("└──────────┴────────────────┴───────────┴────────────────┘")
    
    # Summary Table 4: k-NN
    print("\n┌───────────────────────────────────────────────────────┐")
    print("│ Table 4: k-NN Performance (n=50,000, dim=3)          │")
    print("├──────┬───────────────┬───────────────┬────────────────┤")
    print("│  k   │ K-d Tree (ms) │ Brute Force   │ Speedup        │")
    print("│      │               │    (ms)       │                │")
    print("├──────┼───────────────┼───────────────┼────────────────┤")
    for r in exp4:
        print(f"│ {r['k']:>4} │ {r['kd_search_ms']:>13.4f} │ {r['bf_search_ms']:>13.4f} │ {r['speedup']:>14.1f}x │")
    print("└──────┴───────────────┴───────────────┴────────────────┘")
    
    print(f"\n  Correctness Verification: {'ALL PASSED ✓' if exp5_passed else 'SOME FAILED ✗'}")
    
    print("\n\nAll results saved to:", OUTPUT_DIR)
    print("Run `python visualize.py` to generate graphs.")


if __name__ == "__main__":
    main()
