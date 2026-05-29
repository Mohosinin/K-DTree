"""
K-d Tree Implementation
========================
A k-d tree (k-dimensional tree) is a space-partitioning data structure for organizing
points in a k-dimensional space. It is useful for applications that involve
multi-dimensional search key (e.g. nearest neighbor search, range search).

Time Complexity:
    - Construction: O(n log n) on average
    - Nearest Neighbor Search: O(log n) on average, O(n) worst case
    - Range Search: O(sqrt(n) + k) where k is the number of reported points
    - Insertion: O(log n) on average

Space Complexity: O(n)

Author: CSE 375 - Advanced Algorithms (Spring 2026)
Topic: k-d Tree for Nearest Neighbor Search
"""

import numpy as np
import time
from collections import namedtuple

# ============================================================================
# Node Structure
# ============================================================================
class KDNode:
    """
    A node in the k-d tree.
    
    Attributes:
        point (np.ndarray): The k-dimensional point stored in this node.
        left (KDNode): Left child (points with coordinate < split value).
        right (KDNode): Right child (points with coordinate >= split value).
        axis (int): The dimension used for splitting at this node.
        depth (int): Depth of this node in the tree.
    """
    __slots__ = ['point', 'left', 'right', 'axis', 'depth']
    
    def __init__(self, point, left=None, right=None, axis=0, depth=0):
        self.point = point
        self.left = left
        self.right = right
        self.axis = axis
        self.depth = depth

    def __repr__(self):
        return f"KDNode(point={self.point}, axis={self.axis}, depth={self.depth})"


# ============================================================================
# Search Result
# ============================================================================
SearchResult = namedtuple('SearchResult', ['point', 'distance', 'nodes_visited'])


# ============================================================================
# K-d Tree Class
# ============================================================================
class KDTree:
    """
    K-d Tree for efficient nearest neighbor search in k-dimensional space.
    
    Algorithm Overview:
    ------------------
    1. BUILD: Recursively partition the dataset by cycling through dimensions.
       At each level, choose the median point along the current dimension as the
       splitting plane. This ensures a balanced tree.
    
    2. NEAREST NEIGHBOR SEARCH: Start at the root and recurse down the tree
       as if inserting the query point. On the way back up, check if the other
       side of the splitting plane could contain closer points (using the
       splitting plane distance as a lower bound). This pruning is what makes
       the search efficient.
    
    3. RANGE SEARCH: Similar to nearest neighbor, but collect all points within
       a given radius from the query point. Prune subtrees whose bounding
       regions don't intersect the search sphere.
    
    Mathematical Formulation:
    -------------------------
    Distance metric (Euclidean):
        d(p, q) = sqrt(sum_{i=1}^{k} (p_i - q_i)^2)
    
    Splitting criterion at depth d:
        axis = d mod k
        Split value = median of points along axis
    
    Pruning condition for nearest neighbor:
        |q[axis] - node.point[axis]| < current_best_distance
        If false, the other subtree cannot contain a closer point.
    """
    
    def __init__(self, points=None):
        """
        Initialize the k-d tree.
        
        Args:
            points (np.ndarray): Array of shape (n, k) where n is the number of
                                 points and k is the dimensionality.
        """
        self.root = None
        self.k = 0  # dimensionality
        self.size = 0
        self.build_time = 0.0
        self._nodes_visited = 0  # counter for search operations
        
        if points is not None:
            self.build(points)
    
    def build(self, points):
        """
        Build the k-d tree from a set of points.
        
        Algorithm (Recursive Median Split):
        1. If the point set is empty, return None.
        2. Select the axis = depth mod k.
        3. Sort points along the selected axis.
        4. Choose the median point as the root.
        5. Recursively build left subtree with points before the median.
        6. Recursively build right subtree with points after the median.
        
        Time Complexity: O(n log^2 n) with sorting, O(n log n) with median-of-medians.
        
        Args:
            points (np.ndarray): Array of shape (n, k).
        """
        points = np.array(points, dtype=np.float64)
        self.k = points.shape[1]
        self.size = points.shape[0]
        
        start_time = time.perf_counter()
        self.root = self._build_recursive(points, depth=0)
        self.build_time = time.perf_counter() - start_time
    
    def _build_recursive(self, points, depth):
        """
        Recursively build the k-d tree.
        
        Args:
            points (np.ndarray): Subset of points.
            depth (int): Current depth in the tree.
        
        Returns:
            KDNode: Root of the subtree.
        """
        n = len(points)
        if n == 0:
            return None
        
        # Select axis based on depth (cycle through dimensions)
        axis = depth % self.k
        
        # Sort points along the current axis and find median
        sorted_indices = np.argsort(points[:, axis])
        median_idx = n // 2
        
        # Create node with median point
        median_point = points[sorted_indices[median_idx]]
        
        # Recursively build left and right subtrees
        node = KDNode(
            point=median_point,
            left=self._build_recursive(points[sorted_indices[:median_idx]], depth + 1),
            right=self._build_recursive(points[sorted_indices[median_idx + 1:]], depth + 1),
            axis=axis,
            depth=depth
        )
        
        return node
    
    def nearest_neighbor(self, query):
        """
        Find the nearest neighbor to the query point.
        
        Algorithm:
        1. Recursively traverse the tree, going to the side that contains the query.
        2. On the way back up, check if the distance to the splitting plane is less
           than the current best distance. If so, search the other subtree too.
        3. This pruning step is what gives O(log n) average performance.
        
        Pruning Condition:
            Let d_split = |query[axis] - node.point[axis]|
            If d_split >= best_distance, we can prune the other subtree because
            no point in it can be closer than our current best.
        
        Args:
            query (np.ndarray): The query point of dimension k.
        
        Returns:
            SearchResult: Named tuple with (point, distance, nodes_visited).
        """
        query = np.array(query, dtype=np.float64)
        self._nodes_visited = 0
        best = [None, float('inf')]  # [best_point, best_distance]
        
        self._nn_recursive(self.root, query, best)
        
        return SearchResult(
            point=best[0],
            distance=best[1],
            nodes_visited=self._nodes_visited
        )
    
    def _nn_recursive(self, node, query, best):
        """
        Recursive nearest neighbor search.
        
        Args:
            node (KDNode): Current node.
            query (np.ndarray): Query point.
            best (list): [best_point, best_distance] - mutable for updates.
        """
        if node is None:
            return
        
        self._nodes_visited += 1
        
        # Calculate distance from query to current node
        dist = np.sqrt(np.sum((node.point - query) ** 2))
        
        # Update best if current node is closer
        if dist < best[1]:
            best[0] = node.point.copy()
            best[1] = dist
        
        # Determine which side of the splitting plane the query falls on
        axis = node.axis
        diff = query[axis] - node.point[axis]
        
        # Recurse into the side that contains the query first
        if diff <= 0:
            near_subtree = node.left
            far_subtree = node.right
        else:
            near_subtree = node.right
            far_subtree = node.left
        
        # Search the near side
        self._nn_recursive(near_subtree, query, best)
        
        # Check if we need to search the far side
        # Pruning: if the splitting plane distance >= best distance, skip far side
        if abs(diff) < best[1]:
            self._nn_recursive(far_subtree, query, best)
    
    def k_nearest_neighbors(self, query, k=5):
        """
        Find the k nearest neighbors to the query point.
        
        Uses a max-heap (implemented as sorted list) to maintain the k closest
        points found so far.
        
        Args:
            query (np.ndarray): The query point.
            k (int): Number of nearest neighbors to find.
        
        Returns:
            list[SearchResult]: List of k nearest neighbors, sorted by distance.
        """
        import heapq
        
        query = np.array(query, dtype=np.float64)
        self._nodes_visited = 0
        # Use negative distances for max-heap behavior
        heap = []  # list of (-distance, point)
        
        self._knn_recursive(self.root, query, k, heap)
        
        # Sort results by distance (ascending)
        results = []
        for neg_dist, point in sorted(heap, key=lambda x: -x[0], reverse=True):
            results.append(SearchResult(
                point=point,
                distance=-neg_dist,
                nodes_visited=self._nodes_visited
            ))
        
        return results
    
    def _knn_recursive(self, node, query, k, heap):
        """Recursive k-NN search using a max-heap."""
        import heapq
        
        if node is None:
            return
        
        self._nodes_visited += 1
        
        dist = np.sqrt(np.sum((node.point - query) ** 2))
        
        if len(heap) < k:
            heapq.heappush(heap, (-dist, node.point.copy()))
        elif dist < -heap[0][0]:
            heapq.heapreplace(heap, (-dist, node.point.copy()))
        
        axis = node.axis
        diff = query[axis] - node.point[axis]
        
        if diff <= 0:
            near_subtree = node.left
            far_subtree = node.right
        else:
            near_subtree = node.right
            far_subtree = node.left
        
        self._knn_recursive(near_subtree, query, k, heap)
        
        # Pruning condition for k-NN
        worst_dist = -heap[0][0] if len(heap) == k else float('inf')
        if abs(diff) < worst_dist:
            self._knn_recursive(far_subtree, query, k, heap)
    
    def range_search(self, query, radius):
        """
        Find all points within a given radius from the query point.
        
        Algorithm:
        1. Traverse the tree recursively.
        2. At each node, check if the point is within the radius.
        3. Prune subtrees whose splitting plane distance exceeds the radius.
        
        Args:
            query (np.ndarray): Center of the search sphere.
            radius (float): Search radius.
        
        Returns:
            list[SearchResult]: All points within the radius.
        """
        query = np.array(query, dtype=np.float64)
        self._nodes_visited = 0
        results = []
        
        self._range_recursive(self.root, query, radius, results)
        
        return results
    
    def _range_recursive(self, node, query, radius, results):
        """Recursive range search."""
        if node is None:
            return
        
        self._nodes_visited += 1
        
        dist = np.sqrt(np.sum((node.point - query) ** 2))
        
        if dist <= radius:
            results.append(SearchResult(
                point=node.point.copy(),
                distance=dist,
                nodes_visited=self._nodes_visited
            ))
        
        axis = node.axis
        diff = query[axis] - node.point[axis]
        
        # Always check the near side
        if diff <= 0:
            near_subtree = node.left
            far_subtree = node.right
        else:
            near_subtree = node.right
            far_subtree = node.left
        
        self._range_recursive(near_subtree, query, radius, results)
        
        # Prune: only check far side if splitting plane is within radius
        if abs(diff) <= radius:
            self._range_recursive(far_subtree, query, radius, results)
    
    def get_tree_depth(self):
        """Calculate the maximum depth of the tree."""
        return self._max_depth(self.root)
    
    def _max_depth(self, node):
        if node is None:
            return 0
        return 1 + max(self._max_depth(node.left), self._max_depth(node.right))
    
    def get_all_nodes(self):
        """Get all nodes for visualization purposes."""
        nodes = []
        self._collect_nodes(self.root, nodes)
        return nodes
    
    def _collect_nodes(self, node, nodes):
        if node is None:
            return
        nodes.append(node)
        self._collect_nodes(node.left, nodes)
        self._collect_nodes(node.right, nodes)


# ============================================================================
# Brute Force Search (for comparison)
# ============================================================================
class BruteForceSearch:
    """
    Brute-force nearest neighbor search for comparison with k-d tree.
    
    Time Complexity: O(n * k) per query (checks every point).
    Space Complexity: O(n * k) for storing points.
    """
    
    def __init__(self, points):
        self.points = np.array(points, dtype=np.float64)
        self.build_time = 0.0  # No build time for brute force
    
    def nearest_neighbor(self, query):
        """Find nearest neighbor by checking all points."""
        query = np.array(query, dtype=np.float64)
        
        distances = np.sqrt(np.sum((self.points - query) ** 2, axis=1))
        min_idx = np.argmin(distances)
        
        return SearchResult(
            point=self.points[min_idx].copy(),
            distance=distances[min_idx],
            nodes_visited=len(self.points)
        )
    
    def k_nearest_neighbors(self, query, k=5):
        """Find k nearest neighbors by checking all points."""
        query = np.array(query, dtype=np.float64)
        
        distances = np.sqrt(np.sum((self.points - query) ** 2, axis=1))
        indices = np.argsort(distances)[:k]
        
        results = []
        for idx in indices:
            results.append(SearchResult(
                point=self.points[idx].copy(),
                distance=distances[idx],
                nodes_visited=len(self.points)
            ))
        
        return results
    
    def range_search(self, query, radius):
        """Find all points within radius by checking all points."""
        query = np.array(query, dtype=np.float64)
        
        distances = np.sqrt(np.sum((self.points - query) ** 2, axis=1))
        mask = distances <= radius
        
        results = []
        for idx in np.where(mask)[0]:
            results.append(SearchResult(
                point=self.points[idx].copy(),
                distance=distances[idx],
                nodes_visited=len(self.points)
            ))
        
        return results


# ============================================================================
# Utility Functions
# ============================================================================
def generate_random_points(n, k, seed=42):
    """
    Generate n random points in k-dimensional space.
    
    Args:
        n (int): Number of points.
        k (int): Number of dimensions.
        seed (int): Random seed for reproducibility.
    
    Returns:
        np.ndarray: Array of shape (n, k) with values in [0, 100].
    """
    rng = np.random.RandomState(seed)
    return rng.uniform(0, 100, size=(n, k))


def verify_correctness(kdtree, brute_force, query_points):
    """
    Verify that k-d tree returns the same results as brute force.
    
    Args:
        kdtree (KDTree): The k-d tree.
        brute_force (BruteForceSearch): The brute force searcher.
        query_points (np.ndarray): Query points to test.
    
    Returns:
        bool: True if all results match.
    """
    all_correct = True
    for query in query_points:
        kd_result = kdtree.nearest_neighbor(query)
        bf_result = brute_force.nearest_neighbor(query)
        
        if not np.isclose(kd_result.distance, bf_result.distance, atol=1e-10):
            print(f"MISMATCH for query {query}:")
            print(f"  k-d tree: dist={kd_result.distance}, point={kd_result.point}")
            print(f"  Brute force: dist={bf_result.distance}, point={bf_result.point}")
            all_correct = False
    
    return all_correct


if __name__ == "__main__":
    # Quick demo
    print("=" * 60)
    print("K-d Tree - Quick Demo")
    print("=" * 60)
    
    # Create sample 2D points
    points = np.array([
        [2, 3], [5, 4], [9, 6], [4, 7], [8, 1], [7, 2],
        [1, 8], [3, 6], [6, 5], [0, 9]
    ], dtype=np.float64)
    
    # Build k-d tree
    tree = KDTree(points)
    print(f"\nBuilt k-d tree with {tree.size} points in {tree.k}D space")
    print(f"Build time: {tree.build_time * 1000:.3f} ms")
    print(f"Tree depth: {tree.get_tree_depth()}")
    
    # Nearest neighbor search
    query = np.array([5, 5], dtype=np.float64)
    result = tree.nearest_neighbor(query)
    print(f"\nNearest neighbor to {query}:")
    print(f"  Point: {result.point}")
    print(f"  Distance: {result.distance:.4f}")
    print(f"  Nodes visited: {result.nodes_visited}/{tree.size}")
    
    # k-NN search
    knn_results = tree.k_nearest_neighbors(query, k=3)
    print(f"\n3 Nearest neighbors to {query}:")
    for i, r in enumerate(knn_results):
        print(f"  {i+1}. Point: {r.point}, Distance: {r.distance:.4f}")
    
    # Range search
    range_results = tree.range_search(query, radius=3.0)
    print(f"\nPoints within radius 3.0 of {query}:")
    for r in range_results:
        print(f"  Point: {r.point}, Distance: {r.distance:.4f}")
    
    # Verify correctness
    bf = BruteForceSearch(points)
    test_queries = generate_random_points(100, 2, seed=99)
    correct = verify_correctness(tree, bf, test_queries)
    print(f"\nCorrectness verification: {'PASSED ✓' if correct else 'FAILED ✗'}")
