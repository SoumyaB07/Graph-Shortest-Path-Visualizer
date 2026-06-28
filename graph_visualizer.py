"""
Graph Shortest Path Visualizer
Author: Soumya Bhanushali
Description: BFS, DFS, and Dijkstra's algorithm with step-by-step visualization
Concepts: Graph theory, Priority Queue, Adjacency List, Shortest Path
"""

import heapq
from collections import deque, defaultdict

# ─────────────────────────────────────────────
# Graph Data Structure (Adjacency List)
# Supports both weighted and unweighted graphs
# Space Complexity: O(V + E)
# ─────────────────────────────────────────────

class Graph:
    def __init__(self, directed: bool = False):
        """
        adjacency_list[u] = [(v, weight), ...]
        """
        self.adjacency_list = defaultdict(list)
        self.directed = directed
        self.nodes = set()

    def add_edge(self, u: str, v: str, weight: int = 1):
        """
        Add edge u → v (and v → u if undirected).
        Time: O(1)
        """
        self.adjacency_list[u].append((v, weight))
        self.nodes.add(u)
        self.nodes.add(v)
        if not self.directed:
            self.adjacency_list[v].append((u, weight))

    def get_neighbors(self, node: str):
        return self.adjacency_list[node]

    def display(self):
        """Print adjacency list."""
        print("\n  Graph (Adjacency List):")
        print("  " + "─" * 40)
        for node in sorted(self.nodes):
            neighbors = self.adjacency_list[node]
            if neighbors:
                parts = [f"{v}(w={w})" for v, w in neighbors]
                print(f"  {node} → {', '.join(parts)}")
            else:
                print(f"  {node} → (no outgoing edges)")
        print()

# ─────────────────────────────────────────────
# BFS — Breadth First Search
# Use: Shortest path in UNWEIGHTED graphs
# Time: O(V + E)  |  Space: O(V)
# ─────────────────────────────────────────────

def bfs(graph: Graph, start: str, goal: str):
    """
    BFS explores level by level (queue-based).
    Guarantees shortest path in unweighted graphs.
    """
    print(f"\n  ── BFS: {start} → {goal} ──")

    if start not in graph.nodes or goal not in graph.nodes:
        print("  [!] Node not found in graph.")
        return

    visited = set()
    queue = deque()
    # Queue stores (current_node, path_so_far)
    queue.append((start, [start]))
    visited.add(start)
    step = 0

    while queue:
        current, path = queue.popleft()
        step += 1
        print(f"  Step {step:02d} | Visiting: {current:>4} | Path: {' → '.join(path)}")

        if current == goal:
            print(f"\n  ✔ Path found! Length = {len(path) - 1} edges")
            print(f"  Route: {' → '.join(path)}\n")
            return path

        for neighbor, _ in graph.get_neighbors(current):
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append((neighbor, path + [neighbor]))

    print(f"  ✘ No path from {start} to {goal}\n")
    return None

# ─────────────────────────────────────────────
# DFS — Depth First Search
# Use: Reachability, cycle detection, topological sort
# Time: O(V + E)  |  Space: O(V)
# ─────────────────────────────────────────────

def dfs(graph: Graph, start: str, goal: str):
    """
    DFS explores as deep as possible before backtracking.
    Does NOT guarantee shortest path.
    """
    print(f"\n  ── DFS: {start} → {goal} ──")

    if start not in graph.nodes or goal not in graph.nodes:
        print("  [!] Node not found in graph.")
        return

    visited = set()
    stack = [(start, [start])]
    step = 0

    while stack:
        current, path = stack.pop()
        step += 1

        if current in visited:
            continue
        visited.add(current)

        print(f"  Step {step:02d} | Visiting: {current:>4} | Path: {' → '.join(path)}")

        if current == goal:
            print(f"\n  ✔ Path found!")
            print(f"  Route: {' → '.join(path)}\n")
            return path

        for neighbor, _ in reversed(graph.get_neighbors(current)):
            if neighbor not in visited:
                stack.append((neighbor, path + [neighbor]))

    print(f"  ✘ No path from {start} to {goal}\n")
    return None

# ─────────────────────────────────────────────
# Dijkstra's Algorithm
# Use: Shortest path in WEIGHTED graphs (no negative edges)
# Time: O((V + E) log V) with Min-Heap
# Space: O(V)
# ─────────────────────────────────────────────

def dijkstra(graph: Graph, start: str, goal: str):
    """
    Uses a Min-Heap (Priority Queue) for greedy selection.
    Always picks the unvisited node with lowest total cost.
    """
    print(f"\n  ── Dijkstra's: {start} → {goal} ──")

    if start not in graph.nodes or goal not in graph.nodes:
        print("  [!] Node not found in graph.")
        return

    # dist[node] = shortest known distance from start
    dist = {node: float('inf') for node in graph.nodes}
    dist[start] = 0
    prev = {node: None for node in graph.nodes}  # for path reconstruction

    # Min-heap: (cost, node)
    heap = [(0, start)]
    visited = set()
    step = 0

    print(f"\n  {'Step':<6} {'Node':<8} {'Cost':<8} {'Relaxations'}")
    print("  " + "─" * 50)

    while heap:
        cost, current = heapq.heappop(heap)
        if current in visited:
            continue
        visited.add(current)
        step += 1

        relaxed = []
        for neighbor, weight in graph.get_neighbors(current):
            new_cost = cost + weight
            if new_cost < dist[neighbor]:
                dist[neighbor] = new_cost
                prev[neighbor] = current
                heapq.heappush(heap, (new_cost, neighbor))
                relaxed.append(f"{neighbor}(→{new_cost})")

        print(f"  {step:<6} {current:<8} {cost:<8} {', '.join(relaxed) if relaxed else '-'}")

        if current == goal:
            break

    # Reconstruct shortest path
    path = []
    node = goal
    while node is not None:
        path.append(node)
        node = prev[node]
    path.reverse()

    if dist[goal] == float('inf'):
        print(f"\n  ✘ No path from {start} to {goal}\n")
        return None

    print(f"\n  ✔ Shortest path cost: {dist[goal]}")
    print(f"  Route: {' → '.join(path)}\n")
    return path, dist[goal]

# ─────────────────────────────────────────────
# ASCII Graph Visualizer
# ─────────────────────────────────────────────

def visualize_ascii(graph: Graph, path: list = None):
    """Simple ASCII representation of edges."""
    print("  Graph Edges:")
    print("  " + "─" * 40)
    path_edges = set()
    if path:
        for i in range(len(path) - 1):
            path_edges.add((path[i], path[i+1]))
            path_edges.add((path[i+1], path[i]))

    seen = set()
    for u in sorted(graph.adjacency_list.keys()):
        for v, w in graph.adjacency_list[u]:
            edge = tuple(sorted([u, v]))
            if edge not in seen:
                seen.add(edge)
                marker = " ★" if (u, v) in path_edges or (v, u) in path_edges else ""
                print(f"  {u} ──({w})── {v}{marker}")
    print()

# ─────────────────────────────────────────────
# Interactive CLI
# ─────────────────────────────────────────────

def build_sample_graph():
    """Build a sample weighted graph for demo."""
    g = Graph()
    edges = [
        ("A", "B", 4), ("A", "C", 2),
        ("B", "C", 5), ("B", "D", 10),
        ("C", "E", 3), ("D", "F", 11),
        ("E", "D", 4), ("E", "F", 8),
        ("F", "G", 2), ("D", "G", 6),
    ]
    for u, v, w in edges:
        g.add_edge(u, v, w)
    return g

def show_menu():
    print("\n╔══════════════════════════════════════╗")
    print("║  🗺  Graph Shortest Path Visualizer  ║")
    print("╠══════════════════════════════════════╣")
    print("║  1. Show Graph                       ║")
    print("║  2. Run BFS                          ║")
    print("║  3. Run DFS                          ║")
    print("║  4. Run Dijkstra's Algorithm         ║")
    print("║  5. Add Custom Edge                  ║")
    print("║  6. Compare All Algorithms           ║")
    print("║  0. Exit                             ║")
    print("╚══════════════════════════════════════╝")

def main():
    print("\n  Loading sample graph (A–G with weights)...")
    graph = build_sample_graph()
    graph.display()
    visualize_ascii(graph)

    while True:
        show_menu()
        choice = input("\n  Enter choice: ").strip()

        if choice == "1":
            graph.display()
            visualize_ascii(graph)

        elif choice in ("2", "3", "4"):
            start = input("  Start node: ").strip().upper()
            goal  = input("  Goal node:  ").strip().upper()
            if choice == "2":
                path = bfs(graph, start, goal)
                if path: visualize_ascii(graph, path)
            elif choice == "3":
                path = dfs(graph, start, goal)
                if path: visualize_ascii(graph, path)
            elif choice == "4":
                result = dijkstra(graph, start, goal)
                if result: visualize_ascii(graph, result[0])

        elif choice == "5":
            u = input("  From node: ").strip().upper()
            v = input("  To node:   ").strip().upper()
            try:
                w = int(input("  Weight:    "))
                graph.add_edge(u, v, w)
                print(f"  ✔ Edge {u} → {v} (weight={w}) added.")
            except ValueError:
                print("  [!] Invalid weight.")

        elif choice == "6":
            start = input("  Start node: ").strip().upper()
            goal  = input("  Goal node:  ").strip().upper()
            print("\n" + "=" * 50)
            bfs(graph, start, goal)
            print("=" * 50)
            dfs(graph, start, goal)
            print("=" * 50)
            dijkstra(graph, start, goal)
            print("=" * 50)

        elif choice == "0":
            print("\n  Goodbye! Happy graphing 🗺\n")
            break
        else:
            print("  [!] Invalid option.")

if __name__ == "__main__":
    main()
