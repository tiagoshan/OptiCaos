"""
Ant Colony Optimisation — visit order for pickups and deliveries.

Each call to optimize_route() runs `n_iterations` of `n_ants` ants.
Ants choose which waypoint to visit next using:

    p(i→j) = τ(i,j)^α · η(i,j)^β  /  Σ_k τ(i,k)^α · η(i,k)^β

where τ = pheromone, η = 1/distance (heuristic).
After each iteration pheromones evaporate and are reinforced:

    τ ← (1-ρ)·τ + Σ_k  Q / L_k
"""

import numpy as np
from typing import Dict, List, Optional, Tuple

from city import CityGraph


class ACORouter:
    def __init__(
        self,
        city: CityGraph,
        n_ants: int = 20,
        n_iterations: int = 35,
        alpha: float = 1.0,    # pheromone weight
        beta: float = 2.5,     # heuristic weight
        rho: float = 0.15,     # evaporation rate
        Q: float = 100.0,      # pheromone deposit constant
        seed: int = 0,
    ):
        self.city = city
        self.n_ants = n_ants
        self.n_iterations = n_iterations
        self.alpha = alpha
        self.beta = beta
        self.rho = rho
        self.Q = Q
        self.rng = np.random.default_rng(seed)

        n = city.n_nodes
        self.pheromones: np.ndarray = np.full((n, n), 0.1, dtype=float)
        self.convergence: List[float] = []   # best cost per iteration

    # ------------------------------------------------------------------ public

    def optimize_route(
        self, start: int, jobs: List[Tuple[Optional[int], int]]
    ) -> Tuple[List[int], float]:
        """
        Decide the visit order for a set of jobs, starting at `start`.

        Each job is (origin, destination). `origin` is None when the parcel is
        already on board. A destination can only be visited after its origin.
        Returns (stops_in_visit_order, total_travel_cost).
        """
        if not jobs:
            return [], 0.0

        nodes = {start} | {n for job in jobs for n in job if n is not None}
        cost_of: Dict[Tuple[int, int], float] = {
            (u, v): self.city.shortest_path(u, v)[1]
            for u in nodes for v in nodes
        }

        best_stops: List[int] = []
        best_cost = float("inf")

        for _iter in range(self.n_iterations):
            solutions: List[Tuple[List[int], float]] = []

            for _ in range(self.n_ants):
                # (node, job index, is_pickup) that can be visited next
                ready = [
                    (o, i, True) if o is not None else (d, i, False)
                    for i, (o, d) in enumerate(jobs)
                ]
                current, cost, stops = start, 0.0, []

                while ready:
                    weights = np.array([
                        self.pheromones[current][node] ** self.alpha
                        * (1.0 / max(cost_of[(current, node)], 0.1)) ** self.beta
                        for node, _, _ in ready
                    ])
                    idx = int(self.rng.choice(len(ready), p=weights / weights.sum()))
                    node, job, is_pickup = ready.pop(idx)
                    if is_pickup:
                        ready.append((jobs[job][1], job, False))
                    cost += cost_of[(current, node)]
                    stops.append(node)
                    current = node

                solutions.append((stops, cost))
                if cost < best_cost:
                    best_cost, best_stops = cost, stops

            # --- pheromone update ---
            self.pheromones *= (1.0 - self.rho)
            for stops, c in solutions:
                deposit = self.Q / max(c, 0.1)
                prev = start
                for node in stops:
                    self.pheromones[prev][node] += deposit
                    self.pheromones[node][prev] += deposit
                    prev = node
            self.pheromones = np.clip(self.pheromones, 0.01, 200.0)

            self.convergence.append(best_cost)

        return best_stops, best_cost

    # ------------------------------------------------------------------ viz helper

    def top_pheromone_edges(self, top_n: int = 20) -> List[Tuple[int, int, float]]:
        """Return the top-N edges by pheromone intensity (for golden overlay)."""
        result = [
            (u, v, float(self.pheromones[u][v]))
            for u, v in self.city.G.edges()
        ]
        result.sort(key=lambda x: -x[2])
        return result[:top_n]
