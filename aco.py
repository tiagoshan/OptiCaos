"""
Route strategies: the order in which a deliverer visits pickups and drop-offs.

`NearestRouter` is the baseline: always go to the closest stop available.

`ACORouter` is an Ant Colony Optimisation. By default it looks for the order
with the earliest deliveries (sum of the times at which each customer is
served), not the shortest drive. Ants build complete visit orders,
choosing the next stop with

    p(i→j) ∝ τ(i,j)^α · (1 / time(i,j))^β

After each iteration the pheromone τ evaporates and every ant reinforces the
legs it used, more strongly the better its route was (plus an extra deposit
for the best route found so far).

Both strategies keep `streets`: how much the chosen routes have recently used
each street, which the interface draws as the pheromone layer.
"""

import numpy as np
from typing import Dict, List, Optional, Tuple

from city import CityGraph

Job = Tuple[Optional[int], int]   # (origin or None if on board, destination)


class Router:
    name = ""

    def __init__(self, city: CityGraph):
        self.city = city
        self.streets: Dict[Tuple[int, int], float] = {}
        self.convergence: List[float] = []   # best score per iteration (see ACORouter)

    def optimize_route(self, start: int, jobs: List[Job]) -> Tuple[List[int], float]:
        """
        Decide the visit order for a set of jobs, starting at `start`.
        A destination can only be visited after its origin.
        Returns (stops_in_visit_order, total_travel_time).
        """
        if not jobs:
            return [], 0.0

        # Stop k < n is the pickup of job k; stop n + k is its drop-off.
        n = len(jobs)
        nodes = [start if o is None else o for o, _ in jobs] + [d for _, d in jobs]
        times = {u: self.city.times_from(u) for u in {start, *nodes}}
        points = [start] + nodes           # row/column 0 is the starting point
        cost = np.array([[times[u][v] for v in points] for u in points], dtype=float)
        ready = [k if jobs[k][0] is not None else n + k for k in range(n)]

        order = self._solve(cost, ready, n)
        stops = [nodes[k] for k in order]
        total = sum(float(cost[a, b]) for a, b in
                    zip([0] + [k + 1 for k in order], [k + 1 for k in order]))
        self._mark_streets(start, stops)
        return stops, total

    def _solve(self, cost, ready, n) -> List[int]:
        """Visit order, as stop indices."""
        raise NotImplementedError

    def _mark_streets(self, start: int, stops: List[int]) -> None:
        self.streets = {e: v * 0.95 for e, v in self.streets.items() if v > 0.05}
        for a, b in zip([start] + stops, stops):
            path, _ = self.city.shortest_path(a, b)
            for u, v in zip(path, path[1:]):
                key = self.city._key(u, v)
                self.streets[key] = self.streets.get(key, 0.0) + 1.0

    def top_pheromone_edges(self, top_n: int = 20) -> List[Tuple[int, int, float]]:
        """The top-N streets by recent use."""
        ranked = sorted(self.streets.items(), key=lambda item: -item[1])
        return [(u, v, w) for (u, v), w in ranked[:top_n]]


class NearestRouter(Router):
    name = "Vecino más cercano"

    def _solve(self, cost, ready, n):
        ready, current, order = list(ready), 0, []
        while ready:
            stop = min(ready, key=lambda k: cost[current, k + 1])
            ready.remove(stop)
            if stop < n:
                ready.append(n + stop)
            current = stop + 1
            order.append(stop)
        return order


class ACORouter(Router):
    name = "Colonia de hormigas"

    def __init__(
        self,
        city: CityGraph,
        n_ants: int = 20,
        n_iterations: int = 30,
        alpha: float = 1.0,    # pheromone weight
        beta: float = 2.5,     # heuristic weight
        rho: float = 0.15,     # evaporation rate
        elite: float = 3.0,    # extra deposit for the best route so far
        seed: int = 0,
        goal: str = "delivery",   # "delivery": deliver sooner · "route": drive less
    ):
        super().__init__(city)
        self.goal = goal
        self.n_ants = n_ants
        self.n_iterations = n_iterations
        self.alpha = alpha
        self.beta = beta
        self.rho = rho
        self.elite = elite
        self.rng = np.random.default_rng(seed)

    def _solve(self, cost, ready, n):
        eta = (1.0 / np.maximum(cost, 0.1)) ** self.beta
        tau = np.ones_like(cost)
        best_order: List[int] = []
        best = float("inf")
        history: List[float] = []

        by_delivery = self.goal == "delivery"
        for _ in range(self.n_iterations):
            attraction = (tau ** self.alpha * eta).tolist()
            legs = cost.tolist()
            draws = self.rng.random((self.n_ants, 2 * n))
            solutions = []
            for ant in range(self.n_ants):
                todo, current, total, order = list(ready), 0, 0.0, []
                clock = 0.0
                while todo:
                    row = attraction[current]
                    weights = [row[k + 1] for k in todo]
                    pick = draws[ant, len(order)] * sum(weights)
                    for i, weight in enumerate(weights):
                        pick -= weight
                        if pick <= 0:
                            break
                    stop = todo.pop(i)
                    if stop < n:
                        todo.append(n + stop)
                    clock += legs[current][stop + 1]
                    if not by_delivery:
                        total = clock
                    elif stop >= n:          # a drop-off: the customer waited `clock`
                        total += clock
                    current = stop + 1
                    order.append(stop)
                solutions.append((order, total))
                if total < best:
                    best_order, best = order, total

            tau *= 1.0 - self.rho
            for order, total, weight in (
                [(o, t, 1.0) for o, t in solutions] + [(best_order, best, self.elite)]
            ):
                prev = 0
                for stop in order:
                    tau[prev, stop + 1] += weight * best / max(total, 0.1)
                    prev = stop + 1
            tau = np.clip(tau, 0.01, 200.0)
            history.append(float(best))

        if n >= 3:   # with one or two orders there is nothing to converge
            self.convergence = history
        return best_order


STRATEGIES = {"aco": ACORouter, "nearest": NearestRouter}
