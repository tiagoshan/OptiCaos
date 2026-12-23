"""
Stochastic simulation engine.

Order arrivals   → Poisson(λ)  each time step
Traffic changes  → Markov chain (see city.py)
Accidents        → Bernoulli(p=0.04) each step  →  re-route all deliverers
Routing          → a strategy (ACO or nearest neighbour) picks the stop order,
                   Dijkstra the streets between stops
Re-routing       → on assignment, accident, or if traffic slows the route by 25%+
Assignment       → greedy nearest-deliverer heuristic
Movement         → each step covers TRAVEL_PER_STEP; slower streets take longer
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from city import CityGraph

REPLAN_THRESHOLD = 1.25   # re-route when the planned route gets 25% slower
TRAVEL_PER_STEP  = 1.5    # travel-time units a deliverer covers in one step


# ──────────────────────────────────────────────────────────────────────────────
# Data classes
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class Order:
    id:           int
    origin:       int
    destination:  int
    created_at:   float
    deadline:     float
    assigned_to:  int   = -1
    picked_up:    bool  = False
    delivered:    bool  = False
    pickup_time:  float = -1.0
    delivery_time: float = -1.0


@dataclass
class Deliverer:
    id:              int
    position:        int
    route:           List[int] = field(default_factory=list)
    assigned_orders: List[int] = field(default_factory=list)
    deliveries_done: int   = 0
    time_moving:     float = 0.0
    progress:        float = 0.0   # fraction of the street route[0] → route[1]
    planned_time:    float = 0.0   # expected time of `route` when planned


@dataclass
class SimEvent:
    time:     float
    etype:    str
    msg:      str
    severity: str = "info"   # info | warning | critical


# ──────────────────────────────────────────────────────────────────────────────
# Engine
# ──────────────────────────────────────────────────────────────────────────────

class SimEngine:
    def __init__(
        self,
        city: CityGraph,
        n_deliverers: int  = 4,
        lambda_orders: float = 0.3,
        accident_prob: float = 0.04,
        seed: int = 99,
        capacity: int = 3,   # orders a deliverer can hold at once
    ):
        self.city          = city
        self.capacity      = capacity
        self.lambda_orders = lambda_orders
        self.accident_prob = accident_prob
        self.rng           = np.random.default_rng(seed)
        self.dt            = 1.0
        self.dt_travel     = TRAVEL_PER_STEP

        self.time: float = 0.0
        self._order_id   = 0

        self.orders:    Dict[int, Order] = {}
        self.pending:   List[int] = []   # unassigned
        self.active:    List[int] = []   # assigned, in transit
        self.completed: List[int] = []

        self.events: List[SimEvent] = []

        # ── statistics ──
        self.total_delivered  = 0
        self.on_time          = 0
        self.delivery_times:  List[float] = []
        self.accidents_count  = 0
        self.recalculations   = 0
        self.orders_per_step: List[int]   = []

        # ── deliverers ──
        starts = self.rng.choice(city.n_nodes, size=n_deliverers, replace=False)
        self.deliverers: Dict[int, Deliverer] = {
            i: Deliverer(id=i, position=int(starts[i]))
            for i in range(n_deliverers)
        }

    # ──────────────────────────────────────────── private helpers

    def _log(self, etype: str, msg: str, severity: str = "info") -> None:
        self.events.append(SimEvent(self.time, etype, msg, severity))
        if len(self.events) > 120:
            self.events = self.events[-120:]

    def _new_order(self) -> Order:
        n    = self.city.n_nodes
        orig = int(self.rng.integers(n))
        dest = int(self.rng.integers(n))
        while dest == orig:
            dest = int(self.rng.integers(n))
        o = Order(
            id          = self._order_id,
            origin      = orig,
            destination = dest,
            created_at  = self.time,
            deadline    = self.time + 15.0 + float(self.rng.exponential(8.0)),
        )
        self._order_id += 1
        return o

    def _route_time(self, route: List[int]) -> float:
        return sum(self.city.travel_time(u, v) for u, v in zip(route, route[1:]))

    def _recalc(self, did: int, optimizer) -> None:
        """The optimizer decides the stop order; Dijkstra joins consecutive stops."""
        d = self.deliverers[did]

        # A deliverer halfway along a street must finish it before turning.
        prefix = [d.position] if d.progress > 0 else []
        start = d.route[1] if d.progress > 0 else d.position

        jobs = []
        for oid in d.assigned_orders:
            o = self.orders[oid]
            jobs.append((None if o.picked_up else o.origin, o.destination))

        stops, _ = optimizer.optimize_route(start, jobs)

        route = [start]
        for stop in stops:
            segment, _ = self.city.shortest_path(route[-1], stop)
            route.extend(segment[1:])

        d.route = prefix + route
        d.planned_time = self._route_time(d.route)
        if jobs:
            self.recalculations += 1

    def _serve_stop(self, d: Deliverer) -> None:
        """Pick up and deliver whatever belongs to the node the deliverer is on."""
        for oid in list(d.assigned_orders):
            o = self.orders[oid]

            if not o.picked_up and d.position == o.origin:
                o.picked_up   = True
                o.pickup_time = self.time
                self._log("RECOGIDA", f"R{d.id} recogió pedido #{oid}")

            elif o.picked_up and d.position == o.destination:
                o.delivered     = True
                o.delivery_time = self.time
                d.assigned_orders.remove(oid)
                self.active.remove(oid)
                self.completed.append(oid)
                d.deliveries_done += 1

                elapsed = o.delivery_time - o.created_at
                self.total_delivered += 1
                self.delivery_times.append(elapsed)
                if o.delivery_time <= o.deadline:
                    self.on_time += 1
                    self._log("ENTREGA ✓", f"#{oid} en {elapsed:.1f}u (a tiempo)")
                else:
                    self._log("ENTREGA ✗", f"#{oid} en {elapsed:.1f}u (tarde)", "warning")

    def _move(self, d: Deliverer) -> None:
        """Advance up to `dt` time units; congested streets use more of them."""
        budget = self.dt_travel
        while budget > 1e-9 and len(d.route) >= 2:
            edge_time = self.city.travel_time(d.route[0], d.route[1])
            needed = (1.0 - d.progress) * edge_time
            if budget < needed:
                d.progress += budget / edge_time
                d.time_moving += budget / self.dt_travel
                return
            budget -= needed
            d.time_moving += needed / self.dt_travel
            d.progress = 0.0
            d.planned_time = max(d.planned_time - edge_time, 0.0)
            d.route = d.route[1:]
            d.position = d.route[0]
            self._serve_stop(d)

    def _assign_pending(self, optimizer) -> None:
        for oid in list(self.pending):
            o = self.orders[oid]
            best_d, best_score = -1, float("inf")

            for did, d in self.deliverers.items():
                if len(d.assigned_orders) >= self.capacity:
                    continue
                _, dist = self.city.shortest_path(d.position, o.origin)
                score   = dist + len(d.assigned_orders) * 4.0
                if score < best_score:
                    best_score = score
                    best_d     = did

            if best_d >= 0:
                o.assigned_to = best_d
                self.deliverers[best_d].assigned_orders.append(oid)
                self.pending.remove(oid)
                self.active.append(oid)
                if self.deliverers[best_d].progress == 0:
                    self._serve_stop(self.deliverers[best_d])
                self._recalc(best_d, optimizer)
                self._log("ASIGNACIÓN", f"Pedido #{oid} → Repartidor {best_d}")

    # ──────────────────────────────────────────── public API

    def step(self, optimizer, force_accident: bool = False) -> None:
        """Advance simulation one time step."""
        self.time += self.dt

        # 1. Traffic / accidents
        self.city.update_traffic()
        if force_accident or self.rng.random() < self.accident_prob:
            edge = self.city.trigger_accident()
            self.accidents_count += 1
            self._log("ACCIDENTE", f"¡Colisión en arista {edge}! Recalculando rutas…", "critical")
            for did in self.deliverers:
                self._recalc(did, optimizer)
        else:
            for did, d in self.deliverers.items():
                if len(d.route) >= 2 and self._route_time(d.route) > d.planned_time * REPLAN_THRESHOLD:
                    self._recalc(did, optimizer)
                    # Compare against the new plan from now on
                    d.planned_time = self._route_time(d.route)

        # 2. New orders — Poisson arrival
        n_new = int(self.rng.poisson(self.lambda_orders))
        self.orders_per_step.append(n_new)
        for _ in range(n_new):
            o = self._new_order()
            self.orders[o.id] = o
            self.pending.append(o.id)
            self._log("PEDIDO", f"#{o.id}: nodo {o.origin} → {o.destination}")

        # 3. Assign unassigned orders
        self._assign_pending(optimizer)

        # 4. Move deliverers
        for d in self.deliverers.values():
            self._move(d)
