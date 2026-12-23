import numpy as np
import pytest

from aco import ACORouter, NearestRouter
from city import BLOCKED, FREE, CityGraph
from simulation import Order, SimEngine


def make(seed=42, lambda_orders=0.3, accident_prob=0.04):
    city = CityGraph(grid_size=7, seed=seed)
    optimizer = ACORouter(city, n_ants=10, n_iterations=10, seed=seed + 2)
    sim = SimEngine(city, n_deliverers=4, lambda_orders=lambda_orders,
                    accident_prob=accident_prob, seed=seed + 1)
    return city, optimizer, sim


def run(sim, optimizer, steps):
    for _ in range(steps):
        sim.step(optimizer)


def test_order_at_the_deliverer_position_is_picked_up():
    city, optimizer, sim = make(lambda_orders=0, accident_prob=0)
    start = sim.deliverers[0].position
    sim.orders[0] = Order(0, start, (start + 10) % city.n_nodes, 0, 99)
    sim.pending = [0]
    run(sim, optimizer, 100)
    assert sim.orders[0].delivered


def test_every_order_is_delivered_once_demand_stops():
    _, optimizer, sim = make()
    run(sim, optimizer, 200)
    sim.lambda_orders = 0
    run(sim, optimizer, 300)
    assert sim.total_delivered == len(sim.orders)


def test_same_seed_gives_the_same_result():
    results = []
    for noise in (1, 2):
        np.random.seed(noise)          # global randomness must not matter
        _, optimizer, sim = make()
        run(sim, optimizer, 150)
        results.append((sim.delivery_times, sorted(optimizer.streets.items())))
    assert results[0] == results[1]


@pytest.mark.parametrize("seed", range(5))
def test_aco_never_delivers_before_picking_up(seed):
    city = CityGraph(seed=seed)
    jobs = [(3, 40), (25, 1), (None, 30)]
    stops, cost = ACORouter(city, n_ants=10, n_iterations=10, seed=seed).optimize_route(0, jobs)
    assert sorted(stops) == [1, 3, 25, 30, 40]
    assert stops.index(3) < stops.index(40)
    assert stops.index(25) < stops.index(1)
    assert cost > 0


def test_the_route_follows_the_order_chosen_by_the_optimizer():
    _, _, sim = make(lambda_orders=0)

    class Reversed:
        def optimize_route(self, start, jobs):
            return [d for _, d in reversed(jobs)], 0.0

    d = sim.deliverers[0]
    targets = [n for n in (8, 40, 20) if n != d.position][:2]
    for oid, node in enumerate(targets):
        sim.orders[oid] = Order(oid, 0, node, 0, 99, picked_up=True)
    d.assigned_orders = [0, 1]
    sim._recalc(0, Reversed())
    assert d.route.index(targets[1]) <= d.route.index(targets[0])
    assert d.route[-1] == targets[0]


def test_blocked_streets_are_slower():
    reached = {}
    for state in (FREE, BLOCKED):
        city, _, sim = make()
        for edge in city.traffic:
            city.traffic[edge] = state
        d = sim.deliverers[0]
        d.position = 0
        d.route = [0, 1, 2, 3, 4, 5, 6]
        for _ in range(3):
            sim._move(d)
        reached[state] = d.position + d.progress
    assert reached[BLOCKED] < reached[FREE]


@pytest.mark.parametrize("router", [ACORouter, NearestRouter])
@pytest.mark.parametrize("seed", range(3))
def test_every_strategy_visits_all_stops_in_a_valid_order(router, seed):
    city = CityGraph(seed=seed)
    jobs = [(k, 48 - k) for k in range(1, 9)]
    stops, cost = router(city).optimize_route(0, jobs)
    assert sorted(stops) == sorted(n for job in jobs for n in job)
    assert all(stops.index(o) < stops.index(d) for o, d in jobs)
    legs = zip([0] + stops, stops)
    assert cost == pytest.approx(sum(city.shortest_path(a, b)[1] for a, b in legs))


def test_both_strategies_face_the_same_orders_and_traffic():
    worlds = []
    for router in (ACORouter, NearestRouter):
        city = CityGraph(seed=7)
        sim = SimEngine(city, lambda_orders=0.8, seed=8, capacity=6)
        run(sim, router(city), 80)
        orders = [(o.origin, o.destination, o.deadline) for o in sim.orders.values()]
        worlds.append((orders, dict(city.traffic)))
    assert worlds[0] == worlds[1]


@pytest.mark.parametrize("capacity", [1, 8])
def test_deliverers_respect_their_capacity(capacity):
    city = CityGraph(seed=3)
    sim = SimEngine(city, lambda_orders=1.5, seed=4, capacity=capacity)
    router = NearestRouter(city)
    for _ in range(60):
        sim.step(router)
        assert max(len(d.assigned_orders) for d in sim.deliverers.values()) <= capacity
    assert any(len(d.assigned_orders) == capacity for d in sim.deliverers.values())
