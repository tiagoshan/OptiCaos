"""
Compare routing strategies under identical conditions.

Every strategy faces the same city, traffic, accidents and orders for each seed,
so the only difference is the order in which deliverers visit their stops.

    python benchmark.py                 # 30 seeds, 300 steps
    python benchmark.py --seeds 5       # quicker
"""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from statistics import mean

import numpy as np

from aco import ACORouter, NearestRouter
from city import CityGraph
from simulation import SimEngine

SCENARIOS = [            # name, λ (orders per step), orders per deliverer
    ("Baja",  0.3, 3),
    ("Media", 0.5, 5),
    ("Alta",  0.8, 8),
]
STRATEGIES = {
    "Vecino más cercano":        lambda city, seed: NearestRouter(city),
    "ACO (menor recorrido)":     lambda city, seed: ACORouter(city, seed=seed, goal="route"),
    "ACO (entregar antes)":      lambda city, seed: ACORouter(city, seed=seed),
}
FIRST_SEED = 100         # not used while tuning the algorithm


def run(job):
    name, lam, capacity, seed, steps = job
    city = CityGraph(grid_size=7, seed=seed)
    router = STRATEGIES[name](city, seed + 2)
    sim = SimEngine(city, lambda_orders=lam, seed=seed + 1, capacity=capacity)

    spent, calls, solve = [0.0], [0], router.optimize_route

    def timed(start, jobs):
        t0 = time.perf_counter()
        result = solve(start, jobs)
        spent[0] += time.perf_counter() - t0
        calls[0] += 1
        return result

    router.optimize_route = timed
    for _ in range(steps):
        sim.step(router)

    return {
        "avg": mean(sim.delivery_times),
        "p95": float(np.percentile(sim.delivery_times, 95)),
        "on_time": 100 * sim.on_time / sim.total_delivered,
        "delivered": sim.total_delivered,
        "left": len(sim.pending) + len(sim.active),
        "ms": 1000 * spent[0] / max(calls[0], 1),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=30)
    parser.add_argument("--steps", type=int, default=300)
    args = parser.parse_args()
    seeds = range(FIRST_SEED, FIRST_SEED + args.seeds)

    with ProcessPoolExecutor() as pool:
        for scenario, lam, capacity in SCENARIOS:
            results = {
                name: list(pool.map(run, [(name, lam, capacity, s, args.steps) for s in seeds]))
                for name in STRATEGIES
            }
            base = results["Vecino más cercano"]
            print(f"\n**Carga {scenario.lower()}** (λ = {lam}, hasta {capacity} pedidos por repartidor)\n")
            print("| Estrategia | Entrega media | p95 | A tiempo | Entregados | Sin entregar | Semillas ganadas | ms por ruta |")
            print("|---|---|---|---|---|---|---|---|")
            for name, rows in results.items():
                m = {key: mean(r[key] for r in rows) for key in rows[0]}
                wins = "—" if rows is base else \
                    f"{sum(a['avg'] < b['avg'] for a, b in zip(rows, base))} de {len(rows)}"
                print(f"| {name} | {m['avg']:.1f} | {m['p95']:.1f} | {m['on_time']:.0f} % | "
                      f"{m['delivered']:.1f} | {m['left']:.1f} | {wins} | {m['ms']:.1f} |", flush=True)


if __name__ == "__main__":
    main()
