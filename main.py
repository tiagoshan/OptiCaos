"""
FastAPI + WebSocket backend para el Optimizador de Caos.

Cada conexión WebSocket tiene su propia simulación. El cliente envía comandos y
el servidor devuelve snapshots completos.
"""

import asyncio
import math
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

from city import CityGraph
from aco import STRATEGIES, ACORouter
from simulation import SimEngine

# ──────────────────────────────────────────────────────────────────────────────

STATIC = Path(__file__).parent / "static"

DELIVERER_COLORS = [
    "#e91e63", "#00bcd4", "#cddc39", "#ff5722",
    "#9c27b0", "#03a9f4", "#8bc34a", "#ff9800",
]


def make_sim(grid_size=7, n_deliverers=4, lambda_orders=0.5, seed=42,
             capacity=5, strategy="aco") -> dict:
    # Values come from the browser: keep them in the ranges the interface offers.
    grid_size     = min(max(grid_size, 5), 10)
    n_deliverers  = min(max(n_deliverers, 2), 8)
    lambda_orders = min(max(lambda_orders, 0.1), 1.5)
    capacity      = min(max(capacity, 1), 8)
    seed          = min(max(seed, 0), 999)
    city      = CityGraph(grid_size=grid_size, seed=seed)
    router    = STRATEGIES.get(strategy, ACORouter)
    optimizer = router(city, seed=seed + 2) if router is ACORouter else router(city)
    sim       = SimEngine(city, n_deliverers=n_deliverers,
                          lambda_orders=lambda_orders, seed=seed + 1,
                          capacity=capacity)
    return {"city": city, "optimizer": optimizer, "sim": sim,
            "running": False, "step": 0}

# ──────────────────────────────────────────────────────────────────────────────

def snapshot(state: dict) -> dict:
    city = state["city"]
    sim  = state["sim"]
    opt  = state["optimizer"]

    edges = [
        [float(city.pos_2d[u][0]), float(city.pos_2d[u][1]),
         float(city.pos_2d[v][0]), float(city.pos_2d[v][1]),
         int(city.traffic[city._key(u, v)])]
        for u, v in city.G.edges()
    ]

    nodes = [[float(city.pos_2d[n][0]), float(city.pos_2d[n][1])]
             for n in city.G.nodes()]

    deliverers = []
    for did, d in sim.deliverers.items():
        cx, cy = city.pos_2d[d.position]
        if d.progress > 0:   # draw it partway along the street
            nx_, ny_ = city.pos_2d[d.route[1]]
            cx += (nx_ - cx) * d.progress
            cy += (ny_ - cy) * d.progress
        route  = [[float(city.pos_2d[n][0]), float(city.pos_2d[n][1])]
                  for n in d.route]
        deliverers.append({
            "id":     did,
            "pos":    [float(cx), float(cy)],
            "route":  route,
            "done":   d.deliveries_done,
            "orders": len(d.assigned_orders),
            "color":  DELIVERER_COLORS[did % len(DELIVERER_COLORS)],
        })

    orders = []
    for oid in sim.pending + sim.active:
        o  = sim.orders[oid]
        ox, oy = city.pos_2d[o.origin]
        dx, dy = city.pos_2d[o.destination]
        orders.append({
            "id":     oid,
            "origin": [float(ox), float(oy)],
            "dest":   [float(dx), float(dy)],
            "state":  "pending" if oid in sim.pending else "active",
        })

    phi_raw = opt.top_pheromone_edges(top_n=20)
    max_phi = max((p for *_, p in phi_raw), default=1.0) or 1.0
    pheromones = [
        [float(city.pos_2d[u][0]), float(city.pos_2d[u][1]),
         float(city.pos_2d[v][0]), float(city.pos_2d[v][1]),
         float(phi / max_phi)]
        for u, v, phi in phi_raw
    ]

    lam     = sim.lambda_orders
    theory  = [float((lam**k * math.exp(-lam)) / math.factorial(k)) for k in range(8)]
    n_steps = max(len(sim.orders_per_step), 1)
    observed = [float(sim.orders_per_step.count(k) / n_steps) for k in range(8)]

    avg_t = sum(sim.delivery_times) / len(sim.delivery_times) if sim.delivery_times else 0.0
    pct   = round(100 * sim.on_time / sim.total_delivered) if sim.total_delivered else 0

    return {
        "time":       float(sim.time),
        "step":       int(state["step"]),
        "strategy":   opt.name,
        "grid_size":  city.grid_size,
        "running":    state["running"],
        "edges":      edges,
        "nodes":      nodes,
        "deliverers": deliverers,
        "orders":     orders,
        "pheromones": pheromones,
        "events": [
            {"t": float(e.time), "type": e.etype, "msg": e.msg, "sev": e.severity}
            for e in sim.events[-14:]
        ],
        "metrics": {
            "delivered": sim.total_delivered,
            "on_time":   pct,
            "avg_time":  round(float(avg_t), 1),
            "accidents": sim.accidents_count,
            "pending":   len(sim.pending),
            "active":    len(sim.active),
            "recalcs":   sim.recalculations,
        },
        "traffic_dist": [int(x) for x in city.traffic_distribution()],
        "poisson": {"theory": theory, "observed": observed, "lam": lam},
        "convergence":    [float(x) for x in opt.convergence[-80:]],
        "delivery_times": [float(x) for x in sim.delivery_times[-80:]],
    }


app = FastAPI()
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/")
async def root() -> HTMLResponse:
    return HTMLResponse((STATIC / "index.html").read_text(encoding="utf-8"))


@app.get("/comparar")
async def compare() -> HTMLResponse:
    return HTMLResponse((STATIC / "compare.html").read_text(encoding="utf-8"))


def read_params(p: dict) -> dict:
    return {
        "grid_size":     int(p.get("grid_size",    7)),
        "n_deliverers":  int(p.get("n_deliverers", 4)),
        "lambda_orders": float(p.get("lambda",     0.5)),
        "seed":          int(p.get("seed",         42)),
        "capacity":      int(p.get("capacity",     5)),
    }


# ──────────────────────────────────────────────────────────────────────────────
# Sessions. Every visitor gets private simulations; nothing is shared.

MAX_SESSIONS = 30          # each open tab costs CPU while it runs
open_sessions = 0


class Solo:
    """One simulation with the strategy chosen by the visitor."""

    def __init__(self, strategy: str = "aco", **params):
        self.side = make_sim(**params, strategy=strategy)
        self.running = False

    def step(self, force_accident: bool = False) -> None:
        self.side["sim"].step(self.side["optimizer"], force_accident)
        self.side["step"] += 1

    def snapshot(self) -> dict:
        return snapshot({**self.side, "running": self.running})

    @classmethod
    def from_message(cls, p: dict) -> "Solo":
        return cls(strategy=str(p.get("strategy", "aco")), **read_params(p))


class Duel:
    """Two simulations that differ only in the routing strategy."""

    def __init__(self, **params):
        self.sides = {name: make_sim(**params, strategy=name) for name in STRATEGIES}
        self.running = False

    def step(self, force_accident: bool = False) -> None:
        for side in self.sides.values():
            side["sim"].step(side["optimizer"], force_accident)
            side["step"] += 1

    def snapshot(self) -> dict:
        return {name: snapshot({**side, "running": self.running})
                for name, side in self.sides.items()}

    @classmethod
    def from_message(cls, p: dict) -> "Duel":
        return cls(**read_params(p))


async def serve(websocket: WebSocket, kind: type, speed: float) -> None:
    global open_sessions
    await websocket.accept()
    if open_sessions >= MAX_SESSIONS:
        await websocket.close(code=1013)          # try again later
        return
    open_sessions += 1
    session = kind.from_message({})
    lock = asyncio.Lock()      # one step or message at a time

    async def send() -> None:
        await websocket.send_json(session.snapshot())

    async def advance(force_accident: bool = False) -> None:
        # Run in a thread so routing does not block the event loop.
        await asyncio.to_thread(session.step, force_accident)
        await send()

    async def loop() -> None:
        while True:
            async with lock:
                if session.running:
                    await advance()
            await asyncio.sleep(speed)

    task = asyncio.create_task(loop())
    try:
        await send()
        while True:
            msg = await websocket.receive_json()
            cmd = msg.get("cmd", "")
            async with lock:
                if cmd == "step":
                    await advance()
                elif cmd == "accident":
                    await advance(force_accident=True)
                elif cmd == "toggle":
                    session.running = not session.running
                    await send()
                elif cmd == "speed":
                    speed = min(max(float(msg.get("value", speed)), 0.05), 5.0)
                elif cmd == "reset":
                    session = kind.from_message(msg.get("params", {}))
                    await send()
    except WebSocketDisconnect:
        pass
    finally:
        task.cancel()
        open_sessions -= 1


@app.websocket("/ws")
async def ws_single(websocket: WebSocket) -> None:
    await serve(websocket, Solo, speed=0.6)


@app.websocket("/ws/compare")
async def ws_compare(websocket: WebSocket) -> None:
    await serve(websocket, Duel, speed=0.4)
