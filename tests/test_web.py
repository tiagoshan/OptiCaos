import pytest
from fastapi.testclient import TestClient

import main


@pytest.fixture
def client():
    return TestClient(main.app)


@pytest.mark.parametrize("path", ["/", "/comparar", "/static/map.js",
                                  "/static/compare.js", "/static/style.css"])
def test_pages_and_assets_are_served(client, path):
    assert client.get(path).status_code == 200


def test_both_sides_of_a_comparison_face_the_same_world(client):
    with client.websocket_connect("/ws/compare") as ws:
        ws.receive_json()
        ws.send_json({"cmd": "reset", "params": {"seed": 7, "lambda": 1.0}})
        ws.receive_json()
        for i in range(30):
            ws.send_json({"cmd": "accident" if i == 5 else "step"})
            sides = ws.receive_json()
    aco, nearest = sides["aco"], sides["nearest"]
    assert aco["strategy"] != nearest["strategy"]
    assert aco["step"] == nearest["step"] == 30
    assert aco["edges"] == nearest["edges"]
    assert aco["poisson"] == nearest["poisson"]
    assert aco["metrics"]["accidents"] == nearest["metrics"]["accidents"]


def test_out_of_range_parameters_are_clamped():
    state = main.make_sim(grid_size=500, n_deliverers=0, lambda_orders=99, capacity=-1)
    assert state["city"].grid_size == 10
    assert len(state["sim"].deliverers) == 2
    assert state["sim"].lambda_orders == 1.5
    assert state["sim"].capacity == 1
