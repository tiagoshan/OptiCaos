import pytest
from fastapi import WebSocketDisconnect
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


def test_each_visitor_has_a_private_simulation(client):
    with client.websocket_connect("/ws") as one, client.websocket_connect("/ws") as two:
        one.receive_json()
        two.receive_json()
        for _ in range(3):
            one.send_json({"cmd": "step"})
            assert one.receive_json()["step"] <= 3
        two.send_json({"cmd": "step"})
        assert two.receive_json()["step"] == 1


def test_the_server_limits_open_sessions(client, monkeypatch):
    monkeypatch.setattr(main, "MAX_SESSIONS", 1)
    with client.websocket_connect("/ws") as one:
        one.receive_json()
        with client.websocket_connect("/ws") as two:
            with pytest.raises(WebSocketDisconnect):
                two.receive_json()
