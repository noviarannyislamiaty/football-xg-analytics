import pytest
from fastapi.testclient import TestClient

from xgmodel.api import create_app


@pytest.fixture(scope="module")
def client(logistic_model):
    return TestClient(create_app(model=logistic_model))


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok" and r.json()["model_loaded"]


def test_score_penalty(client):
    r = client.post("/score", json={"x": 94, "y": 34, "situation": "penalty"})
    assert r.status_code == 200 and 0.6 < r.json()["xg"] < 0.9


def test_score_defaults(client):
    r = client.post("/score", json={"x": 90, "y": 34})
    assert r.status_code == 200 and r.json()["distance_m"] == 15.0


def test_score_header_lower(client):
    a = client.post("/score", json={"x": 98, "y": 34, "body_part": "head"}).json()["xg"]
    b = client.post("/score", json={"x": 98, "y": 34}).json()["xg"]
    assert a < b


@pytest.mark.parametrize("payload", [
    {"x": 200, "y": 34}, {"x": 90, "y": -5}, {"y": 34},
    {"x": 90, "y": 34, "body_part": "tail"}, {"x": 90, "y": 34, "situation": "throw_in"},
    {"x": "far", "y": 34},
])
def test_score_validation(client, payload):
    assert client.post("/score", json=payload).status_code == 422


def test_batch(client):
    r = client.post("/score/batch", json={"shots": [{"x": 94, "y": 34}, {"x": 80, "y": 30}]})
    body = r.json()
    assert r.status_code == 200 and len(body["results"]) == 2
    assert body["total_xg"] == pytest.approx(sum(x["xg"] for x in body["results"]), abs=1e-3)


def test_batch_empty_rejected(client):
    assert client.post("/score/batch", json={"shots": []}).status_code == 422


def test_lazy_load_from_path(model_path):
    c = TestClient(create_app(model_path=str(model_path)))
    assert c.get("/health").json()["model_loaded"] is False
    assert c.post("/score", json={"x": 94, "y": 34}).status_code == 200
    assert c.get("/health").json()["model_loaded"] is True


def test_missing_model_503(tmp_path):
    c = TestClient(create_app(model_path=str(tmp_path / "missing.pkl")))
    assert c.post("/score", json={"x": 94, "y": 34}).status_code == 503


def test_api_matches_cli_scoring(client, logistic_model):
    from xgmodel.scoring import score_shot
    api = client.post("/score", json={"x": 92, "y": 28, "assist_type": "through_ball"}).json()["xg"]
    assert api == score_shot(logistic_model, 92, 28, assist_type="through_ball")["xg"]
