import pytest

from .conftest import png_bytes


@pytest.mark.asyncio
async def test_health(client):
    r = await client.get("/api/v1/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


@pytest.mark.asyncio
async def test_register_login_predict_history_flow(client):
    # register
    r = await client.post("/api/v1/auth/register", json={
        "email": "alice@example.com",
        "password": "supersecret",
        "full_name": "Alice",
    })
    assert r.status_code == 201, r.text
    user = r.json()
    assert user["email"] == "alice@example.com"

    # duplicate registration → 409
    r = await client.post("/api/v1/auth/register", json={
        "email": "alice@example.com", "password": "supersecret",
    })
    assert r.status_code == 409

    # login
    r = await client.post("/api/v1/auth/login", json={
        "email": "alice@example.com", "password": "supersecret",
    })
    assert r.status_code == 200
    token = r.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    # bad login
    r = await client.post("/api/v1/auth/login", json={
        "email": "alice@example.com", "password": "wrong",
    })
    assert r.status_code == 401

    # predict
    files = {"file": ("face.png", png_bytes(), "image/png")}
    r = await client.post("/api/v1/telehealth/predict", files=files, headers=headers)
    assert r.status_code == 201, r.text
    pred = r.json()
    # 7-class emotion view
    assert pred["emotion"] is not None
    assert set(pred["emotion"]) == {
        "angry", "disgust", "fear", "happy", "neutral", "sad", "surprise",
    }
    assert pred["top_emotion"] in pred["emotion"]
    # 3-class derived indicators
    assert set(pred["indicators"]) == {"depression", "anxiety", "neutral"}
    assert pred["top_indicator"] in pred["indicators"]
    assert 0.0 <= pred["indicator_confidence"] <= 1.0
    # natural-language description
    assert isinstance(pred["description"], str)
    assert len(pred["description"]) > 0

    # history
    r = await client.get("/api/v1/telehealth/history", headers=headers)
    assert r.status_code == 200
    body = r.json()
    assert body["total"] == 1
    item = body["items"][0]
    assert item["id"] == pred["id"]
    assert set(item["indicators"]) == {"depression", "anxiety", "neutral"}


@pytest.mark.asyncio
async def test_predict_requires_auth(client):
    files = {"file": ("face.png", png_bytes(), "image/png")}
    r = await client.post("/api/v1/telehealth/predict", files=files)
    assert r.status_code == 401


@pytest.mark.asyncio
async def test_predict_rejects_bad_mime(client):
    # register + login
    await client.post("/api/v1/auth/register", json={
        "email": "bob@example.com", "password": "supersecret",
    })
    r = await client.post("/api/v1/auth/login", json={
        "email": "bob@example.com", "password": "supersecret",
    })
    headers = {"Authorization": f"Bearer {r.json()['access_token']}"}

    files = {"file": ("payload.txt", b"hello", "text/plain")}
    r = await client.post("/api/v1/telehealth/predict", files=files, headers=headers)
    assert r.status_code == 415
