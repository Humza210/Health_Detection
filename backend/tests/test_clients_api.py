from datetime import datetime, timedelta, timezone

import pytest


def _frame(t, top):
    emo = {lbl: 0.0 for lbl in ("angry", "disgust", "fear", "happy",
                                "neutral", "sad", "surprise")}
    emo[top] = 1.0
    return {
        "timestamp_ms": t,
        "emotion": emo,
        "indicators": {"depression": 0.0, "anxiety": 0.0, "neutral": 1.0},
        "top_emotion": top,
        "top_indicator": "neutral",
        "indicator_confidence": 1.0,
        "face_detected": True,
    }


async def _auth(client, email="clinician@example.com"):
    await client.post("/api/v1/auth/register", json={"email": email, "password": "supersecret"})
    r = await client.post("/api/v1/auth/login", json={"email": email, "password": "supersecret"})
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


@pytest.mark.asyncio
async def test_client_crud_flow(client):
    headers = await _auth(client, "dr_a@example.com")

    # create
    r = await client.post("/api/v1/telehealth/clients", json={
        "pseudonym": "Patient A",
        "notes": "weekly check-in",
        "tags": ["anxiety", "weekly"],
    }, headers=headers)
    assert r.status_code == 201, r.text
    c = r.json()
    cid = c["id"]
    assert c["pseudonym"] == "Patient A"
    assert c["session_count"] == 0
    assert c["last_session_at"] is None

    # list
    r = await client.get("/api/v1/telehealth/clients", headers=headers)
    assert r.status_code == 200
    assert r.json()["total"] == 1

    # patch
    r = await client.patch(f"/api/v1/telehealth/clients/{cid}", json={"pseudonym": "Patient A — updated"}, headers=headers)
    assert r.status_code == 200
    assert r.json()["pseudonym"] == "Patient A — updated"

    # delete
    r = await client.delete(f"/api/v1/telehealth/clients/{cid}", headers=headers)
    assert r.status_code == 204

    r = await client.get(f"/api/v1/telehealth/clients/{cid}", headers=headers)
    assert r.status_code == 404


@pytest.mark.asyncio
async def test_session_links_to_client_and_appears_in_trend(client):
    headers = await _auth(client, "dr_b@example.com")
    r = await client.post("/api/v1/telehealth/clients", json={"pseudonym": "Patient B"}, headers=headers)
    cid = r.json()["id"]

    started = datetime.now(timezone.utc) - timedelta(minutes=20)
    for i, top in enumerate(["happy", "neutral", "sad"]):
        payload = {
            "label": f"Session {i + 1}",
            "client_id": cid,
            "started_at": (started + timedelta(minutes=i)).isoformat(),
            "ended_at":   (started + timedelta(minutes=i, seconds=30)).isoformat(),
            "frames": [_frame(0, top), _frame(2000, top)],
        }
        r = await client.post("/api/v1/telehealth/sessions", json=payload, headers=headers)
        assert r.status_code == 201

    # client now reports 3 sessions
    r = await client.get(f"/api/v1/telehealth/clients/{cid}", headers=headers)
    assert r.json()["session_count"] == 3

    # filter sessions by client
    r = await client.get(f"/api/v1/telehealth/sessions?client_id={cid}", headers=headers)
    assert r.status_code == 200
    items = r.json()["items"]
    assert len(items) == 3
    assert all(it["client_id"] == cid for it in items)

    # trend
    r = await client.get(f"/api/v1/telehealth/clients/{cid}/trend", headers=headers)
    assert r.status_code == 200
    body = r.json()
    assert len(body["points"]) == 3
    # earliest point should be the "happy" session
    assert body["points"][0]["dominant_emotion"] == "happy"
    assert body["points"][-1]["dominant_emotion"] == "sad"


@pytest.mark.asyncio
async def test_session_rejects_foreign_client_id(client):
    headers_a = await _auth(client, "dr_a2@example.com")
    headers_b = await _auth(client, "dr_b2@example.com")

    # A creates a client
    r = await client.post("/api/v1/telehealth/clients", json={"pseudonym": "Patient X"}, headers=headers_a)
    a_client_id = r.json()["id"]

    # B tries to create a session referencing A's client
    started = datetime.now(timezone.utc)
    payload = {
        "label": "tres",
        "client_id": a_client_id,
        "started_at": started.isoformat(),
        "ended_at":   (started + timedelta(seconds=10)).isoformat(),
        "frames": [_frame(0, "happy")],
    }
    r = await client.post("/api/v1/telehealth/sessions", json=payload, headers=headers_b)
    assert r.status_code == 400
