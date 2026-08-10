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
    await client.post("/api/v1/auth/register", json={
        "email": email, "password": "supersecret",
    })
    r = await client.post("/api/v1/auth/login", json={
        "email": email, "password": "supersecret",
    })
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


@pytest.mark.asyncio
async def test_create_get_list_delete_session(client):
    headers = await _auth(client)
    started = datetime.now(timezone.utc) - timedelta(minutes=10)
    ended = started + timedelta(minutes=10)

    payload = {
        "label": "Patient A — first review",
        "notes": "post-session test",
        "started_at": started.isoformat(),
        "ended_at": ended.isoformat(),
        "frames": [
            _frame(0, "neutral"),
            _frame(2000, "happy"),
            _frame(4000, "happy"),
            _frame(6000, "sad"),
        ],
    }

    # create
    r = await client.post("/api/v1/telehealth/sessions", json=payload, headers=headers)
    assert r.status_code == 201, r.text
    created = r.json()
    sid = created["id"]
    assert created["summary"]["frame_count"] == 4
    assert created["summary"]["emotion_transitions"] == 2  # neutral->happy, happy->sad
    assert created["summary"]["dominant_emotion"] == "happy"

    # get
    r = await client.get(f"/api/v1/telehealth/sessions/{sid}", headers=headers)
    assert r.status_code == 200
    assert r.json()["label"] == "Patient A — first review"
    assert len(r.json()["frames"]) == 4

    # list
    r = await client.get("/api/v1/telehealth/sessions", headers=headers)
    assert r.status_code == 200
    body = r.json()
    assert body["total"] == 1
    # listing should NOT include the frames array (saves bandwidth)
    assert "frames" not in body["items"][0]

    # delete
    r = await client.delete(f"/api/v1/telehealth/sessions/{sid}", headers=headers)
    assert r.status_code == 204

    # confirm gone
    r = await client.get(f"/api/v1/telehealth/sessions/{sid}", headers=headers)
    assert r.status_code == 404


@pytest.mark.asyncio
async def test_session_create_rejects_empty_frames(client):
    headers = await _auth(client, "alice2@example.com")
    started = datetime.now(timezone.utc)
    payload = {
        "label": "empty",
        "started_at": started.isoformat(),
        "ended_at": (started + timedelta(seconds=10)).isoformat(),
        "frames": [],
    }
    r = await client.post("/api/v1/telehealth/sessions", json=payload, headers=headers)
    assert r.status_code == 400


@pytest.mark.asyncio
async def test_session_requires_auth(client):
    r = await client.get("/api/v1/telehealth/sessions")
    assert r.status_code == 401


@pytest.mark.asyncio
async def test_session_owner_isolation(client):
    headers_a = await _auth(client, "doc_a@example.com")
    headers_b = await _auth(client, "doc_b@example.com")
    started = datetime.now(timezone.utc)
    payload = {
        "label": "A's session",
        "started_at": started.isoformat(),
        "ended_at": (started + timedelta(minutes=1)).isoformat(),
        "frames": [_frame(0, "happy")],
    }
    r = await client.post("/api/v1/telehealth/sessions", json=payload, headers=headers_a)
    sid = r.json()["id"]

    # B can't read A's session
    r = await client.get(f"/api/v1/telehealth/sessions/{sid}", headers=headers_b)
    assert r.status_code == 404
    # B can't delete A's session
    r = await client.delete(f"/api/v1/telehealth/sessions/{sid}", headers=headers_b)
    assert r.status_code == 404
