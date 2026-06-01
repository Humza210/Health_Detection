"""Tests for the draft-create + finalize flow used by live risk surveillance.

The pre-create-then-finalize flow lets SessionRecord open a streaming-risk
WebSocket with a target session_id at recording start, then PATCH the
captured frames in at Save. These tests pin down:

  * POST /sessions?draft=true accepts empty frames and marks is_draft=True
  * POST /sessions (no draft flag) still rejects empty frames (back-compat)
  * PATCH /sessions/{id} finalizes the draft, clears is_draft, sets frames
  * PATCH refuses an empty frames array
  * PATCH on an unknown session returns 404
  * PATCH respects ownership (other clinician can't modify)
"""
from datetime import datetime, timedelta, timezone

import pytest


def _frame(t_ms, top='neutral'):
    emo = {lbl: 0.0 for lbl in ("angry", "disgust", "fear", "happy",
                                "neutral", "sad", "surprise")}
    emo[top] = 1.0
    return {
        "timestamp_ms": t_ms,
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


def _payload(label="Live session", frames=None):
    now = datetime.now(timezone.utc) - timedelta(minutes=2)
    end = now + timedelta(minutes=2)
    return {
        "label": label,
        "notes": None,
        "client_id": None,
        "consent": {
            "recording_consent": True, "audio_consent": True,
            "clinician_attestation": True, "jurisdiction": "IL",
        },
        "started_at": now.isoformat(),
        "ended_at": end.isoformat(),
        "frames": frames if frames is not None else [],
    }


@pytest.mark.asyncio
async def test_draft_create_allows_empty_frames(client):
    h = await _auth(client)
    r = await client.post("/api/v1/telehealth/sessions?draft=true",
                          json=_payload(frames=[]), headers=h)
    assert r.status_code == 201, r.text
    body = r.json()
    assert body["frames"] == []
    assert body.get("is_draft") is True


@pytest.mark.asyncio
async def test_non_draft_create_still_rejects_empty_frames(client):
    h = await _auth(client)
    r = await client.post("/api/v1/telehealth/sessions",
                          json=_payload(frames=[]), headers=h)
    assert r.status_code == 400
    assert "no frames" in r.text


@pytest.mark.asyncio
async def test_patch_finalizes_a_draft(client):
    h = await _auth(client)
    created = await client.post("/api/v1/telehealth/sessions?draft=true",
                                json=_payload(frames=[]), headers=h)
    sid = created.json()["id"]
    patch = await client.patch(f"/api/v1/telehealth/sessions/{sid}",
                               json={"label": "Final label",
                                     "frames": [_frame(0), _frame(2000)],
                                     "ended_at": (datetime.now(timezone.utc)
                                                   + timedelta(minutes=3)).isoformat()},
                               headers=h)
    assert patch.status_code == 200, patch.text
    body = patch.json()
    assert body["label"] == "Final label"
    assert len(body["frames"]) == 2
    # is_draft should be cleared on finalize
    assert body.get("is_draft") in (False, None)


@pytest.mark.asyncio
async def test_patch_refuses_empty_frames(client):
    h = await _auth(client)
    created = await client.post("/api/v1/telehealth/sessions?draft=true",
                                json=_payload(frames=[]), headers=h)
    sid = created.json()["id"]
    r = await client.patch(f"/api/v1/telehealth/sessions/{sid}",
                           json={"frames": []}, headers=h)
    assert r.status_code == 400


@pytest.mark.asyncio
async def test_patch_unknown_session_returns_404(client):
    h = await _auth(client)
    # Valid-looking ObjectId that won't exist.
    r = await client.patch("/api/v1/telehealth/sessions/507f1f77bcf86cd799439011",
                           json={"label": "x"}, headers=h)
    assert r.status_code == 404


@pytest.mark.asyncio
async def test_patch_respects_ownership(client):
    alice = await _auth(client, email="alice@example.com")
    bob = await _auth(client, email="bob@example.com")
    created = await client.post("/api/v1/telehealth/sessions?draft=true",
                                json=_payload(frames=[]), headers=alice)
    sid = created.json()["id"]
    # Bob tries to PATCH Alice's session.
    r = await client.patch(f"/api/v1/telehealth/sessions/{sid}",
                           json={"label": "hijacked"}, headers=bob)
    assert r.status_code == 404
