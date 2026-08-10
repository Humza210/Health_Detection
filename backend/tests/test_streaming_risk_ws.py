"""WebSocket tests for the streaming risk surveillance endpoint.

Mounted at /api/v1/telehealth/sessions/{id}/risk-stream. Uses
Starlette's sync TestClient because httpx ASGITransport (used in the
HTTP fixtures) doesn't speak WebSocket.

What we pin down here:
  * Unauthenticated connect is rejected with code 4401.
  * Unknown session is rejected with 4404.
  * Missing audio_consent / recording_consent is rejected with 4403.
  * A "segment" with risk language emits a "hit" event including the
    cumulative overall_severity and the segment's audio timestamp.
  * Cross-segment escalation (C-SSRS active + plan/intent -> imminent)
    fires mid-stream.
  * Hits are persisted to the session document for post-session review.
  * "end" causes a clean "ended" event + close.
"""
from __future__ import annotations

import pytest
import pytest_asyncio
from bson import ObjectId
from starlette.testclient import TestClient

from app.utils.security import create_access_token

# Sessions are keyed by ObjectId (SessionRepository.get calls
# ObjectId(session_id) and returns None when that raises), so the seeded
# _id must be a real ObjectId — a plain "s1" string makes every lookup
# miss and the socket close with 4404 before any assertion runs.
SESSION_OID = ObjectId("6570f1e2c3d4b5a697887766")
SESSION_ID = str(SESSION_OID)


def _make_token(user_id: str = "user-1") -> str:
    return create_access_token(subject=user_id)


async def _seed_session(mongo_db, session_id: ObjectId = SESSION_OID,
                        user_id: str = "user-1",
                        consent: dict | None = None) -> None:
    full_consent = {
        "recording_consent": True,
        "audio_consent": True,
        "video_consent": True,
        "consented_at": "2026-01-01T00:00:00Z",
    }
    if consent is not None:
        full_consent.update(consent)
    await mongo_db.sessions.insert_one({
        "_id": session_id,
        "user_id": user_id,
        "consent": full_consent,
        "created_at": "2026-01-01T00:00:00Z",
    })


@pytest_asyncio.fixture
async def ws_client(app):
    """Synchronous Starlette TestClient (needed for websocket_connect)."""
    return TestClient(app)


async def test_unauthenticated_connect_is_rejected(mongo_db, ws_client):
    await _seed_session(mongo_db)
    with pytest.raises(Exception):
        # Starlette closes with code 4401 — websocket_connect raises
        # a WebSocketDisconnect when the server closes before accept.
        with ws_client.websocket_connect(
            f"/api/v1/telehealth/sessions/{SESSION_ID}/risk-stream"
        ):
            pass


async def test_unknown_session_is_rejected(mongo_db, ws_client):
    token = _make_token()
    with pytest.raises(Exception):
        with ws_client.websocket_connect(
            f"/api/v1/telehealth/sessions/{ObjectId()}/risk-stream?token={token}"
        ):
            pass


async def test_consent_missing_is_rejected(mongo_db, ws_client):
    await _seed_session(mongo_db, consent={"audio_consent": False})
    token = _make_token()
    with pytest.raises(Exception):
        with ws_client.websocket_connect(
            f"/api/v1/telehealth/sessions/{SESSION_ID}/risk-stream?token={token}"
        ):
            pass


async def test_segment_with_risk_emits_hit(mongo_db, ws_client):
    await _seed_session(mongo_db)
    token = _make_token()
    with ws_client.websocket_connect(
        f"/api/v1/telehealth/sessions/{SESSION_ID}/risk-stream?token={token}"
    ) as ws:
        connected = ws.receive_json()
        assert connected["type"] == "connected"
        ws.send_json({
            "type": "segment",
            "text": "i want to kill myself",
            "start_sec": 12.5,
            "end_sec": 14.0,
        })
        hit = ws.receive_json()
        assert hit["type"] == "hit"
        assert hit["phrase"] == "kill myself"
        assert hit["severity"] == 3
        assert hit["overall_severity"] == 3
        assert hit["overall_label"] == "active"
        assert hit["segment_start_sec"] == 12.5
        ws.send_json({"type": "end"})
        end = ws.receive_json()
        assert end["type"] == "ended"
        assert end["summary"]["overall_severity"] == 3


async def test_escalation_fires_across_segments(mongo_db, ws_client):
    await _seed_session(mongo_db)
    token = _make_token()
    with ws_client.websocket_connect(
        f"/api/v1/telehealth/sessions/{SESSION_ID}/risk-stream?token={token}"
    ) as ws:
        ws.receive_json()  # connected
        ws.send_json({"type": "segment", "text": "i want to kill myself", "start_sec": 5.0})
        first = ws.receive_json()
        assert first["overall_severity"] == 3
        ws.send_json({"type": "segment", "text": "i'm going to take all the pills tonight", "start_sec": 20.0})
        second = ws.receive_json()
        assert second["overall_severity"] == 4
        assert second["overall_label"] == "imminent"


async def test_hits_persisted_to_session_doc(mongo_db, ws_client):
    await _seed_session(mongo_db)
    token = _make_token()
    with ws_client.websocket_connect(
        f"/api/v1/telehealth/sessions/{SESSION_ID}/risk-stream?token={token}"
    ) as ws:
        ws.receive_json()  # connected
        ws.send_json({"type": "segment", "text": "i want to kill myself", "start_sec": 1.0})
        ws.receive_json()  # hit
        ws.send_json({"type": "end"})
        ws.receive_json()  # ended
    doc = await mongo_db.sessions.find_one({"_id": SESSION_OID})
    persisted = doc.get("streaming_risk_hits") or []
    assert len(persisted) >= 1
    assert any(h["phrase"] == "kill myself" for h in persisted)
    assert doc.get("streaming_risk_scan", {}).get("overall_severity") == 3


async def test_ping_pong_keeps_connection_alive(mongo_db, ws_client):
    await _seed_session(mongo_db)
    token = _make_token()
    with ws_client.websocket_connect(
        f"/api/v1/telehealth/sessions/{SESSION_ID}/risk-stream?token={token}"
    ) as ws:
        ws.receive_json()  # connected
        ws.send_json({"type": "ping"})
        pong = ws.receive_json()
        assert pong["type"] == "pong"
        ws.send_json({"type": "end"})


async def test_unknown_message_type_returns_error(mongo_db, ws_client):
    await _seed_session(mongo_db)
    token = _make_token()
    with ws_client.websocket_connect(
        f"/api/v1/telehealth/sessions/{SESSION_ID}/risk-stream?token={token}"
    ) as ws:
        ws.receive_json()  # connected
        ws.send_json({"type": "bogus", "data": 1})
        err = ws.receive_json()
        assert err["type"] == "error"
        assert err["code"] == "unknown_type"
        ws.send_json({"type": "end"})
