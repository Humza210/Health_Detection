"""
Consent gate on /sessions/{id}/transcribe.

The transcribe endpoint must refuse to even attempt STT unless both
recording and audio consent are recorded on the session. This is the
critical compliance check — Illinois two-party-consent recording without
the attestation is a criminal violation under 720 ILCS 5/14-2; we keep
this guard server-side so a buggy frontend can't bypass it.
"""
from datetime import datetime, timedelta, timezone
from io import BytesIO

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


async def _make_session(client, headers, consent):
    started = datetime.now(timezone.utc) - timedelta(minutes=2)
    r = await client.post("/api/v1/telehealth/sessions", json={
        "label": "Test session",
        "consent": consent,
        "started_at": started.isoformat(),
        "ended_at": (started + timedelta(minutes=2)).isoformat(),
        "frames": [_frame(0, "neutral")],
    }, headers=headers)
    assert r.status_code == 201, r.text
    return r.json()


@pytest.mark.asyncio
async def test_transcribe_without_consent_returns_403(client):
    headers = await _auth(client, "doc_noconsent@example.com")
    session = await _make_session(client, headers, consent={
        "recording_consent": False,
        "audio_consent": False,
        "clinician_attestation": True,
        "jurisdiction": "US-IL",
    })

    files = {"audio": ("session.webm", BytesIO(b"\x1aFAKE"), "audio/webm")}
    r = await client.post(
        f"/api/v1/telehealth/sessions/{session['id']}/transcribe",
        files=files, headers=headers,
    )
    assert r.status_code == 403
    assert "consent" in r.text.lower()


@pytest.mark.asyncio
async def test_transcribe_with_only_recording_consent_returns_403(client):
    """Recording consent alone (no audio consent) must not enable STT."""
    headers = await _auth(client, "doc_partial@example.com")
    session = await _make_session(client, headers, consent={
        "recording_consent": True,
        "audio_consent": False,
        "clinician_attestation": True,
        "jurisdiction": "US-IL",
    })

    files = {"audio": ("session.webm", BytesIO(b"\x1aFAKE"), "audio/webm")}
    r = await client.post(
        f"/api/v1/telehealth/sessions/{session['id']}/transcribe",
        files=files, headers=headers,
    )
    assert r.status_code == 403


@pytest.mark.asyncio
async def test_transcribe_rejects_bad_mime(client):
    """Even with consent, refuse non-audio content types."""
    headers = await _auth(client, "doc_mime@example.com")
    session = await _make_session(client, headers, consent={
        "recording_consent": True,
        "audio_consent": True,
        "clinician_attestation": True,
        "jurisdiction": "US-IL",
    })

    files = {"audio": ("payload.txt", BytesIO(b"hello"), "text/plain")}
    r = await client.post(
        f"/api/v1/telehealth/sessions/{session['id']}/transcribe",
        files=files, headers=headers,
    )
    assert r.status_code == 415


@pytest.mark.asyncio
async def test_consent_persisted_on_session_response(client):
    """Consent block round-trips through create → get."""
    headers = await _auth(client, "doc_consent@example.com")
    session = await _make_session(client, headers, consent={
        "recording_consent": True,
        "audio_consent": True,
        "clinician_attestation": True,
        "jurisdiction": "US-IL",
    })
    assert session["consent"]["audio_consent"] is True
    assert session["consent"]["jurisdiction"] == "US-IL"

    r = await client.get(f"/api/v1/telehealth/sessions/{session['id']}", headers=headers)
    assert r.json()["consent"]["jurisdiction"] == "US-IL"


@pytest.mark.asyncio
async def test_delete_transcript_204_when_none_present(client):
    """Deleting a transcript that doesn't exist is idempotent (204)."""
    headers = await _auth(client, "doc_del@example.com")
    session = await _make_session(client, headers, consent={
        "recording_consent": True, "audio_consent": False,
        "clinician_attestation": True, "jurisdiction": "US-CA",
    })
    r = await client.delete(
        f"/api/v1/telehealth/sessions/{session['id']}/transcript",
        headers=headers,
    )
    assert r.status_code == 204
