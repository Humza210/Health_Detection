"""
Mid-session risk surveillance — WebSocket endpoint.

WHY (clinical):
  The batch risk_scanner.scan() runs once, post-session, over the full
  transcript. By then the clinician has already ended the call. This
  endpoint surfaces high-severity language WHILE the session is live,
  so the clinician can pivot to safety planning the moment a patient
  says "I have all the pills saved up" — not 50 minutes later.

WHY (architecture):
  WebSocket because (a) bidirectional event flow with low overhead,
  (b) the connection lifetime maps cleanly to the session lifetime,
  (c) we can refuse early on missing consent without burning HTTP
  round-trips per segment.

This phase (1.2a) accepts transcript segments as JSON from the client.
A future phase (1.2b) will add a parallel binary frame mode that
accepts raw 16 kHz mono PCM and runs faster-whisper server-side. The
risk-scanning side of the protocol stays identical.

Protocol — client to server (JSON over WebSocket):

  {"type": "segment", "text": "...", "start_sec": 12.5, "end_sec": 14.0}
  {"type": "ping"}
  {"type": "end"}

Protocol — server to client (JSON):

  {"type": "connected", "session_id": "..."}
  {"type": "hit", "phrase": "...", "category": "...", "severity": int,
   "context": "...", "segment_start_sec": float, "overall_severity": int,
   "overall_label": "..."}
  {"type": "pong"}
  {"type": "ended", "summary": {"overall_severity": int, ...}}
  {"type": "error", "code": "...", "message": "..."}

Auth: JWT via the `token` query parameter. WebSockets don't carry an
Authorization header in browsers without subprotocol hacks, so the
query-param pattern is the FastAPI norm. We never log the URL.

Consent: identical to /transcribe — refuse without
audio_consent + recording_consent attested on the session record.
"""
from __future__ import annotations

import logging
from typing import Optional

from fastapi import APIRouter, WebSocket, WebSocketDisconnect, status
from pydantic import BaseModel, ValidationError

from ..database import get_db
from ..models.session_repo import SessionRepository
from ..services.risk_scanner import StreamingRiskScan
from ..services.risk_window import RiskWindow, USING_NATIVE as _RISK_WINDOW_NATIVE
from ..utils.security import decode_token
from bson import ObjectId
from fastapi import HTTPException

log = logging.getLogger("tessera.streaming_risk")
router = APIRouter()


# --- WS message schemas --------------------------------------------------

class _SegmentMsg(BaseModel):
    type: str  # "segment"
    text: str
    start_sec: Optional[float] = None
    end_sec: Optional[float] = None
    # Whisper-detected language code for this chunk. Drives which
    # C-SSRS lexicon the streaming scanner uses. None / unknown ->
    # the scan keeps the current language (English by default).
    lang: Optional[str] = None


# --- Close codes (RFC 6455 4000-4999 are app-defined) --------------------

_CLOSE_UNAUTHORIZED = 4401
_CLOSE_FORBIDDEN_CONSENT = 4403
_CLOSE_NOT_FOUND = 4404
_CLOSE_BAD_PROTOCOL = 4400
_CLOSE_INTERNAL = 4500


def _hit_event(hit, scan_now) -> dict:
    """Serialize a new RiskHit + the current overall scan state.

    Including the overall snapshot on every hit lets the client render
    an immediate banner ("severity bumped to imminent because plan_means
    co-occurred with active ideation") without a second round-trip.
    """
    return {
        "type": "hit",
        "phrase": hit.phrase,
        "category": hit.category,
        "severity": hit.severity,
        "context": hit.context,
        "start": hit.start,
        "end": hit.end,
        "segment_start_sec": hit.segment_start_sec,
        "segment_end_sec": hit.segment_end_sec,
        "overall_severity": scan_now.overall_severity,
        "overall_label": scan_now.overall_label,
    }


def _scan_to_persisted(scan) -> dict:
    """Persist-ready dict for the cumulative streaming scan."""
    return scan.to_dict()


async def _authenticate(token: Optional[str]) -> Optional[str]:
    """Return user_id or None. Never raises — caller closes the WS."""
    if not token:
        return None
    try:
        payload = decode_token(token)
    except HTTPException:
        return None
    return payload.get("sub")


async def _load_session(db, session_id: str, user_id: str) -> Optional[dict]:
    """Sessions are keyed by ObjectId — use the repo so the string→ObjectId
    conversion matches what /transcribe and /sessions/{id} already do."""
    return await SessionRepository().get(session_id, user_id)


def _to_object_id(sid: str) -> Optional[ObjectId]:
    try:
        return ObjectId(sid)
    except Exception:  # noqa: BLE001
        return None


@router.websocket("/sessions/{session_id}/risk-stream")
async def risk_stream(websocket: WebSocket, session_id: str, token: Optional[str] = None) -> None:
    """Live risk-language surveillance over a session's transcript stream.

    The client transcribes audio (via the existing /transcribe POST per
    chunk, browser-side Whisper, or — in phase 1.2b — a parallel binary
    PCM stream on this same WebSocket) and forwards transcript segments
    here as JSON. We run them through StreamingRiskScan and push hits
    + cumulative-overall back as they happen.
    """
    user_id = await _authenticate(token)
    if not user_id:
        await websocket.close(code=_CLOSE_UNAUTHORIZED, reason="invalid or missing token")
        return

    db = get_db()
    doc = await _load_session(db, session_id, user_id)
    if doc is None:
        await websocket.close(code=_CLOSE_NOT_FOUND, reason="session not found")
        return

    consent = doc.get("consent") or {}
    if not (consent.get("audio_consent") and consent.get("recording_consent")):
        await websocket.close(
            code=_CLOSE_FORBIDDEN_CONSENT,
            reason="audio_consent + recording_consent required",
        )
        return

    await websocket.accept()
    await websocket.send_json({"type": "connected", "session_id": session_id})

    scan = StreamingRiskScan()
    # 5 minute window with severity tier counters. We emit an
    # "escalation" event when the active-or-higher hit rate jumps in
    # the second half of the window vs the first half — the "spiraling"
    # pattern the per-hit events alone can't surface.
    window = RiskWindow(window_sec=300.0)
    _ESCALATION_SLOPE_THRESHOLD = 2.0  # +2 hits/min in second half
    _last_escalation_emitted_at: float = -1.0
    persisted_segments = 0
    log.info("streaming_risk: backend=%s", "native" if _RISK_WINDOW_NATIVE else "python")

    try:
        while True:
            try:
                msg = await websocket.receive_json()
            except WebSocketDisconnect:
                break
            except ValueError:
                await websocket.send_json({
                    "type": "error",
                    "code": "bad_json",
                    "message": "expected a JSON object",
                })
                continue

            mtype = msg.get("type") if isinstance(msg, dict) else None
            if mtype == "ping":
                await websocket.send_json({"type": "pong"})
                continue
            if mtype == "end":
                break
            if mtype != "segment":
                await websocket.send_json({
                    "type": "error",
                    "code": "unknown_type",
                    "message": f"unknown message type: {mtype!r}",
                })
                continue

            try:
                seg = _SegmentMsg(**msg)
            except ValidationError as exc:
                await websocket.send_json({
                    "type": "error",
                    "code": "schema",
                    "message": exc.errors()[0]["msg"] if exc.errors() else "bad segment",
                })
                continue

            # Whisper-style joining: prepend a single space so words from
            # adjacent segments don't fuse ("killmyself" was a real bug
            # in early testing). Strip leading whitespace on the joined
            # buffer's own internal logic.
            chunk = seg.text if scan.transcript == "" else " " + seg.text
            # Switch lexicon if Whisper detected a different language for
            # this chunk. set_lang() is a no-op for unknown codes.
            if seg.lang:
                scan.set_lang(seg.lang)
            new_hits = scan.feed(chunk, seg.start_sec, seg.end_sec)
            persisted_segments += 1

            if new_hits:
                scan_now = scan.current_scan()
                # Feed new hits into the sliding window so escalation
                # detection is decoupled from individual hit severity.
                now_sec = float(seg.end_sec or seg.start_sec or 0.0)
                for h in new_hits:
                    window.add(h.segment_start_sec or now_sec, h.severity)
                    await websocket.send_json(_hit_event(h, scan_now))

                # Check whether the rate of high-severity hits is
                # accelerating. Throttle escalation events to one per
                # 30 s so a sustained spike doesn't spam the UI.
                slope = window.escalation_slope(min_severity=3, now_sec=now_sec)
                if (slope >= _ESCALATION_SLOPE_THRESHOLD
                        and (now_sec - _last_escalation_emitted_at) > 30.0):
                    await websocket.send_json({
                        "type": "escalation",
                        "slope_per_min": slope,
                        "high_sev_count_in_window": window.count_at_least(3),
                        "window_sec": window.window_sec,
                        "now_sec": now_sec,
                    })
                    _last_escalation_emitted_at = now_sec
                # Persist hits + current cumulative scan to the session
                # document so it survives a WS reconnect / disconnect.
                oid = _to_object_id(session_id)
                if oid is None:
                    continue
                try:
                    await db.sessions.update_one(
                        {"_id": oid, "user_id": user_id},
                        {
                            "$push": {
                                "streaming_risk_hits": {
                                    "$each": [h.__dict__ for h in new_hits],
                                }
                            },
                            "$set": {
                                "streaming_risk_scan": _scan_to_persisted(scan_now),
                            },
                        },
                    )
                except Exception:  # noqa: BLE001
                    # Never let a DB write hiccup kill an active safety
                    # surveillance stream — the client already has the
                    # hit in hand and the post-session batch scan is a
                    # second source of truth.
                    log.exception("streaming_risk: failed to persist hits")

    except Exception:  # noqa: BLE001
        log.exception("streaming_risk: unexpected error in WS loop")
        try:
            await websocket.close(code=_CLOSE_INTERNAL, reason="internal error")
        except Exception:  # noqa: BLE001
            pass
        return

    # Clean end — send a final summary and close.
    final = scan.current_scan()
    try:
        await websocket.send_json({
            "type": "ended",
            "summary": _scan_to_persisted(final),
            "segments_received": persisted_segments,
        })
        await websocket.close()
    except Exception:  # noqa: BLE001
        pass


# --- Pure helpers exported for unit tests --------------------------------
# Tests import these directly so they don't need a live WebSocket.
__all__ = ["router", "_hit_event", "_scan_to_persisted", "StreamingRiskScan"]
