/**
 * Streaming risk surveillance — WebSocket client.
 *
 * Connects to /api/v1/telehealth/sessions/{id}/risk-stream and emits
 * events from the server back through user-supplied callbacks. Designed
 * to be UI-framework-agnostic so the same client could drive an
 * adolescent-module surveillance view later.
 *
 * Wire protocol matches backend/app/routers/streaming_risk.py.
 *
 * Reconnect strategy: not aggressive. The clinician needs to know if
 * surveillance has stopped; silently reconnecting could give a false
 * sense of safety. We surface `onClose` and let the UI decide.
 */
import { getToken } from '../api/client';

function deriveWsBase() {
  // BASE in api/client.js is "https://.../api/v1". The WS endpoint lives
  // under the same prefix, just with ws:// or wss:// scheme.
  const httpBase = process.env.REACT_APP_API_BASE_URL || 'http://localhost:8000/api/v1';
  if (httpBase.startsWith('https://')) return 'wss://' + httpBase.slice('https://'.length);
  if (httpBase.startsWith('http://')) return 'ws://' + httpBase.slice('http://'.length);
  return httpBase;
}

export class StreamingRiskClient {
  constructor({ sessionId, onConnected, onHit, onEnded, onError, onClose } = {}) {
    this.sessionId = sessionId;
    this.onConnected = onConnected || (() => {});
    this.onHit = onHit || (() => {});
    this.onEnded = onEnded || (() => {});
    this.onError = onError || (() => {});
    this.onClose = onClose || (() => {});
    this.ws = null;
    this._closedByUs = false;
  }

  connect() {
    const token = getToken();
    if (!token) {
      this.onError({ code: 'no_token', message: 'Not authenticated' });
      return Promise.reject(new Error('Not authenticated'));
    }
    const base = deriveWsBase();
    // session_id is path-segment-safe (UUID/ObjectId) so no encoding needed;
    // token IS encoded for safety.
    const url = `${base}/telehealth/sessions/${this.sessionId}/risk-stream?token=${encodeURIComponent(token)}`;
    return new Promise((resolve, reject) => {
      let opened = false;
      const ws = new WebSocket(url);
      this.ws = ws;
      ws.onopen = () => { opened = true; };
      ws.onmessage = (ev) => {
        let msg;
        try { msg = JSON.parse(ev.data); } catch (_) { return; }
        switch (msg.type) {
          case 'connected':
            this.onConnected(msg);
            resolve();
            break;
          case 'hit':
            this.onHit(msg);
            break;
          case 'ended':
            this.onEnded(msg);
            break;
          case 'error':
            this.onError(msg);
            break;
          default:
            // pong, ack, future event types — ignore for now
            break;
        }
      };
      ws.onerror = () => {
        if (!opened) reject(new Error('WebSocket failed to open'));
        this.onError({ code: 'ws_error', message: 'WebSocket transport error' });
      };
      ws.onclose = (ev) => {
        this.ws = null;
        this.onClose({ code: ev.code, reason: ev.reason, byUs: this._closedByUs });
      };
    });
  }

  /**
   * Send a transcript segment for live risk scanning.
   * @param {string} text
   * @param {number} startSec
   * @param {number} endSec
   * @param {string} [lang] Whisper-detected language code (e.g. "en", "es").
   *   Backend uses this to switch C-SSRS lexicons mid-stream — adolescents
   *   in bilingual households often code-switch.
   * @returns {boolean} true if sent, false if the socket isn't open
   */
  sendSegment(text, startSec, endSec, lang) {
    if (!this.ws || this.ws.readyState !== WebSocket.OPEN) return false;
    if (!text || !text.trim()) return false;
    this.ws.send(JSON.stringify({
      type: 'segment',
      text,
      start_sec: startSec,
      end_sec: endSec,
      lang: lang || undefined,
    }));
    return true;
  }

  ping() {
    if (!this.ws || this.ws.readyState !== WebSocket.OPEN) return false;
    this.ws.send(JSON.stringify({ type: 'ping' }));
    return true;
  }

  close() {
    this._closedByUs = true;
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      try { this.ws.send(JSON.stringify({ type: 'end' })); } catch (_) {}
      try { this.ws.close(); } catch (_) {}
    }
    this.ws = null;
  }
}

// Severity tiers — matches backend _SEVERITY_LABEL.
export const SEVERITY = {
  0: { label: 'none', color: '#9ca3af' },
  1: { label: 'risk', color: '#f59e0b' },
  2: { label: 'passive', color: '#f97316' },
  3: { label: 'active', color: '#dc2626' },
  4: { label: 'imminent', color: '#7f1d1d' },
};
