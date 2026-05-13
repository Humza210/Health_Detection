import React, { useCallback, useEffect, useRef, useState } from 'react';
import { useNavigate, useSearchParams } from 'react-router-dom';
import Webcam from 'react-webcam';
import EmotionTimeline from '../components/EmotionTimeline';
import { api } from '../api/client';

const SAMPLE_EVERY_MS = 2000;
const VIDEO_CONSTRAINTS = { width: 480, height: 480, facingMode: 'user' };

function dataUrlToBlob(dataUrl) {
  return fetch(dataUrl).then((r) => r.blob());
}

/**
 * Telehealth session recorder.
 *
 * Captures a webcam snapshot every 2 seconds, runs it through /predict, and
 * accumulates a frames array. At "End session" we POST the whole session
 * (label + frames) to /sessions for server-side summary + persistence.
 */
export default function SessionRecord() {
  const navigate = useNavigate();
  const [searchParams] = useSearchParams();
  const presetClientId = searchParams.get('client_id') || '';

  const webcamRef = useRef(null);
  const intervalRef = useRef(null);

  const [label, setLabel] = useState('');
  const [notes, setNotes] = useState('');
  const [clients, setClients] = useState([]);
  const [clientId, setClientId] = useState(presetClientId);
  const [recording, setRecording] = useState(false);
  const [frames, setFrames] = useState([]);
  const [startedAt, setStartedAt] = useState(null);
  const [error, setError] = useState(null);
  const [saving, setSaving] = useState(false);

  useEffect(() => {
    api.listClients()
      .then((d) => setClients(d.items || []))
      .catch(() => { /* clients are optional */ });
  }, []);

  const captureOne = useCallback(async (sessionStart) => {
    if (!webcamRef.current) return;
    const dataUrl = webcamRef.current.getScreenshot();
    if (!dataUrl) return;
    try {
      const blob = await dataUrlToBlob(dataUrl);
      const pred = await api.predict(blob);
      const ts = Date.now() - sessionStart;
      setFrames((prev) => [
        ...prev,
        {
          timestamp_ms: ts,
          emotion: pred.emotion,
          indicators: pred.indicators,
          top_emotion: pred.top_emotion,
          top_indicator: pred.top_indicator,
          indicator_confidence: pred.indicator_confidence,
          face_detected: pred.face_detected,
        },
      ]);
    } catch (e) {
      // don't abort the whole session — just log per-frame errors
      console.warn('frame capture failed:', e.message);
    }
  }, []);

  useEffect(() => {
    if (!recording) return undefined;
    const start = startedAt || Date.now();
    if (!startedAt) setStartedAt(start);
    captureOne(start);
    intervalRef.current = setInterval(() => captureOne(start), SAMPLE_EVERY_MS);
    return () => {
      if (intervalRef.current) clearInterval(intervalRef.current);
      intervalRef.current = null;
    };
  }, [recording, startedAt, captureOne]);

  function handleStart() {
    if (!label.trim()) {
      setError('Add a label first (e.g. patient pseudonym + date).');
      return;
    }
    setError(null);
    setFrames([]);
    setStartedAt(Date.now());
    setRecording(true);
  }

  async function handleEnd() {
    setRecording(false);
    if (intervalRef.current) clearInterval(intervalRef.current);
    if (frames.length === 0) {
      setError('No frames captured — try recording for a few seconds first.');
      return;
    }
    setSaving(true);
    try {
      const ended = new Date();
      const payload = {
        label,
        notes: notes || null,
        client_id: clientId || null,
        started_at: new Date(startedAt).toISOString(),
        ended_at: ended.toISOString(),
        frames,
      };
      const saved = await api.createSession(payload);
      navigate(`/sessions/${saved.id}`);
    } catch (e) {
      setError(e.message || 'Failed to save session.');
    } finally {
      setSaving(false);
    }
  }

  const elapsedSec = startedAt && recording
    ? Math.floor((Date.now() - startedAt) / 1000)
    : (startedAt && frames.length > 0 ? Math.floor((frames[frames.length - 1].timestamp_ms) / 1000) : 0);

  return (
    <section className="session-record">
      <h2>New session</h2>
      <p className="muted-label">
        Records a webcam frame every 2 seconds and analyses emotion live.
        Stop the session to save it to your sessions list.
      </p>

      <div className="session-form">
        <label>
          Client
          <select
            value={clientId}
            onChange={(e) => setClientId(e.target.value)}
            disabled={recording || saving}
          >
            <option value="">— unlinked —</option>
            {clients.map((c) => (
              <option key={c.id} value={c.id}>{c.pseudonym}</option>
            ))}
          </select>
        </label>
        <label>
          Label
          <input
            value={label}
            onChange={(e) => setLabel(e.target.value)}
            placeholder="Session 1 · 2026-05-12"
            disabled={recording || saving}
          />
        </label>
        <label className="full-row">
          Notes (optional)
          <textarea
            value={notes}
            onChange={(e) => setNotes(e.target.value)}
            placeholder="post-session notes, context, observations..."
            rows={2}
            disabled={recording || saving}
          />
        </label>
      </div>

      <div className="session-controls">
        <Webcam
          ref={webcamRef}
          audio={false}
          screenshotFormat="image/png"
          videoConstraints={VIDEO_CONSTRAINTS}
          className="webcam"
        />
        <div className="session-stats">
          <p>Captured frames: <strong>{frames.length}</strong></p>
          <p>Elapsed: <strong>{elapsedSec}s</strong></p>
          {recording ? (
            <button type="button" className="danger-btn" onClick={handleEnd} disabled={saving}>
              {saving ? 'Saving…' : 'End session'}
            </button>
          ) : (
            <button type="button" onClick={handleStart} disabled={saving}>
              Start session
            </button>
          )}
          {error && <p className="error">{error}</p>}
        </div>
      </div>

      {frames.length > 0 && (
        <div className="session-live-timeline">
          <p className="muted-label">Live emotion timeline</p>
          <EmotionTimeline frames={frames} height={200} />
        </div>
      )}
    </section>
  );
}
