import React, { useCallback, useEffect, useRef, useState } from 'react';
import { useNavigate, useSearchParams } from 'react-router-dom';
import Webcam from 'react-webcam';
import ConsentGate from '../components/ConsentGate';
import EmotionTimeline from '../components/EmotionTimeline';
import { api } from '../api/client';

const SAMPLE_EVERY_MS = 2000;
const VIDEO_CONSTRAINTS = { width: 480, height: 480, facingMode: 'user' };

function dataUrlToBlob(dataUrl) {
  return fetch(dataUrl).then((r) => r.blob());
}

function consentReady(consent, audioEnabled) {
  if (!consent.recording_consent) return false;
  if (!consent.clinician_attestation) return false;
  if (audioEnabled && !consent.audio_consent) return false;
  return true;
}

/**
 * Telehealth session recorder with consent-gated audio capture.
 *
 * Flow:
 *   1. Clinician confirms consent (recording, audio-if-enabled, attestation).
 *   2. Clinician clicks Start. Webcam frames sampled every 2s + Claude /predict.
 *   3. If audio enabled, MediaRecorder captures a single audio track.
 *   4. End session → POST /sessions with frames + consent block.
 *   5. If audio was captured, upload to /sessions/{id}/transcribe.
 *   6. Navigate to the session detail page.
 */
export default function SessionRecord() {
  const navigate = useNavigate();
  const [searchParams] = useSearchParams();
  const presetClientId = searchParams.get('client_id') || '';

  const webcamRef = useRef(null);
  const intervalRef = useRef(null);
  const audioRecorderRef = useRef(null);
  const audioChunksRef = useRef([]);
  const audioStreamRef = useRef(null);

  const [label, setLabel] = useState('');
  const [notes, setNotes] = useState('');
  const [clients, setClients] = useState([]);
  const [clientId, setClientId] = useState(presetClientId);
  const [recording, setRecording] = useState(false);
  const [frames, setFrames] = useState([]);
  const [startedAt, setStartedAt] = useState(null);
  const [error, setError] = useState(null);
  const [saving, setSaving] = useState(false);

  const [audioEnabled, setAudioEnabled] = useState(false);
  const [consent, setConsent] = useState({
    recording_consent: false,
    audio_consent: false,
    clinician_attestation: false,
    jurisdiction: '',
  });

  useEffect(() => {
    api.listClients()
      .then((d) => setClients(d.items || []))
      .catch(() => { /* clients are optional */ });
  }, []);

  // turning audio off resets the audio-consent checkbox
  useEffect(() => {
    if (!audioEnabled) {
      setConsent((c) => ({ ...c, audio_consent: false }));
    }
  }, [audioEnabled]);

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

  async function startAudioCapture() {
    if (!audioEnabled) return;
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error('Audio recording is not supported in this browser.');
    }
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    audioStreamRef.current = stream;
    audioChunksRef.current = [];
    const mr = new MediaRecorder(stream, { mimeType: 'audio/webm' });
    mr.ondataavailable = (e) => {
      if (e.data && e.data.size > 0) audioChunksRef.current.push(e.data);
    };
    mr.start();
    audioRecorderRef.current = mr;
  }

  function stopAudioCapture() {
    return new Promise((resolve) => {
      const mr = audioRecorderRef.current;
      if (!mr) {
        resolve(null);
        return;
      }
      mr.onstop = () => {
        const blob = new Blob(audioChunksRef.current, { type: 'audio/webm' });
        audioRecorderRef.current = null;
        audioChunksRef.current = [];
        if (audioStreamRef.current) {
          audioStreamRef.current.getTracks().forEach((t) => t.stop());
          audioStreamRef.current = null;
        }
        resolve(blob.size > 0 ? blob : null);
      };
      try { mr.stop(); } catch (_) { resolve(null); }
    });
  }

  async function handleStart() {
    if (!label.trim()) {
      setError('Add a label first (e.g. patient pseudonym + date).');
      return;
    }
    if (!consentReady(consent, audioEnabled)) {
      setError('Confirm the consent boxes above before starting the session.');
      return;
    }
    setError(null);
    setFrames([]);
    setStartedAt(Date.now());
    try {
      await startAudioCapture();
    } catch (e) {
      setError(`Could not start audio capture: ${e.message}`);
      return;
    }
    setRecording(true);
  }

  async function handleEnd() {
    setRecording(false);
    if (intervalRef.current) clearInterval(intervalRef.current);
    const audioBlob = await stopAudioCapture();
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
        consent,
        started_at: new Date(startedAt).toISOString(),
        ended_at: ended.toISOString(),
        frames,
      };
      const saved = await api.createSession(payload);
      // upload audio (if any). Best-effort: navigate to detail even if STT fails;
      // user can re-run from the session detail page.
      if (audioBlob) {
        try {
          await api.transcribeSession(saved.id, audioBlob);
        } catch (e) {
          console.warn('transcription failed (will be available on session page):', e.message);
        }
      }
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

  const startDisabled = recording || saving || !consentReady(consent, audioEnabled);

  return (
    <section className="session-record">
      <h2>New session</h2>
      <p className="muted-label">
        Captures one webcam frame every 2 seconds and (optionally) records
        audio for local Whisper transcription. Audio bytes are deleted on
        the server immediately after STT; only the transcript is retained.
      </p>

      <ConsentGate
        consent={consent}
        onChange={setConsent}
        audioEnabled={audioEnabled}
        onAudioToggle={setAudioEnabled}
      />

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
          <p>Audio: <strong>{audioEnabled ? 'recording' : 'off'}</strong></p>
          {recording ? (
            <button type="button" className="danger-btn" onClick={handleEnd} disabled={saving}>
              {saving ? 'Saving…' : 'End session'}
            </button>
          ) : (
            <button type="button" onClick={handleStart} disabled={startDisabled}>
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
