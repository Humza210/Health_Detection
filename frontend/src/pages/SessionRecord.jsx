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

function missingPrereqs(consent, audioEnabled, label) {
  const missing = [];
  if (!label.trim()) missing.push('add a session label');
  if (!consent.recording_consent) missing.push('confirm webcam consent');
  if (!consent.clinician_attestation) missing.push('confirm clinician attestation');
  if (audioEnabled && !consent.audio_consent) missing.push('confirm audio consent');
  return missing;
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
  // Set true the moment End is clicked. captureOne checks this and
  // refuses to append a frame if the response lands AFTER the session
  // ended — without it, in-flight /predict calls keep streaming new
  // entries into the timeline after the user thinks recording stopped,
  // which feels like a "lag" and also miscounts frames.
  const endedRef = useRef(false);
  // Mirror of `recording` for synchronous reads inside async callbacks.
  const recordingRef = useRef(false);
  // Set of in-flight /predict promises. handleEnd waits for these
  // (with a timeout) before deciding what to save — otherwise a click
  // 1s before the first response would lose the frame.
  const inFlightRef = useRef(new Set());
  // Mirror of the `frames` state so handleEnd can read the LATEST value
  // after awaiting in-flight predicts — the closure value of `frames`
  // captured at the moment handleEnd was called is stale by then.
  const framesRef = useRef([]);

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
  const [transcriptionAvailable, setTranscriptionAvailable] = useState(true);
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
    api.sessionsConfig()
      .then((cfg) => {
        if (!cfg.transcription_enabled) {
          setTranscriptionAvailable(false);
          setAudioEnabled(false);
        }
      })
      .catch(() => { /* default: assume transcription available */ });
  }, []);

  // Keep framesRef in sync with state so handleEnd's post-wait read sees
  // any late frames that landed during its 8s grace.
  useEffect(() => { framesRef.current = frames; }, [frames]);

  // turning audio off resets the audio-consent checkbox
  useEffect(() => {
    if (!audioEnabled) {
      setConsent((c) => ({ ...c, audio_consent: false }));
    }
  }, [audioEnabled]);

  const captureOne = useCallback(async (sessionStart) => {
    if (!webcamRef.current) return;
    if (endedRef.current || !recordingRef.current) return;
    const dataUrl = webcamRef.current.getScreenshot();
    if (!dataUrl) return;

    // Wrap the network call in a tracked promise so handleEnd can await
    // in-flight predicts before deciding whether to save.
    const promise = (async () => {
      try {
        const blob = await dataUrlToBlob(dataUrl);
        const pred = await api.predict(blob);
        // The session may have ended between dispatch and response.
        // If endedRef is now true, handleEnd is waiting for us — append
        // the frame so it counts toward the save, then bail.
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
        setError((cur) => (cur ? null : cur));
      } catch (e) {
        console.warn('frame capture failed:', e.message);
        setError(`Last frame failed: ${e.message}`);
      }
    })();

    inFlightRef.current.add(promise);
    promise.finally(() => inFlightRef.current.delete(promise));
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
    const missing = missingPrereqs(consent, audioEnabled, label);
    if (missing.length > 0) {
      setError(`Cannot start — please: ${missing.join(', ')}.`);
      return;
    }
    setError(null);
    setFrames([]);
    setStartedAt(Date.now());
    endedRef.current = false;
    recordingRef.current = true;

    // Try audio if enabled, but DON'T block the whole session on audio
    // failure — fall back to video-only and warn. The most common failure
    // here is mic permission denied or an unsupported MediaRecorder mimeType.
    if (audioEnabled) {
      try {
        await startAudioCapture();
      } catch (e) {
        console.warn('audio capture failed; continuing video-only:', e);
        setError(
          `Audio could not be captured (${e.message}). Continuing with video only — ` +
          `the session will still record emotion data.`,
        );
        // continue — do not return
      }
    }
    setRecording(true);
  }

  async function handleEnd() {
    // Step 1 — stop scheduling new captures + flip refs synchronously so
    // captureOne refuses any new screenshots. We DO let already-dispatched
    // predicts complete (their frames count toward the save).
    endedRef.current = true;
    recordingRef.current = false;
    setRecording(false);
    if (intervalRef.current) {
      clearInterval(intervalRef.current);
      intervalRef.current = null;
    }
    setSaving(true);
    setError(null);

    // Step 2 — wait for in-flight predicts to settle (or 8s timeout).
    // Otherwise clicking End within ~1s of Start would lose the first
    // few frames that haven't returned yet.
    const inFlight = Array.from(inFlightRef.current);
    if (inFlight.length > 0) {
      await Promise.race([
        Promise.allSettled(inFlight),
        new Promise((r) => setTimeout(r, 8000)),
      ]);
    }

    // Step 3 — finalise audio.
    const audioBlob = await stopAudioCapture();

    // Step 4 — save. We allow zero-frame sessions: the clinician's notes
    // and any audio transcript still have value, and refusing the save
    // would silently throw away whatever was captured.
    const finalFrames = framesRef.current;
    try {
      const ended = new Date();
      const payload = {
        label,
        notes: notes || null,
        client_id: clientId || null,
        consent,
        started_at: new Date(startedAt).toISOString(),
        ended_at: ended.toISOString(),
        frames: finalFrames,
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

  // Tick once a second while recording so the elapsed counter actually moves
  // (frames only arrive every 2s; the older code only re-rendered when a
  // frame landed, so the counter appeared stuck at 0 for the first 2s).
  const [tick, setTick] = useState(0);
  useEffect(() => {
    if (!recording) return undefined;
    const t = setInterval(() => setTick((n) => n + 1), 1000);
    return () => clearInterval(t);
  }, [recording]);

  // tick is referenced so React re-renders the elapsed counter each second
  // while recording. Value itself is unused.
  void tick;
  const elapsedSec = startedAt && recording
    ? Math.floor((Date.now() - startedAt) / 1000)
    : (startedAt && frames.length > 0 ? Math.floor((frames[frames.length - 1].timestamp_ms) / 1000) : 0);

  const missing = missingPrereqs(consent, audioEnabled, label);
  const startDisabled = recording || saving || missing.length > 0;

  return (
    <section className="session-record">
      <div className="page-header">
        <div>
          <p className="breadcrumb">
            <a href="/sessions" onClick={(e) => { e.preventDefault(); navigate('/sessions'); }}>Sessions</a>
            <span className="sep">/</span>
            <span>New</span>
          </p>
          <h2>New session</h2>
          <p className="page-sub">
            Webcam sampled every 2 seconds for affect; audio (if consented) is
            captured continuously, transcribed locally, and discarded. Only the
            transcript text is retained.
          </p>
        </div>
        {recording && (
          <span className="risk-sev active" aria-live="polite" style={{ alignSelf: 'flex-end' }}>
            ● Recording · {elapsedSec}s
          </span>
        )}
      </div>

      <ConsentGate
        consent={consent}
        onChange={setConsent}
        audioEnabled={audioEnabled}
        onAudioToggle={setAudioEnabled}
        transcriptionAvailable={transcriptionAvailable}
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
          <h3>Live status</h3>
          <p>Frames: <strong>{frames.length}</strong></p>
          <p>Elapsed: <strong>{elapsedSec}s</strong></p>
          <p>Audio: <strong>{audioEnabled ? (recording ? 'recording' : 'armed') : 'off'}</strong></p>
          <div style={{ marginTop: 14 }}>
            {recording ? (
              <button type="button" className="danger-btn" onClick={handleEnd} disabled={saving} style={{ width: '100%' }}>
                End session
              </button>
            ) : saving ? (
              <button type="button" className="primary-btn" disabled style={{ width: '100%' }}>
                Saving session…
              </button>
            ) : (
              <button type="button" className="primary-btn" onClick={handleStart} disabled={startDisabled} style={{ width: '100%' }}>
                Start session
              </button>
            )}
          </div>
          {!recording && !saving && missing.length > 0 && (
            <p className="fine-print" style={{ marginTop: 10 }}>
              <strong style={{ color: 'var(--ink-2)' }}>To enable:</strong> {missing.join(' · ')}.
            </p>
          )}
          {error && <p className="error-message" role="alert" style={{ marginTop: 10 }}>{error}</p>}
        </div>
      </div>

      {frames.length > 0 && (
        <div className="timeline-wrap">
          <p className="muted-label">Live emotion timeline</p>
          <EmotionTimeline frames={frames} height={200} />
        </div>
      )}
    </section>
  );
}
