import React, { useCallback, useEffect, useRef, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import Webcam from 'react-webcam';
import AdolescentAgeGate from '../components/AdolescentAgeGate';
import AdolescentConsent from '../components/AdolescentConsent';
import { adolescent } from '../api';

const SAMPLE_EVERY_MS = 2000;
const VIDEO_CONSTRAINTS = { width: 480, height: 480, facingMode: 'user' };

const VOICE_PROMPTS = [
  {
    id: 'p1',
    title: 'Open-ended check-in',
    body: 'Tell me a bit about how the past week has gone for you. Anything in particular standing out — good or hard?',
    target_sec: 45,
  },
  {
    id: 'p2',
    title: 'School + peers',
    body: 'How are things at school right now — classes, friends, the social side of it? What\'s easy, what\'s draining?',
    target_sec: 45,
  },
  {
    id: 'p3',
    title: 'Strengths and supports',
    body: 'When something is hard for you, who or what helps? What do you do that actually works, even a little?',
    target_sec: 30,
  },
];

function missingPrereqs(consent, studentPseudonym) {
  const missing = [];
  if (!studentPseudonym.trim()) missing.push('add a student pseudonym');
  if (!consent.guardian_consent) missing.push('confirm guardian consent');
  if (!consent.student_assent) missing.push('confirm student assent');
  if (!consent.counselor_attestation) missing.push('confirm counselor attestation');
  return missing;
}

function dataUrlToBlob(dataUrl) { return fetch(dataUrl).then((r) => r.blob()); }

/**
 * Counselor-facilitated adolescent screening.
 *
 * Phases:
 *   age_gate  → pre-flight face-age check; refuses sessions outside 13-18
 *   setup     → consent + student info form
 *   capturing → webcam frames sampled every 2s; voice prompts recorded
 *               one at a time and uploaded between prompts
 *   review    → preview computed result before finalising
 *   finalising → backend re-computes + locks, then redirect
 */
export default function ScreeningNew() {
  const navigate = useNavigate();
  const webcamRef = useRef(null);
  const intervalRef = useRef(null);
  const recordingRef = useRef(false);
  const screeningIdRef = useRef(null);

  const [phase, setPhase] = useState('age_gate');
  const [ageGateToken, setAgeGateToken] = useState(null);
  const [studentPseudonym, setStudentPseudonym] = useState('');
  const [gradeLevel, setGradeLevel] = useState('');
  const [notes, setNotes] = useState('');
  const [consent, setConsent] = useState({
    guardian_consent: false,
    student_assent: false,
    counselor_attestation: false,
    jurisdiction: '',
  });
  const [screening, setScreening] = useState(null);
  const [frameCount, setFrameCount] = useState(0);
  const [error, setError] = useState(null);
  const [currentPrompt, setCurrentPrompt] = useState(0);
  const [voiceState, setVoiceState] = useState('idle'); // 'idle' | 'recording' | 'uploading' | 'done'
  const [enableExercises, setEnableExercises] = useState(true);

  const audioRecorderRef = useRef(null);
  const audioChunksRef = useRef([]);
  const audioStreamRef = useRef(null);
  const startedAtRef = useRef(null);

  // Cleanup on unmount
  useEffect(() => () => {
    if (intervalRef.current) clearInterval(intervalRef.current);
    if (audioStreamRef.current) audioStreamRef.current.getTracks().forEach((t) => t.stop());
  }, []);

  const captureFrame = useCallback(async () => {
    if (!recordingRef.current || !webcamRef.current || !screeningIdRef.current) return;
    const dataUrl = webcamRef.current.getScreenshot();
    if (!dataUrl) return;
    try {
      const blob = await dataUrlToBlob(dataUrl);
      const pred = await adolescent.predictFrame(blob);
      if (!recordingRef.current) return;
      await adolescent.appendFrame(screeningIdRef.current, {
        timestamp_ms: Date.now() - startedAtRef.current,
        emotion: pred.emotion,
        top_emotion: pred.top_emotion,
        face_detected: pred.face_detected,
      });
      setFrameCount((c) => c + 1);
    } catch (e) {
      console.warn('frame capture failed:', e.message);
    }
  }, []);

  async function startScreening() {
    const missing = missingPrereqs(consent, studentPseudonym);
    if (missing.length > 0) {
      setError(`Cannot start — please: ${missing.join(', ')}.`);
      return;
    }
    setError(null);
    try {
      if (!ageGateToken) {
        setError('Age check is required before opening a screening.');
        setPhase('age_gate');
        return;
      }
      const created = await adolescent.createScreening({
        student_pseudonym: studentPseudonym.trim(),
        grade_level: gradeLevel ? Number(gradeLevel) : null,
        consent,
        notes: notes || null,
        age_gate_token: ageGateToken,
      });
      screeningIdRef.current = created.id;
      setScreening(created);
      startedAtRef.current = Date.now();
      recordingRef.current = true;
      setPhase('capturing');
      intervalRef.current = setInterval(captureFrame, SAMPLE_EVERY_MS);
    } catch (e) {
      setError(e.message);
    }
  }

  async function startVoicePrompt() {
    if (!navigator.mediaDevices?.getUserMedia) {
      setError('Audio recording is not supported in this browser.'); return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      audioStreamRef.current = stream;
      audioChunksRef.current = [];
      const mr = new MediaRecorder(stream, { mimeType: 'audio/webm' });
      mr.ondataavailable = (e) => {
        if (e.data && e.data.size > 0) audioChunksRef.current.push(e.data);
      };
      mr.start();
      audioRecorderRef.current = mr;
      setVoiceState('recording');
    } catch (e) {
      setError(`Microphone access denied: ${e.message}`);
    }
  }

  function stopVoicePrompt() {
    return new Promise((resolve) => {
      const mr = audioRecorderRef.current;
      if (!mr) { resolve(null); return; }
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
      try { mr.stop(); } catch { resolve(null); }
    });
  }

  async function uploadVoicePrompt() {
    setVoiceState('uploading');
    const blob = await stopVoicePrompt();
    if (!blob) {
      setVoiceState('idle');
      setError('No audio captured.');
      return;
    }
    try {
      const updated = await adolescent.appendVoice(screeningIdRef.current, blob);
      setScreening(updated);
      setVoiceState('done');
      // auto-advance to next prompt
      if (currentPrompt + 1 < VOICE_PROMPTS.length) {
        setCurrentPrompt((p) => p + 1);
        setVoiceState('idle');
      }
    } catch (e) {
      setError(`Voice upload failed: ${e.message}`);
      setVoiceState('idle');
    }
  }

  async function finishCapture() {
    recordingRef.current = false;
    if (intervalRef.current) { clearInterval(intervalRef.current); intervalRef.current = null; }
    setPhase('review');
  }

  async function finaliseScreening() {
    setPhase('finalising');
    try {
      const finalised = await adolescent.finalise(screeningIdRef.current, {
        notes: notes || null,
        enable_student_exercises: enableExercises,
      });
      navigate(`../${finalised.id}`);
    } catch (e) {
      setError(e.message);
      setPhase('review');
    }
  }

  const missing = missingPrereqs(consent, studentPseudonym);

  return (
    <section>
      <div className="page-header">
        <div>
          <p className="breadcrumb">
            <a href="../" onClick={(e) => { e.preventDefault(); navigate('..'); }}>Screenings</a>
            <span className="sep">/</span><span>New</span>
          </p>
          <h2>New adolescent screening</h2>
          <p className="page-sub">
            Counselor-facilitated. Webcam frames sampled every 2 s for facial
            affect; the student responds to 3 short voice prompts.
            Audio bytes are deleted after transcription — only the analysed
            features and transcript are retained.
          </p>
        </div>
        {phase === 'capturing' && (
          <span className="risk-sev active">● Live · {frameCount} frames</span>
        )}
        {phase === 'review' && (
          <span className="risk-sev passive">Awaiting finalisation</span>
        )}
      </div>

      {phase === 'age_gate' && (
        <AdolescentAgeGate
          onPass={(token) => {
            setAgeGateToken(token);
            setPhase('setup');
            setError(null);
          }}
        />
      )}

      {phase === 'setup' && (
        <>
          <AdolescentConsent consent={consent} onChange={setConsent} />
          <div className="session-form">
            <label>
              Student pseudonym
              <input
                value={studentPseudonym}
                onChange={(e) => setStudentPseudonym(e.target.value)}
                placeholder="Student A"
              />
            </label>
            <label>
              Grade
              <select value={gradeLevel} onChange={(e) => setGradeLevel(e.target.value)}>
                <option value="">—</option>
                {[6, 7, 8, 9, 10, 11, 12].map((g) => (
                  <option key={g} value={g}>{g}</option>
                ))}
              </select>
            </label>
            <label className="full-row">
              Counselor notes (optional)
              <textarea
                rows={2}
                value={notes}
                onChange={(e) => setNotes(e.target.value)}
                placeholder="Referral context, presenting concerns, observations…"
              />
            </label>
          </div>
          <div style={{ display: 'flex', gap: 8 }}>
            <button
              type="button"
              className="primary-btn"
              onClick={startScreening}
              disabled={missing.length > 0}
            >
              Begin screening
            </button>
          </div>
          {missing.length > 0 && (
            <p className="fine-print" style={{ marginTop: 8 }}>
              <strong style={{ color: 'var(--ink-2)' }}>To enable:</strong>{' '}
              {missing.join(' · ')}.
            </p>
          )}
          {error && <p className="error-message" role="alert" style={{ marginTop: 8 }}>{error}</p>}
        </>
      )}

      {(phase === 'capturing' || phase === 'review' || phase === 'finalising') && (
        <div className="session-controls">
          <Webcam
            ref={webcamRef}
            audio={false}
            screenshotFormat="image/png"
            videoConstraints={VIDEO_CONSTRAINTS}
            className="webcam"
          />
          <div className="session-stats">
            <h3>Voice prompt {currentPrompt + 1} of {VOICE_PROMPTS.length}</h3>
            {VOICE_PROMPTS[currentPrompt] && (
              <>
                <p style={{ marginTop: 4 }}>
                  <strong>{VOICE_PROMPTS[currentPrompt].title}</strong>
                </p>
                <p style={{ color: 'var(--ink-2)' }}>
                  "{VOICE_PROMPTS[currentPrompt].body}"
                </p>
                <p className="fine-print">
                  Target ~{VOICE_PROMPTS[currentPrompt].target_sec}s. Stop early if
                  the student is finished.
                </p>
              </>
            )}
            <div style={{ display: 'flex', flexDirection: 'column', gap: 8, marginTop: 10 }}>
              {phase === 'capturing' && voiceState === 'idle' && currentPrompt < VOICE_PROMPTS.length && (
                <button type="button" className="primary-btn" onClick={startVoicePrompt}>
                  Start voice prompt
                </button>
              )}
              {voiceState === 'recording' && (
                <button type="button" className="danger-btn" onClick={uploadVoicePrompt}>
                  Stop & upload
                </button>
              )}
              {voiceState === 'uploading' && (
                <button type="button" className="primary-btn" disabled>
                  Uploading & transcribing…
                </button>
              )}
              {phase === 'capturing' && currentPrompt >= VOICE_PROMPTS.length - 1 && voiceState === 'done' && (
                <button type="button" className="primary-btn" onClick={finishCapture}>
                  Finish capture
                </button>
              )}
              {phase === 'capturing' && (
                <button type="button" className="ghost-btn" onClick={finishCapture}>
                  End screening early
                </button>
              )}
              {phase === 'review' && (
                <>
                  <label className="consent-row" style={{ padding: '6px 0' }}>
                    <input
                      type="checkbox"
                      checked={enableExercises}
                      onChange={(e) => setEnableExercises(e.target.checked)}
                    />
                    <span>Surface student-facing coping exercises in the final report.</span>
                  </label>
                  <button type="button" className="primary-btn" onClick={finaliseScreening}>
                    Finalise &amp; view report
                  </button>
                </>
              )}
              {phase === 'finalising' && (
                <button type="button" className="primary-btn" disabled>
                  Finalising…
                </button>
              )}
            </div>
            <p className="fine-print" style={{ marginTop: 12 }}>
              Frames captured: <strong>{frameCount}</strong> · Voice prompts done:{' '}
              <strong>{screening?.voice_clips?.length || 0}</strong>
            </p>
            {error && <p className="error-message" role="alert" style={{ marginTop: 8 }}>{error}</p>}
          </div>
        </div>
      )}
    </section>
  );
}
