import React, { useCallback, useEffect, useRef, useState } from 'react';
import { useNavigate, useSearchParams } from 'react-router-dom';
import Webcam from 'react-webcam';
import AdolescentAgeGate from '../components/AdolescentAgeGate';
import AdolescentConsent from '../components/AdolescentConsent';
import { adolescent } from '../api';

const SAMPLE_EVERY_MS = 2000;
const VIDEO_CONSTRAINTS = { width: 480, height: 480, facingMode: 'user' };

// Voice prompts in English and Spanish. The counselor picks the
// active language before starting; the same three constructs are
// elicited either way so the downstream voice paralinguistic model
// receives a comparable signal (the model is trained on bilingual
// corpora — see ml/adolescent/colab_train_voice_es.ipynb).
const VOICE_PROMPTS_BY_LANG = {
  en: [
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
  ],
  es: [
    {
      id: 'p1',
      title: 'Inicio abierto',
      body: 'Cuéntame un poco sobre cómo te ha ido esta última semana. ¿Hubo algo que te haya marcado — bueno o difícil?',
      target_sec: 45,
    },
    {
      id: 'p2',
      title: 'Escuela y amistades',
      body: '¿Cómo van las cosas en la escuela ahora — las clases, los amigos, la parte social? ¿Qué te resulta fácil y qué te agota?',
      target_sec: 45,
    },
    {
      id: 'p3',
      title: 'Apoyos y fortalezas',
      body: 'Cuando algo se te hace difícil, ¿quién o qué te ayuda? ¿Qué haces tú que de verdad funciona, aunque sea un poco?',
      target_sec: 30,
    },
  ],
};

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
  // Counselor-selected language for the voice prompts. ?lang=es opens
  // the Spanish prompt set (clinically equivalent — same three
  // constructs elicited). Defaults to English.
  const [searchParams] = useSearchParams();
  const langParam = (searchParams.get('lang') || 'en').toLowerCase();
  const screeningLang = VOICE_PROMPTS_BY_LANG[langParam] ? langParam : 'en';
  const prompts = VOICE_PROMPTS_BY_LANG[screeningLang];
  const webcamRef = useRef(null);
  const intervalRef = useRef(null);
  const recordingRef = useRef(false);
  const screeningIdRef = useRef(null);
  const promptTimerRef = useRef(null);
  const cycleAbortRef = useRef(false);
  const frameFailRef = useRef(0);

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
  const [voiceState, setVoiceState] = useState('idle'); // 'idle' | 'recording' | 'uploading'
  const [promptElapsed, setPromptElapsed] = useState(0);
  const [enableExercises, setEnableExercises] = useState(true);

  const audioRecorderRef = useRef(null);
  const audioChunksRef = useRef([]);
  const audioStreamRef = useRef(null);
  const startedAtRef = useRef(null);

  // Cleanup on unmount
  useEffect(() => () => {
    cycleAbortRef.current = true;
    if (intervalRef.current) clearInterval(intervalRef.current);
    if (promptTimerRef.current) clearTimeout(promptTimerRef.current);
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
      frameFailRef.current = 0;
      setFrameCount((c) => c + 1);
    } catch (e) {
      // Surface persistent network issues — don't silently swallow.
      frameFailRef.current += 1;
      console.warn('frame capture failed:', e.message);
      if (frameFailRef.current === 5) {
        setError('Frame capture is failing — check your connection. The session is still running but no data is being saved.');
      }
    }
  }, []);

  function releaseMic() {
    if (audioStreamRef.current) {
      audioStreamRef.current.getTracks().forEach((t) => t.stop());
      audioStreamRef.current = null;
    }
  }

  async function uploadVoiceWithRetry(id, blob, promptIndex, maxAttempts = 3) {
    // Backend can briefly go unhealthy mid-session (Whisper STT eats
    // CPU/RAM, MongoDB write hiccups, etc.). Retry with exponential
    // backoff before declaring the response lost.
    let lastError;
    for (let attempt = 1; attempt <= maxAttempts; attempt += 1) {
      try {
        const updated = await adolescent.appendVoice(id, blob);
        if (attempt > 1) {
          console.info(`voice prompt ${promptIndex + 1} succeeded on attempt ${attempt}`);
        }
        return updated;
      } catch (e) {
        lastError = e;
        console.warn(
          `voice prompt ${promptIndex + 1} attempt ${attempt}/${maxAttempts} failed: ${e.message}`,
        );
        if (attempt < maxAttempts) {
          // 2s, 4s backoff
          await new Promise((r) => setTimeout(r, 2000 * attempt));
        }
      }
    }
    throw lastError;
  }

  async function recordOnePrompt(promptIndex) {
    return new Promise((resolve) => {
      if (!audioStreamRef.current || cycleAbortRef.current) { resolve(); return; }
      audioChunksRef.current = [];
      const mr = new MediaRecorder(audioStreamRef.current, { mimeType: 'audio/webm' });
      const targetSec = prompts[promptIndex]?.target_sec || 30;

      mr.ondataavailable = (e) => {
        if (e.data && e.data.size > 0) audioChunksRef.current.push(e.data);
      };
      mr.onstop = async () => {
        if (promptTimerRef.current) {
          clearInterval(promptTimerRef.current);
          promptTimerRef.current = null;
        }
        const blob = new Blob(audioChunksRef.current, { type: 'audio/webm' });
        audioRecorderRef.current = null;
        audioChunksRef.current = [];
        if (blob.size > 0 && screeningIdRef.current && !cycleAbortRef.current) {
          setVoiceState('uploading');
          try {
            const updated = await uploadVoiceWithRetry(
              screeningIdRef.current, blob, promptIndex,
            );
            setScreening(updated);
          } catch (e) {
            console.warn('voice upload exhausted retries:', e.message);
            setError(
              `Response for question ${promptIndex + 1} couldn't be saved `
              + `after 3 attempts (${e.message}). The rest of the session `
              + `will continue.`,
            );
          }
        }
        setVoiceState('idle');
        resolve();
      };

      audioRecorderRef.current = mr;
      setVoiceState('recording');
      setPromptElapsed(0);
      mr.start();

      // Tick every second so the UI shows progress; auto-stop at target.
      const startedTs = Date.now();
      promptTimerRef.current = setInterval(() => {
        const elapsed = Math.floor((Date.now() - startedTs) / 1000);
        setPromptElapsed(elapsed);
        if (elapsed >= targetSec) {
          try { mr.stop(); } catch { /* already stopped */ }
        }
      }, 1000);
    });
  }

  async function recordVoicePromptCycle() {
    for (let i = 0; i < prompts.length; i += 1) {
      if (cycleAbortRef.current || !recordingRef.current) break;
      setCurrentPrompt(i);
      // eslint-disable-next-line no-await-in-loop
      await recordOnePrompt(i);
    }
    releaseMic();
    if (recordingRef.current && !cycleAbortRef.current) {
      finishCapture();
    }
  }

  function skipPrompt() {
    if (promptTimerRef.current) {
      clearInterval(promptTimerRef.current);
      promptTimerRef.current = null;
    }
    try { audioRecorderRef.current?.stop(); } catch { /* already stopped */ }
  }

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
      cycleAbortRef.current = false;
      frameFailRef.current = 0;
      setPhase('capturing');

      // ① Start face-frame loop.
      intervalRef.current = setInterval(captureFrame, SAMPLE_EVERY_MS);

      // ② Acquire mic ONCE for the whole session.
      try {
        audioStreamRef.current = await navigator.mediaDevices.getUserMedia({ audio: true });
      } catch (e) {
        setError(`Microphone blocked: ${e.message}. Video frames will still be captured.`);
        return;  // run video-only
      }

      // ③ Kick off the voice-prompt cycle asynchronously.
      recordVoicePromptCycle();
    } catch (e) {
      setError(e.message);
    }
  }

  async function finishCapture() {
    cycleAbortRef.current = true;
    recordingRef.current = false;
    if (intervalRef.current) { clearInterval(intervalRef.current); intervalRef.current = null; }
    if (promptTimerRef.current) { clearInterval(promptTimerRef.current); promptTimerRef.current = null; }
    try { audioRecorderRef.current?.stop(); } catch { /* already stopped */ }
    releaseMic();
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
            {phase === 'capturing' && (() => {
              const target = prompts[currentPrompt]?.target_sec || 30;
              const pct = Math.min(100, Math.round((promptElapsed / target) * 100));
              return (
                <>
                  <h3>
                    Question {currentPrompt + 1} of {prompts.length}
                  </h3>
                  {prompts[currentPrompt] && (
                    <>
                      <p style={{ marginTop: 4 }}>
                        <strong>{prompts[currentPrompt].title}</strong>
                      </p>
                      <p style={{ color: 'var(--ink-2)' }}>
                        "{prompts[currentPrompt].body}"
                      </p>
                    </>
                  )}
                  <div className="prompt-progress" aria-label="recording progress">
                    <div className="prompt-progress-bar" style={{ width: `${pct}%` }} />
                  </div>
                  <p className="fine-print" style={{ marginTop: 4 }}>
                    {voiceState === 'recording' && (
                      <>● Listening — {promptElapsed}s of ~{target}s</>
                    )}
                    {voiceState === 'uploading' && <>Saving response…</>}
                    {voiceState === 'idle' && <>Getting ready…</>}
                  </p>
                  <div style={{ display: 'flex', flexDirection: 'column', gap: 8, marginTop: 12 }}>
                    <button
                      type="button"
                      className="secondary-btn"
                      onClick={skipPrompt}
                      disabled={voiceState !== 'recording'}
                    >
                      I'm done with this question →
                    </button>
                    <button type="button" className="ghost-btn" onClick={finishCapture}>
                      End session
                    </button>
                  </div>
                  <p className="fine-print" style={{ marginTop: 12 }}>
                    Frames captured: <strong>{frameCount}</strong> · Responses recorded:{' '}
                    <strong>{screening?.voice_clips?.length || 0}</strong>
                  </p>
                </>
              );
            })()}

            {phase === 'review' && (
              <>
                <h3>Session complete</h3>
                <p style={{ color: 'var(--ink-2)', marginTop: 4 }}>
                  Frames captured: <strong>{frameCount}</strong> · Responses
                  recorded: <strong>{screening?.voice_clips?.length || 0}</strong>
                </p>
                <label className="consent-row" style={{ padding: '6px 0', marginTop: 12 }}>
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

            {error && <p className="error-message" role="alert" style={{ marginTop: 8 }}>{error}</p>}
          </div>
        </div>
      )}
    </section>
  );
}
