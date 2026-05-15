/**
 * Pre-flight age gate.
 *
 * Adolescent screenings are calibrated for high-school students
 * (~13-18). Before consent + screening can begin, the counselor (or
 * the student themselves) faces the webcam, the page captures 6
 * frames, and the backend's from-scratch face-age estimator decides
 * whether the visible person is in band.
 *
 * - PASS: returns a short-lived gate-pass token to the parent. The
 *   token is included in the POST /screenings payload server-side.
 * - REFUSE: shows a calm, non-accusatory message keyed off the
 *   `reason` returned by the backend ("out_of_band_old",
 *   "out_of_band_young", "no_face").
 *
 * Bypass: if the backend has `ADOLESCENT_AGE_GATE_BYPASS=1` set
 * (dev/demo mode), the endpoint returns pass=true with no actual
 * face inference, and this component happily forwards the token.
 */
import React, { useCallback, useEffect, useRef, useState } from 'react';
import { adolescent } from '../api';

const FRAMES_TO_CAPTURE = 6;
const FRAME_INTERVAL_MS = 300;        // 1.8 s total capture window
const CAPTURE_SIZE = 192;             // downscale to 192×192 client-side; backend resizes to 64×64

export default function AdolescentAgeGate({ onPass }) {
  const videoRef = useRef(null);
  const streamRef = useRef(null);
  const canvasRef = useRef(null);
  const [status, setStatus] = useState('idle');   // 'idle' | 'capturing' | 'evaluating' | 'pass' | 'refused' | 'error'
  const [decision, setDecision] = useState(null); // server response on pass/refuse
  const [error, setError] = useState(null);

  useEffect(() => () => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
  }, []);

  const captureFrames = useCallback(async () => {
    if (!videoRef.current) return null;
    const v = videoRef.current;
    const c = canvasRef.current;
    c.width = CAPTURE_SIZE; c.height = CAPTURE_SIZE;
    const ctx = c.getContext('2d');
    const frames = [];
    for (let i = 0; i < FRAMES_TO_CAPTURE; i += 1) {
      ctx.drawImage(v, 0, 0, CAPTURE_SIZE, CAPTURE_SIZE);
      frames.push(c.toDataURL('image/jpeg', 0.85));
      // eslint-disable-next-line no-await-in-loop
      await new Promise((r) => setTimeout(r, FRAME_INTERVAL_MS));
    }
    return frames;
  }, []);

  const startCapture = useCallback(async () => {
    setError(null);
    setStatus('capturing');
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: 480, height: 480, facingMode: 'user' },
        audio: false,
      });
      streamRef.current = stream;
      videoRef.current.srcObject = stream;
      await videoRef.current.play();
      // Tiny warmup so the webcam stabilises before we sample.
      await new Promise((r) => setTimeout(r, 500));

      const frames = await captureFrames();
      stream.getTracks().forEach((t) => t.stop());
      streamRef.current = null;

      setStatus('evaluating');
      const result = await adolescent.runAgeGate(frames);
      setDecision(result);
      if (result.pass) {
        setStatus('pass');
        onPass(result.token);
      } else {
        setStatus('refused');
      }
    } catch (e) {
      setError(e.message || String(e));
      setStatus('error');
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((t) => t.stop());
        streamRef.current = null;
      }
    }
  }, [captureFrames, onPass]);

  return (
    <section className="adolescent-age-gate">
      <header>
        <h2>Age check</h2>
        <p className="muted">
          This screening is designed for students aged 13–18. We&apos;ll do a
          quick face-only check before continuing. Nothing is stored, no
          identity is logged — only the gate decision.
        </p>
      </header>

      <div className="age-gate-stage">
        <video ref={videoRef} muted playsInline />
        <canvas ref={canvasRef} style={{ display: 'none' }} />
      </div>

      {status === 'idle' && (
        <button type="button" className="btn primary" onClick={startCapture}>
          Start age check
        </button>
      )}
      {status === 'capturing' && <p className="hint">Capturing frames…</p>}
      {status === 'evaluating' && <p className="hint">Verifying…</p>}

      {status === 'pass' && (
        <div className="age-gate-pass">
          ✓ Age check passed — you can continue.
        </div>
      )}

      {status === 'refused' && decision && (
        <RefusalCard decision={decision} onRetry={() => setStatus('idle')} />
      )}

      {status === 'error' && (
        <div className="age-gate-error">
          <p>Couldn&apos;t complete the age check: {error}</p>
          <button type="button" className="btn secondary" onClick={() => setStatus('idle')}>
            Try again
          </button>
        </div>
      )}
    </section>
  );
}

function RefusalCard({ decision, onRetry }) {
  // Show the model's point estimate (not a ±range). Ranges suggested
  // the gate was uncertain when in fact the band classifier was
  // confident — confusing UX. Point estimate + a clear statement of
  // which band was chosen is more honest.
  const renderAgeReadout = () => {
    const age = decision.estimated_age;
    if (typeof age !== 'number' || age <= 0) return null;
    const bandLabel = decision.reason === 'out_of_band_old'
      ? 'older than 18'
      : decision.reason === 'out_of_band_young'
        ? 'younger than 13'
        : 'outside the 13–18 range';
    return (
      <p className="age-gate-age-readout">
        <strong>Model estimate:</strong> about {Math.round(age)} years old.<br />
        Our age classifier placed you as <strong>{bandLabel}</strong>.
        <br />
        <span className="fine-print">
          The model is approximate — face check is not a definitive age
          determination. If this is wrong, ask your counselor to unlock
          the session manually.
        </span>
      </p>
    );
  };

  const message = (() => {
    switch (decision.reason) {
      case 'out_of_band_young':
        return (
          'This screening is set up for high-school students (13–18). '
          + 'Based on the face check, you may be younger than that age range.'
        );
      case 'out_of_band_old':
        return (
          'This screening is set up for high-school students (13–18). '
          + 'Based on the face check, you may be older than that age range. '
          + 'If you\'re demoing the system to an audience, ask your admin '
          + 'to enable demo mode.'
        );
      case 'no_face':
        return (
          'We couldn\'t detect a face clearly. Please make sure your face '
          + 'is well-lit, centered, and not blocked by an object — then try '
          + 'the check again.'
        );
      default:
        return 'Age check did not pass. Please contact your counselor.';
    }
  })();

  return (
    <div className="age-gate-refused" role="alert">
      <h3>We can&apos;t start this session</h3>
      <p>{message}</p>
      {decision.reason !== 'no_face' && renderAgeReadout()}
      <button type="button" className="btn secondary" onClick={onRetry}>
        Try the check again
      </button>
    </div>
  );
}
