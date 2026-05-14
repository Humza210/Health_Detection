import React from 'react';
import { Link } from 'react-router-dom';
import { isAuthed } from '../api/client';

const PILLS = [
  { color: '#37a169', label: 'Happy' },
  { color: '#4a7fb8', label: 'Sad' },
  { color: '#8a6dbf', label: 'Fear' },
  { color: '#c25450', label: 'Angry' },
  { color: '#8a93a5', label: 'Neutral' },
  { color: '#c89a3a', label: 'Surprise' },
  { color: '#7a9a4e', label: 'Disgust' },
];

export default function Home() {
  return (
    <section className="hero">
      <h1>Clinical signals, surfaced.</h1>
      <p className="hero-tagline">
        Tessera is a decision-support layer for telehealth therapy. We watch
        every session — affect, language, longitudinal trend — and surface the
        signals you'd otherwise miss between the lines.
      </p>

      <div className="hero-cta">
        <Link className="primary-btn" to={isAuthed() ? '/telehealth/sessions/new' : '/login'}>
          {isAuthed() ? 'Start a session →' : 'Sign in to start'}
        </Link>
        <Link className="secondary-btn" to="/about">How it works</Link>
      </div>

      <div className="emotion-pills" aria-hidden="true">
        {PILLS.map((p) => (
          <span key={p.label} className="pill">
            <span className="pill-dot" style={{ background: p.color }} />
            {p.label}
          </span>
        ))}
      </div>

      <div className="value-grid">
        <div className="value-card">
          <h3>Affect, frame by frame</h3>
          <p>
            HMM-smoothed facial emotion timeline across every minute of the call,
            with distress fraction and emotional-volatility scores. A second pair
            of eyes that never tires.
          </p>
        </div>
        <div className="value-card">
          <h3>Language that matters</h3>
          <p>
            Every transcribed session is scanned for C-SSRS-aligned risk language —
            ideation, plan, means, intent, hopelessness — and flagged with the
            surrounding context, so nothing important gets lost in a 50-minute call.
          </p>
        </div>
        <div className="value-card">
          <h3>The arc of care</h3>
          <p>
            Pseudonymous longitudinal trends — distress, PHQ-9, GAD-7 — across
            weeks of therapy. Spot the patterns that single-session impressions
            miss. Patient data never leaves your tenant.
          </p>
        </div>
      </div>

      <p className="fine-print" style={{ textAlign: 'center', marginTop: 40 }}>
        Decision-support only. Not a medical device, not a diagnosis. Use
        alongside clinical judgement, never instead of it.
      </p>
    </section>
  );
}
