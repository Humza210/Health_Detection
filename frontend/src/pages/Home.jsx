import React from 'react';
import { Link } from 'react-router-dom';
import { isAuthed } from '../api/client';

const PILLS = [
  { color: '#4cd964', label: 'Happy' },
  { color: '#5da9ff', label: 'Sad' },
  { color: '#b889ff', label: 'Fear' },
  { color: '#ff6b6b', label: 'Angry' },
  { color: '#8a93b3', label: 'Neutral' },
  { color: '#ffd34e', label: 'Surprise' },
  { color: '#7ad95a', label: 'Disgust' },
];

export default function Home() {
  return (
    <section className="hero">
      <h1>AgileWorld — emotion-aware companion for telehealth clinicians</h1>
      <p className="hero-tagline">
        Record a session. We sample the patient's webcam every two seconds and
        chart the emotional arc across the call. Decision support, never a
        diagnosis.
      </p>

      <div className="hero-cta">
        <Link className="primary-btn" to={isAuthed() ? '/sessions/new' : '/login'}>
          {isAuthed() ? 'Start a session' : 'Sign in to start'}
        </Link>
        <Link className="secondary-btn" to="/about">How it works</Link>
      </div>

      <div className="emotion-pills">
        {PILLS.map((p) => (
          <span key={p.label} className="pill" style={{ borderColor: p.color }}>
            <span className="pill-dot" style={{ background: p.color }} />
            {p.label}
          </span>
        ))}
      </div>

      <div className="value-grid">
        <div className="value-card">
          <h3>For clinicians</h3>
          <p>
            A neutral, second-pair-of-eyes pass over each call. Get an emotion
            timeline, distress-fraction, and emotional-volatility score after
            every session — without writing manual notes.
          </p>
        </div>
        <div className="value-card">
          <h3>For practices</h3>
          <p>
            Longitudinal client trends across weeks of therapy. Spot patterns
            that single-session impressions miss. Pseudonymous by default; data
            never leaves your tenant.
          </p>
        </div>
        <div className="value-card">
          <h3>For research</h3>
          <p>
            A reproducible facial-emotion pipeline trained on the open
            FER-2013 corpus. Inspect the model, export your sessions, or fork
            the repo and retrain.
          </p>
        </div>
      </div>

      <p className="fine-print" style={{ textAlign: 'center', marginTop: 32 }}>
        Not a medical device. Outputs are descriptive observations of visible
        affect, not diagnoses.
      </p>
    </section>
  );
}
