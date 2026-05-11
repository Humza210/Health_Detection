import React from 'react';
import { Link } from 'react-router-dom';
import { isAuthed } from '../api/client';

export default function Home() {
  return (
    <section className="hero">
      <h1>Facial Mental-Health Indicator</h1>
      <p>
        Capture a photo with your webcam or upload an image. Our experimental
        CNN estimates visible cues correlated with low mood or anxiety.
      </p>
      <div className="hero-cta">
        <Link className="primary-btn" to={isAuthed() ? '/detect' : '/login'}>
          {isAuthed() ? 'Start detection' : 'Log in to start'}
        </Link>
        <Link className="secondary-btn" to="/about">How it works</Link>
      </div>
    </section>
  );
}
