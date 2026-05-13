import React, { useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { api } from '../api/client';

export default function Login() {
  const navigate = useNavigate();
  const [mode, setMode] = useState('login');
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [fullName, setFullName] = useState('');
  const [error, setError] = useState(null);
  const [busy, setBusy] = useState(false);

  async function submit(e) {
    e.preventDefault();
    setError(null);
    setBusy(true);
    try {
      if (mode === 'register') {
        await api.register(email, password, fullName);
      }
      await api.login(email, password);
      navigate('/sessions');
    } catch (err) {
      setError(err.message || 'Authentication failed');
    } finally {
      setBusy(false);
    }
  }

  const isRegister = mode === 'register';
  return (
    <section className="auth">
      <h2>{isRegister ? 'Create account' : 'Welcome back'}</h2>
      <p className="auth-sub">
        {isRegister
          ? 'Tessera is invite-only beta. Use the email your clinic was onboarded with.'
          : 'Sign in to continue to your sessions.'}
      </p>
      <form onSubmit={submit}>
        {isRegister && (
          <label>
            Full name
            <input
              value={fullName}
              onChange={(e) => setFullName(e.target.value)}
              autoComplete="name"
              placeholder="Dr. Jane Doe"
            />
          </label>
        )}
        <label>
          Email
          <input
            type="email"
            required
            value={email}
            onChange={(e) => setEmail(e.target.value)}
            autoComplete="email"
            placeholder="you@clinic.com"
          />
        </label>
        <label>
          Password
          <input
            type="password"
            required
            minLength={8}
            value={password}
            onChange={(e) => setPassword(e.target.value)}
            autoComplete={isRegister ? 'new-password' : 'current-password'}
            placeholder={isRegister ? 'At least 8 characters' : ''}
          />
        </label>
        {error && <p className="error-message" role="alert">{error}</p>}
        <button type="submit" className="primary-btn" disabled={busy}>
          {busy ? 'Working…' : isRegister ? 'Create account' : 'Sign in'}
        </button>
      </form>
      <p style={{ textAlign: 'center', marginTop: 16 }}>
        <button
          type="button"
          className="link-btn"
          onClick={() => { setError(null); setMode(isRegister ? 'login' : 'register'); }}
        >
          {isRegister ? 'Have an account? Sign in' : 'Need an account? Register'}
        </button>
      </p>
    </section>
  );
}
