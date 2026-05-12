import React from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { api, isAuthed } from '../api/client';

export default function Header() {
  const navigate = useNavigate();
  const authed = isAuthed();
  return (
    <header className="app-header">
      <Link to="/" className="brand">AgileWorld</Link>
      <nav>
        <Link to="/detect">Detect</Link>
        <Link to="/sessions">Sessions</Link>
        <Link to="/history">History</Link>
        <Link to="/about">About</Link>
        {authed ? (
          <button
            type="button"
            className="link-btn"
            onClick={() => { api.logout(); navigate('/'); }}
          >
            Log out
          </button>
        ) : (
          <Link to="/login">Log in</Link>
        )}
      </nav>
    </header>
  );
}
