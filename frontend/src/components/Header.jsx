import React from 'react';
import { Link, NavLink, useNavigate } from 'react-router-dom';
import { api, isAuthed } from '../api/client';

export default function Header() {
  const navigate = useNavigate();
  const authed = isAuthed();
  return (
    <header className="app-header">
      <Link to="/" className="brand" aria-label="Tessera — home">
        <span className="brand-dot" aria-hidden="true" />
        Tessera
      </Link>
      <nav aria-label="Primary">
        {authed && (
          <>
            <NavLink to="/modules" className={({ isActive }) => (isActive ? 'active' : undefined)}>
              Modules
            </NavLink>
            <NavLink to="/telehealth/sessions" className={({ isActive }) => (isActive ? 'active' : undefined)}>
              Sessions
            </NavLink>
            <NavLink to="/telehealth/clients" className={({ isActive }) => (isActive ? 'active' : undefined)}>
              Clients
            </NavLink>
            <NavLink to="/adolescent/screenings" className={({ isActive }) => (isActive ? 'active' : undefined)}>
              Adolescent
            </NavLink>
          </>
        )}
        <NavLink to="/about" className={({ isActive }) => (isActive ? 'active' : undefined)}>
          About
        </NavLink>
        {authed ? (
          <button
            type="button"
            className="ghost-btn"
            onClick={() => { api.logout(); navigate('/'); }}
          >
            Log out
          </button>
        ) : (
          <Link to="/login" className="primary-btn">Sign in</Link>
        )}
      </nav>
    </header>
  );
}
