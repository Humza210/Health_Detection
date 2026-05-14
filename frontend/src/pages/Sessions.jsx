import React, { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { api } from '../api/client';

function fmtDuration(ms) {
  const s = Math.round(ms / 1000);
  const m = Math.floor(s / 60);
  return `${m}m ${s % 60}s`;
}

function fmtDate(iso) {
  const d = new Date(iso);
  return d.toLocaleString(undefined, {
    year: 'numeric', month: 'short', day: 'numeric',
    hour: '2-digit', minute: '2-digit',
  });
}

function SessionSkeleton() {
  return (
    <div className="card" style={{ padding: 0, overflow: 'hidden' }}>
      {[0, 1, 2, 3].map((i) => (
        <div key={i} className="skeleton skeleton-row" style={{ borderRadius: 0, margin: 0 }} />
      ))}
    </div>
  );
}

export default function Sessions() {
  const [items, setItems] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  useEffect(() => {
    let active = true;
    api.listSessions()
      .then((d) => { if (active) setItems(d.items || []); })
      .catch((e) => { if (active) setError(e.message); })
      .finally(() => { if (active) setLoading(false); });
    return () => { active = false; };
  }, []);

  return (
    <section className="sessions-page">
      <div className="page-header">
        <div>
          <h2>Sessions</h2>
          <p className="page-sub">Past therapy sessions with affect timeline, transcript, and clinical notes.</p>
        </div>
        <Link className="primary-btn" to="/telehealth/sessions/new">+ New session</Link>
      </div>

      {loading && <SessionSkeleton />}

      {!loading && error && (
        <div className="error-message" role="alert">{error}</div>
      )}

      {!loading && !error && items.length === 0 && (
        <div className="empty-state">
          <h3>No sessions yet</h3>
          <p>Record your first telehealth session to see the emotion timeline, transcript, and risk-language scan here.</p>
          <Link className="primary-btn" to="/telehealth/sessions/new" style={{ marginTop: 12 }}>
            Start your first session →
          </Link>
        </div>
      )}

      {!loading && !error && items.length > 0 && (
        <table className="sessions-table">
          <thead>
            <tr>
              <th>Label</th>
              <th>When</th>
              <th>Duration</th>
              <th>Dominant affect</th>
              <th>Distress</th>
              <th>Transitions</th>
            </tr>
          </thead>
          <tbody>
            {items.map((s) => (
              <tr key={s.id}>
                <td>
                  <Link to={`/telehealth/sessions/${s.id}`}>{s.label}</Link>
                </td>
                <td>{fmtDate(s.started_at)}</td>
                <td>{fmtDuration(s.summary.duration_ms)}</td>
                <td>{s.summary.dominant_emotion || '—'}</td>
                <td>{Math.round(s.summary.distress_pct * 100)}%</td>
                <td>{s.summary.emotion_transitions}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </section>
  );
}
