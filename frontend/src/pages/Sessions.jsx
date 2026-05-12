import React, { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { api } from '../api/client';

function fmtDuration(ms) {
  const s = Math.round(ms / 1000);
  const m = Math.floor(s / 60);
  return `${m}m ${s % 60}s`;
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

  if (loading) return <p>Loading sessions…</p>;
  if (error) return <p className="error">{error}</p>;

  return (
    <section className="sessions-page">
      <div className="sessions-header">
        <h2>Sessions</h2>
        <Link className="primary-btn" to="/sessions/new">+ New session</Link>
      </div>

      {!items.length ? (
        <p className="muted-label">No sessions yet. Click "New session" to record your first.</p>
      ) : (
        <table className="sessions-table">
          <thead>
            <tr>
              <th>Label</th>
              <th>Date</th>
              <th>Duration</th>
              <th>Dominant emotion</th>
              <th>Distress %</th>
              <th>Transitions</th>
            </tr>
          </thead>
          <tbody>
            {items.map((s) => (
              <tr key={s.id}>
                <td>
                  <Link to={`/sessions/${s.id}`}>{s.label}</Link>
                </td>
                <td>{new Date(s.started_at).toLocaleString()}</td>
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
