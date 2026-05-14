import React, { useEffect, useState } from 'react';
import { Link, useNavigate, useParams } from 'react-router-dom';
import AssessmentPanel from '../components/AssessmentPanel';
import ClientTrendChart from '../components/ClientTrendChart';
import { api } from '../api/client';

function fmtDuration(ms) {
  const s = Math.round(ms / 1000);
  const m = Math.floor(s / 60);
  return `${m}m ${s % 60}s`;
}

export default function ClientDetail() {
  const { id } = useParams();
  const navigate = useNavigate();
  const [client, setClient] = useState(null);
  const [trend, setTrend] = useState(null);
  const [sessions, setSessions] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  useEffect(() => {
    let active = true;
    Promise.all([api.getClient(id), api.clientTrend(id), api.listSessions(200, 0, id)])
      .then(([c, t, s]) => {
        if (!active) return;
        setClient(c);
        setTrend(t);
        setSessions(s.items || []);
      })
      .catch((e) => { if (active) setError(e.message); })
      .finally(() => { if (active) setLoading(false); });
    return () => { active = false; };
  }, [id]);

  async function handleDelete() {
    if (!window.confirm('Delete this client? Their session data will remain but become unlinked.')) return;
    try {
      await api.deleteClient(id);
      navigate('/telehealth/clients');
    } catch (e) {
      setError(e.message);
    }
  }

  if (loading) return <p>Loading…</p>;
  if (error) return <p className="error">{error}</p>;
  if (!client) return null;

  const means = trend?.overall?.emotion_means || {};
  const sortedMeans = Object.entries(means).sort((a, b) => b[1] - a[1]);

  return (
    <section className="client-detail">
      <div className="session-detail-header">
        <div>
          <h2>{client.pseudonym}</h2>
          <p className="muted-label">
            {client.session_count} session(s) ·
            {' last: '}
            {client.last_session_at ? new Date(client.last_session_at).toLocaleDateString() : '—'}
          </p>
          {(client.tags || []).length > 0 && (
            <p>{client.tags.map((t) => <span key={t} className="tag">{t}</span>)}</p>
          )}
        </div>
        <div className="session-actions">
          <Link to="/telehealth/clients" className="link-btn">← Clients</Link>
          <Link to={`/telehealth/sessions/new?client_id=${id}`} className="primary-btn">+ New session</Link>
          <button type="button" className="danger-btn" onClick={handleDelete}>Delete</button>
        </div>
      </div>

      {client.notes && (
        <div className="session-notes">
          <p className="muted-label">Notes</p>
          <p>{client.notes}</p>
        </div>
      )}

      <h3>Distress trend across sessions</h3>
      <ClientTrendChart points={trend?.points || []} assessments={trend?.assessments || []} />

      <AssessmentPanel clientId={id} />

      <h3 style={{ marginTop: 24 }}>Average emotion across all sessions</h3>
      <div className="emotion-means">
        {sortedMeans.map(([k, v]) => (
          <div className="bar-row" key={k}>
            <span className="bar-label">{k}</span>
            <div className="bar-track">
              <div className="bar-fill" style={{ width: `${Math.round(v * 100)}%` }} />
            </div>
            <span className="bar-pct">{Math.round(v * 100)}%</span>
          </div>
        ))}
      </div>

      <h3 style={{ marginTop: 24 }}>Sessions</h3>
      {sessions.length === 0 ? (
        <p className="muted-label">No sessions yet — click "+ New session" to record the first one.</p>
      ) : (
        <table className="sessions-table">
          <thead>
            <tr>
              <th>Label</th><th>Date</th><th>Duration</th>
              <th>Dominant</th><th>Distress %</th><th>Transitions</th>
            </tr>
          </thead>
          <tbody>
            {sessions.map((s) => (
              <tr key={s.id}>
                <td><Link to={`/telehealth/sessions/${s.id}`}>{s.label}</Link></td>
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
