import React, { useEffect, useState } from 'react';
import { Link, useNavigate, useParams } from 'react-router-dom';
import EmotionTimeline from '../components/EmotionTimeline';
import NoteDraftPanel from '../components/NoteDraftPanel';
import RiskPanel from '../components/RiskPanel';
import TranscriptPanel from '../components/TranscriptPanel';
import { api } from '../api/client';

const EMOTION_EMOJI = {
  happy: '😊', neutral: '😐', surprise: '😲', sad: '😢',
  fear: '😨', angry: '😠', disgust: '🤢',
};

function fmtDuration(ms) {
  const s = Math.round(ms / 1000);
  const m = Math.floor(s / 60);
  return `${m}m ${s % 60}s`;
}

function StatTile({ label, value, hint }) {
  return (
    <div className="stat-tile">
      <p className="stat-label">{label}</p>
      <p className="stat-value">{value}</p>
      {hint && <p className="stat-hint">{hint}</p>}
    </div>
  );
}

export default function SessionDetail() {
  const { id } = useParams();
  const navigate = useNavigate();
  const [session, setSession] = useState(null);
  const [error, setError] = useState(null);
  const [loading, setLoading] = useState(true);
  const [deleting, setDeleting] = useState(false);

  useEffect(() => {
    let active = true;
    api.getSession(id)
      .then((d) => { if (active) setSession(d); })
      .catch((e) => { if (active) setError(e.message); })
      .finally(() => { if (active) setLoading(false); });
    return () => { active = false; };
  }, [id]);

  async function handleDelete() {
    if (!window.confirm('Delete this session? This cannot be undone.')) return;
    setDeleting(true);
    try {
      await api.deleteSession(id);
      navigate('/telehealth/sessions');
    } catch (e) {
      setError(e.message);
      setDeleting(false);
    }
  }

  if (loading) {
    return (
      <section className="session-detail">
        <p className="breadcrumb"><Link to="/telehealth/sessions">Sessions</Link><span className="sep">/</span><span>Loading…</span></p>
        <div className="skeleton skeleton-line" style={{ width: '50%', height: 36, marginTop: 12 }} />
        <div className="skeleton skeleton-line" style={{ width: '30%', marginBottom: 24 }} />
        <div className="stat-grid">
          {[0, 1, 2, 3].map((i) => (
            <div key={i} className="skeleton skeleton-row" style={{ height: 90 }} />
          ))}
        </div>
      </section>
    );
  }
  if (error) return <div className="error-message" role="alert">{error}</div>;
  if (!session) return null;

  const s = session.summary;
  const dom = s.dominant_emotion;

  return (
    <section className="session-detail">
      <div className="session-detail-header">
        <div>
          <p className="breadcrumb">
            <Link to="/telehealth/sessions">Sessions</Link>
            <span className="sep">/</span>
            <span>{session.label}</span>
          </p>
          <h2 style={{ marginBottom: 4 }}>{session.label}</h2>
          <p className="muted-label" style={{ textTransform: 'none', letterSpacing: 0, fontSize: 13, color: 'var(--muted)' }}>
            {new Date(session.started_at).toLocaleString()} · {fmtDuration(s.duration_ms)}
          </p>
        </div>
        <div className="session-actions">
          <a
            className="secondary-btn"
            href={api.sessionPdfUrl(id)}
            onClick={(e) => {
              e.preventDefault();
              const token = localStorage.getItem('tessera.token') || localStorage.getItem('agileworld.token');
              fetch(api.sessionPdfUrl(id), { headers: { Authorization: `Bearer ${token}` } })
                .then((r) => r.blob())
                .then((blob) => {
                  const url = URL.createObjectURL(blob);
                  const a = document.createElement('a');
                  a.href = url;
                  a.download = `tessera-${session.label || 'session'}.pdf`;
                  document.body.appendChild(a);
                  a.click();
                  a.remove();
                  URL.revokeObjectURL(url);
                });
            }}
          >
            Download PDF
          </a>
          <button type="button" className="danger-btn" onClick={handleDelete} disabled={deleting}>
            {deleting ? 'Deleting…' : 'Delete'}
          </button>
        </div>
      </div>

      {session.notes && (
        <div className="session-notes">
          <p className="muted-label">Notes</p>
          <p>{session.notes}</p>
        </div>
      )}

      <div className="stat-grid">
        <StatTile
          label="Dominant emotion"
          value={
            <>
              <span className="emoji-sm">{EMOTION_EMOJI[dom] || ''}</span>{' '}
              {dom || '—'}
            </>
          }
          hint="highest avg score across frames"
        />
        <StatTile
          label="Distress fraction"
          value={`${Math.round(s.distress_pct * 100)}%`}
          hint="time spent in sad / fear / angry"
        />
        <StatTile
          label="Emotion transitions"
          value={s.emotion_transitions}
          hint={
            s.emotion_transitions_raw !== undefined
              ? `HMM-smoothed (raw: ${s.emotion_transitions_raw}) · ignores noisy single-frame flickers`
              : 'how often the top emotion changed'
          }
        />
        <StatTile
          label="Frames captured"
          value={s.frame_count}
          hint={`${Math.round(s.face_detected_pct * 100)}% with face detected`}
        />
      </div>

      <RiskPanel session={session} />

      <NoteDraftPanel session={session} onSessionUpdated={setSession} />

      <TranscriptPanel session={session} onSessionUpdated={setSession} />

      <h3>Emotion timeline</h3>
      <EmotionTimeline frames={session.frames} height={260} />

      <h3>Average per emotion</h3>
      <div className="emotion-means">
        {Object.entries(s.emotion_means)
          .sort((a, b) => b[1] - a[1])
          .map(([k, v]) => (
            <div className="bar-row" key={k}>
              <span className="bar-label">{EMOTION_EMOJI[k] || ''} {k}</span>
              <div className="bar-track">
                <div className="bar-fill" style={{ width: `${Math.round(v * 100)}%` }} />
              </div>
              <span className="bar-pct">{Math.round(v * 100)}%</span>
            </div>
          ))}
      </div>
    </section>
  );
}
