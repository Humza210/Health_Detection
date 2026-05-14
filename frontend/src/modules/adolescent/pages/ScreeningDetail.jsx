import React, { useEffect, useState } from 'react';
import { Link, useNavigate, useParams } from 'react-router-dom';
import { adolescent } from '../api';

const SEVERITY_CLASS = {
  severe: 'risk-sev imminent',
  elevated: 'risk-sev active',
  moderate: 'risk-sev passive',
  mild: 'risk-sev base',
  minimal: 'risk-sev none',
  none: 'risk-sev none',
};

const URGENCY_CLASS = {
  urgent: 'risk-sev imminent',
  refer: 'risk-sev active',
  follow_up: 'risk-sev passive',
  monitor: 'risk-sev base',
};

export default function ScreeningDetail() {
  const { id } = useParams();
  const navigate = useNavigate();
  const [screening, setScreening] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [deleting, setDeleting] = useState(false);

  useEffect(() => {
    let active = true;
    adolescent.getScreening(id)
      .then((d) => { if (active) setScreening(d); })
      .catch((e) => { if (active) setError(e.message); })
      .finally(() => { if (active) setLoading(false); });
    return () => { active = false; };
  }, [id]);

  async function handleDelete() {
    if (!window.confirm('Delete this screening? This cannot be undone.')) return;
    setDeleting(true);
    try {
      await adolescent.deleteScreening(id);
      navigate('..');
    } catch (e) { setError(e.message); setDeleting(false); }
  }

  if (loading) return <div className="skeleton skeleton-row" style={{ height: 64 }} />;
  if (error) return <div className="error-message" role="alert">{error}</div>;
  if (!screening) return null;

  const r = screening.result;

  return (
    <section>
      <div className="session-detail-header">
        <div>
          <p className="breadcrumb">
            <Link to="..">Screenings</Link>
            <span className="sep">/</span>
            <span>{screening.student_pseudonym}</span>
          </p>
          <h2 style={{ marginBottom: 4 }}>{screening.student_pseudonym}</h2>
          <p style={{ fontSize: 13, color: 'var(--muted)' }}>
            {new Date(screening.started_at).toLocaleString()}
            {screening.grade_level ? ` · Grade ${screening.grade_level}` : ''}
            {` · ${screening.frames.length} frames · ${screening.voice_clips.length} voice clips`}
          </p>
        </div>
        <div className="session-actions">
          <button type="button" className="danger-btn" onClick={handleDelete} disabled={deleting}>
            {deleting ? 'Deleting…' : 'Delete'}
          </button>
        </div>
      </div>

      {!r && (
        <div className="empty-state">
          <h3>Screening in progress</h3>
          <p>This screening hasn't been finalised yet. Open the new-screening flow to continue, or finalise from there.</p>
        </div>
      )}

      {r && (
        <>
          {r.crisis?.triggered && (
            <div className="risk-banner risk-banner-imminent">
              <strong>Crisis-level language detected — {r.crisis.severity.toUpperCase()}</strong>
              <p>{r.crisis.next_steps?.[0]}</p>
              {r.crisis.reasons?.length > 0 && (
                <p style={{ marginTop: 6 }}>
                  <strong>Triggers:</strong> {r.crisis.reasons.map((s) => `"${s}"`).join(', ')}
                </p>
              )}
              {r.crisis.next_steps?.slice(1).map((s, i) => (
                <p key={i} style={{ marginTop: 4 }}>• {s}</p>
              ))}
            </div>
          )}

          <p style={{ fontSize: 16, color: 'var(--ink)', margin: '12px 0 18px' }}>
            <strong>Summary:</strong> {r.summary}
          </p>

          <h3>Construct scores</h3>
          <div className="emotion-means">
            {r.constructs.map((c) => (
              <div className="bar-row" key={c.key}>
                <span className="bar-label">
                  {c.label}{' '}
                  <span className={SEVERITY_CLASS[c.severity] || 'risk-sev none'}>{c.severity}</span>
                </span>
                <div className="bar-track">
                  <div className="bar-fill" style={{ width: `${Math.round(c.score * 100)}%` }} />
                </div>
                <span className="bar-pct">{Math.round(c.score * 100)}%</span>
              </div>
            ))}
          </div>

          {r.recommendations?.length > 0 && (
            <>
              <h3>Counselor recommendations</h3>
              <ol className="risk-hit-list">
                {r.recommendations.map((rec, i) => (
                  <li key={i}>
                    <div className="risk-hit-row">
                      <span className={URGENCY_CLASS[rec.urgency] || 'risk-sev base'}>
                        {rec.urgency.replace('_', ' ')}
                      </span>
                      <strong>{rec.title}</strong>
                    </div>
                    <p className="risk-context">{rec.body}</p>
                  </li>
                ))}
              </ol>
            </>
          )}

          {r.suggested_scales?.length > 0 && (
            <>
              <h3>Suggested follow-up scales</h3>
              <ul className="risk-categories">
                {r.suggested_scales.map((s) => (
                  <li key={s}><span>{s}</span></li>
                ))}
              </ul>
            </>
          )}

          {r.coping_exercises?.length > 0 && (
            <>
              <h3>Student-facing coping exercises</h3>
              <p className="fine-print" style={{ marginTop: -8 }}>
                Surface these to the student if they're consented. Brief,
                evidence-based — not therapy. The student should still be in
                contact with the counselor.
              </p>
              <ol className="risk-hit-list">
                {r.coping_exercises.map((ex, i) => (
                  <li key={i}>
                    <div className="risk-hit-row">
                      <span className="risk-sev base">{ex.kind}</span>
                      <strong>{ex.title}</strong>
                      <span className="fine-print">· ~{ex.duration_min} min</span>
                    </div>
                    <p className="risk-context">{ex.body}</p>
                  </li>
                ))}
              </ol>
            </>
          )}

          {screening.voice_clips?.length > 0 && (
            <>
              <h3>Voice transcripts</h3>
              <div className="transcript-segments">
                {screening.voice_clips.map((v, i) => (
                  <div className="transcript-segment" key={i}>
                    <span className="transcript-time">P{i + 1}</span>
                    <span className="transcript-text">{v.transcript || '(no transcript)'}</span>
                  </div>
                ))}
              </div>
            </>
          )}
        </>
      )}
    </section>
  );
}
