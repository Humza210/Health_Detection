import React, { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { adolescent } from '../api';

function fmtDate(iso) {
  return new Date(iso).toLocaleString(undefined, {
    year: 'numeric', month: 'short', day: 'numeric',
    hour: '2-digit', minute: '2-digit',
  });
}

const SEVERITY_CLASS = {
  severe: 'risk-sev imminent',
  elevated: 'risk-sev active',
  moderate: 'risk-sev passive',
  mild: 'risk-sev base',
  minimal: 'risk-sev none',
  none: 'risk-sev none',
};

export default function ScreeningsList() {
  const [items, setItems] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  useEffect(() => {
    let active = true;
    adolescent.listScreenings()
      .then((d) => { if (active) setItems(d.items || []); })
      .catch((e) => { if (active) setError(e.message); })
      .finally(() => { if (active) setLoading(false); });
    return () => { active = false; };
  }, []);

  return (
    <section>
      <div className="page-header">
        <div>
          <h2>Screenings</h2>
          <p className="page-sub">
            Past adolescent screenings with multimodal affect + voice analysis,
            counselor recommendations, and suggested follow-up scales.
          </p>
        </div>
        <Link className="primary-btn" to="new">+ New screening</Link>
      </div>

      {loading && <div className="skeleton skeleton-row" style={{ height: 64 }} />}
      {!loading && error && <div className="error-message" role="alert">{error}</div>}

      {!loading && !error && items.length === 0 && (
        <div className="empty-state">
          <h3>No screenings yet</h3>
          <p>Start your first counselor-facilitated screening to see results here.</p>
          <Link className="primary-btn" to="new" style={{ marginTop: 12 }}>
            Start your first screening →
          </Link>
        </div>
      )}

      {!loading && !error && items.length > 0 && (
        <table className="sessions-table">
          <thead>
            <tr>
              <th>Student</th>
              <th>Grade</th>
              <th>When</th>
              <th>Overall</th>
            </tr>
          </thead>
          <tbody>
            {items.map((s) => (
              <tr key={s.id}>
                <td><Link to={s.id}>{s.student_pseudonym}</Link></td>
                <td>{s.grade_level || '—'}</td>
                <td>{fmtDate(s.started_at)}</td>
                <td>
                  <span className={SEVERITY_CLASS[s.overall_severity] || 'risk-sev none'}>
                    {s.overall_severity}
                  </span>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </section>
  );
}
