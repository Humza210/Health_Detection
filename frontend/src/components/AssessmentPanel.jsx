import React, { useEffect, useState } from 'react';
import { api } from '../api/client';

const MEASURE_META = {
  phq9: { label: 'PHQ-9 (depression)', max: 27 },
  gad7: { label: 'GAD-7 (anxiety)',    max: 21 },
};

function SeverityTag({ severity }) {
  const cls = `sev-${severity.replace(/\s+/g, '-')}`;
  return <span className={`sev-tag ${cls}`}>{severity}</span>;
}

export default function AssessmentPanel({ clientId }) {
  const [items, setItems] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [showForm, setShowForm] = useState(false);

  const [measure, setMeasure] = useState('phq9');
  const [score, setScore] = useState('');
  const [administeredAt, setAdministeredAt] = useState(() => new Date().toISOString().slice(0, 10));
  const [notes, setNotes] = useState('');
  const [saving, setSaving] = useState(false);

  function refresh() {
    setLoading(true);
    api.listAssessments(clientId)
      .then((d) => setItems(d.items || []))
      .catch((e) => setError(e.message))
      .finally(() => setLoading(false));
  }

  useEffect(refresh, [clientId]);

  async function handleSubmit(e) {
    e.preventDefault();
    const n = parseInt(score, 10);
    if (Number.isNaN(n)) {
      setError('Enter a numeric score.');
      return;
    }
    setSaving(true);
    setError(null);
    try {
      await api.createAssessment({
        client_id: clientId,
        measure,
        score: n,
        administered_at: new Date(administeredAt + 'T12:00:00Z').toISOString(),
        notes: notes || null,
      });
      setScore('');
      setNotes('');
      setShowForm(false);
      refresh();
    } catch (err) {
      setError(err.message);
    } finally {
      setSaving(false);
    }
  }

  async function handleDelete(id) {
    if (!window.confirm('Delete this assessment?')) return;
    try {
      await api.deleteAssessment(id);
      refresh();
    } catch (e) {
      setError(e.message);
    }
  }

  return (
    <section className="assessment-panel">
      <div className="assessment-header">
        <h3>Outcome measures</h3>
        <button type="button" onClick={() => setShowForm((v) => !v)}>
          {showForm ? 'Cancel' : '+ Record score'}
        </button>
      </div>
      <p className="muted-label">
        Self-reported PHQ-9 / GAD-7 totals. Enter the score the client reported;
        AgileWorld stores and trends it alongside facial-emotion data.
      </p>

      {showForm && (
        <form className="assessment-form" onSubmit={handleSubmit}>
          <label>
            Measure
            <select value={measure} onChange={(e) => setMeasure(e.target.value)} disabled={saving}>
              <option value="phq9">PHQ-9 (depression, 0–27)</option>
              <option value="gad7">GAD-7 (anxiety, 0–21)</option>
            </select>
          </label>
          <label>
            Score (0–{MEASURE_META[measure].max})
            <input
              type="number"
              min="0"
              max={MEASURE_META[measure].max}
              value={score}
              onChange={(e) => setScore(e.target.value)}
              required
              disabled={saving}
            />
          </label>
          <label>
            Administered
            <input
              type="date"
              value={administeredAt}
              onChange={(e) => setAdministeredAt(e.target.value)}
              required
              disabled={saving}
            />
          </label>
          <label className="full-row">
            Notes (optional)
            <input
              value={notes}
              onChange={(e) => setNotes(e.target.value)}
              placeholder="e.g. intake visit, week 4 review"
              disabled={saving}
            />
          </label>
          <button type="submit" disabled={saving} className="full-row">
            {saving ? 'Saving…' : 'Save score'}
          </button>
          {error && <p className="error full-row">{error}</p>}
        </form>
      )}

      {loading ? (
        <p>Loading scores…</p>
      ) : !items.length ? (
        <p className="muted-label">No scores yet.</p>
      ) : (
        <table className="sessions-table">
          <thead>
            <tr>
              <th>Date</th>
              <th>Measure</th>
              <th>Score</th>
              <th>Severity</th>
              <th>Notes</th>
              <th></th>
            </tr>
          </thead>
          <tbody>
            {items.map((a) => (
              <tr key={a.id}>
                <td>{new Date(a.administered_at).toLocaleDateString()}</td>
                <td>{MEASURE_META[a.measure]?.label || a.measure}</td>
                <td>{a.score}</td>
                <td><SeverityTag severity={a.severity} /></td>
                <td>{a.notes || '—'}</td>
                <td>
                  <button type="button" className="link-btn" onClick={() => handleDelete(a.id)}>
                    delete
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </section>
  );
}
