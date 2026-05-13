import React, { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { api } from '../api/client';

export default function Clients() {
  const [items, setItems] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [showNew, setShowNew] = useState(false);
  const [pseudonym, setPseudonym] = useState('');
  const [notes, setNotes] = useState('');
  const [tagsRaw, setTagsRaw] = useState('');
  const [saving, setSaving] = useState(false);

  function refresh() {
    setLoading(true);
    api.listClients()
      .then((d) => setItems(d.items || []))
      .catch((e) => setError(e.message))
      .finally(() => setLoading(false));
  }

  useEffect(refresh, []);

  async function handleCreate(e) {
    e.preventDefault();
    setSaving(true);
    setError(null);
    try {
      const tags = tagsRaw.split(',').map((t) => t.trim()).filter(Boolean);
      await api.createClient({ pseudonym: pseudonym.trim(), notes: notes || null, tags });
      setPseudonym('');
      setNotes('');
      setTagsRaw('');
      setShowNew(false);
      refresh();
    } catch (err) {
      setError(err.message);
    } finally {
      setSaving(false);
    }
  }

  return (
    <section className="clients-page">
      <div className="clients-header">
        <h2>Clients</h2>
        <button type="button" onClick={() => setShowNew((v) => !v)}>
          {showNew ? 'Cancel' : '+ Add client'}
        </button>
      </div>

      <p className="muted-label">
        Use pseudonyms only — never real names. Every client is private to your
        clinician account.
      </p>

      {showNew && (
        <form className="client-form" onSubmit={handleCreate}>
          <label>
            Pseudonym
            <input
              required
              maxLength={80}
              placeholder="Patient A"
              value={pseudonym}
              onChange={(e) => setPseudonym(e.target.value)}
            />
          </label>
          <label>
            Notes
            <textarea
              rows={2}
              maxLength={2000}
              placeholder="referral, presenting concerns, treatment goals…"
              value={notes}
              onChange={(e) => setNotes(e.target.value)}
            />
          </label>
          <label>
            Tags (comma-separated)
            <input
              maxLength={200}
              placeholder="anxiety, weekly"
              value={tagsRaw}
              onChange={(e) => setTagsRaw(e.target.value)}
            />
          </label>
          <button type="submit" disabled={saving}>
            {saving ? 'Saving…' : 'Create client'}
          </button>
          {error && <p className="error">{error}</p>}
        </form>
      )}

      {loading ? (
        <p>Loading…</p>
      ) : !items.length ? (
        <p className="muted-label">No clients yet. Add one to start tracking sessions over time.</p>
      ) : (
        <table className="sessions-table">
          <thead>
            <tr>
              <th>Pseudonym</th>
              <th>Tags</th>
              <th>Sessions</th>
              <th>Last session</th>
            </tr>
          </thead>
          <tbody>
            {items.map((c) => (
              <tr key={c.id}>
                <td><Link to={`/clients/${c.id}`}>{c.pseudonym}</Link></td>
                <td>
                  {(c.tags || []).map((t) => (
                    <span key={t} className="tag">{t}</span>
                  ))}
                </td>
                <td>{c.session_count}</td>
                <td>{c.last_session_at ? new Date(c.last_session_at).toLocaleDateString() : '—'}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </section>
  );
}
