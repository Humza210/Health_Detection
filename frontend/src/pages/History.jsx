import React, { useEffect, useState } from 'react';
import { api } from '../api/client';

export default function History() {
  const [items, setItems] = useState([]);
  const [error, setError] = useState(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let active = true;
    api.history()
      .then((d) => { if (active) setItems(d.items || []); })
      .catch((e) => { if (active) setError(e.message); })
      .finally(() => { if (active) setLoading(false); });
    return () => { active = false; };
  }, []);

  if (loading) return <p>Loading history...</p>;
  if (error) return <p className="error">{error}</p>;
  if (!items.length) return <p>No predictions yet.</p>;

  return (
    <section className="history">
      <h2>Your past predictions</h2>
      <table>
        <thead>
          <tr>
            <th>Date</th><th>Top label</th><th>Confidence</th>
          </tr>
        </thead>
        <tbody>
          {items.map((it) => (
            <tr key={it.id}>
              <td>{new Date(it.created_at).toLocaleString()}</td>
              <td>{it.top_label}</td>
              <td>{Math.round(it.confidence * 100)}%</td>
            </tr>
          ))}
        </tbody>
      </table>
    </section>
  );
}
