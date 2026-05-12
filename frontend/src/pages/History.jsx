import React, { useEffect, useState } from 'react';
import { api } from '../api/client';

const EMOTION_EMOJI = {
  happy: '😊', neutral: '😐', surprise: '😲', sad: '😢',
  fear: '😨', angry: '😠', disgust: '🤢',
};

const INDICATOR_LABEL = {
  depression: 'low-mood cues',
  anxiety: 'anxiety cues',
  neutral: 'calm',
};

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
  if (!items.length) return (
    <section className="history">
      <h2>Your past predictions</h2>
      <p className="muted-label">No predictions yet. Run one from the Detect tab.</p>
    </section>
  );

  return (
    <section className="history">
      <h2>Your past predictions</h2>
      <table>
        <thead>
          <tr>
            <th>Date</th>
            <th>Emotion</th>
            <th>Indicator</th>
            <th>Confidence</th>
          </tr>
        </thead>
        <tbody>
          {items.map((it) => (
            <tr key={it.id}>
              <td>{new Date(it.created_at).toLocaleString()}</td>
              <td>
                {it.top_emotion ? (
                  <>
                    <span className="emoji-sm" aria-hidden="true">
                      {EMOTION_EMOJI[it.top_emotion] || ''}
                    </span>{' '}
                    {it.top_emotion}
                  </>
                ) : (
                  <span className="muted-label">—</span>
                )}
              </td>
              <td>{INDICATOR_LABEL[it.top_indicator] || it.top_indicator}</td>
              <td>{Math.round((it.indicator_confidence || 0) * 100)}%</td>
            </tr>
          ))}
        </tbody>
      </table>
    </section>
  );
}
