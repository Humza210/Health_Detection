import React from 'react';

const EMOTION_META = {
  happy:    { label: 'Happy',    emoji: '😊', color: '#4cd964' },
  neutral:  { label: 'Neutral',  emoji: '😐', color: '#8a93b3' },
  surprise: { label: 'Surprise', emoji: '😲', color: '#ffd34e' },
  sad:      { label: 'Sad',      emoji: '😢', color: '#5da9ff' },
  fear:     { label: 'Fear',     emoji: '😨', color: '#b889ff' },
  angry:    { label: 'Angry',    emoji: '😠', color: '#ff6b6b' },
  disgust:  { label: 'Disgust',  emoji: '🤢', color: '#7ad95a' },
};

const ORDER = ['happy', 'neutral', 'surprise', 'sad', 'fear', 'angry', 'disgust'];

function ConfidenceTag({ value }) {
  let label = 'low';
  if (value >= 0.65) label = 'high';
  else if (value >= 0.45) label = 'moderate';
  return <span className={`conf-tag conf-${label}`}>{label} confidence</span>;
}

export default function EmotionPanel({ emotion, topEmotion, confidence }) {
  if (!emotion) return null;

  const sorted = ORDER
    .filter((k) => emotion[k] !== undefined)
    .sort((a, b) => emotion[b] - emotion[a]);

  const top = topEmotion || sorted[0];
  const topMeta = EMOTION_META[top] || { label: top, emoji: '', color: '#5da9ff' };

  return (
    <section className="emotion-panel" aria-label="Detected emotion">
      <div className="emotion-headline">
        <span className="emoji" aria-hidden="true">{topMeta.emoji}</span>
        <div>
          <h3>Detected emotion</h3>
          <p className="primary-emotion" style={{ color: topMeta.color }}>
            {topMeta.label}
          </p>
          {typeof confidence === 'number' && (
            <p className="confidence-line">
              {Math.round(confidence * 100)}%
              {' '}
              <ConfidenceTag value={confidence} />
            </p>
          )}
        </div>
      </div>

      <div className="emotion-breakdown">
        <p className="muted-label">Full breakdown</p>
        {sorted.map((k) => {
          const meta = EMOTION_META[k] || { label: k, color: '#5da9ff' };
          const pct = Math.round(emotion[k] * 100);
          return (
            <div className="bar-row" key={k}>
              <span className="bar-label">
                <span className="dot" style={{ background: meta.color }} aria-hidden="true" />
                {meta.label}
              </span>
              <div className="bar-track">
                <div
                  className="bar-fill"
                  style={{ width: `${pct}%`, background: meta.color }}
                />
              </div>
              <span className="bar-pct">{pct}%</span>
            </div>
          );
        })}
      </div>
    </section>
  );
}
