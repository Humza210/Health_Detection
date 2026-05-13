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

function ConfidenceTag({ topScore, runnerUp }) {
  // Confidence is meaningfully a function of the margin between #1 and #2,
  // not just #1 alone. A 45% top1 with a 32% runner-up is a confident
  // prediction; a 45% top1 with a 38% runner-up is essentially a tie.
  const margin = topScore - runnerUp;
  let label = 'low';
  if (margin >= 0.15 || topScore >= 0.6) label = 'high';
  else if (margin >= 0.07 || topScore >= 0.45) label = 'moderate';
  return <span className={`conf-tag conf-${label}`}>{label} confidence</span>;
}

export default function EmotionPanel({ emotion, topEmotion, confidence }) {
  if (!emotion) return null;

  const sorted = ORDER
    .filter((k) => emotion[k] !== undefined)
    .sort((a, b) => emotion[b] - emotion[a]);

  const top = topEmotion || sorted[0];
  const topMeta = EMOTION_META[top] || { label: top, emoji: '', color: '#5da9ff' };
  const topScore = emotion[top] ?? confidence ?? 0;
  const runnerUp = sorted.length > 1 ? (emotion[sorted[1] === top ? sorted[2] : sorted[1]] ?? 0) : 0;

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
              <ConfidenceTag topScore={topScore} runnerUp={runnerUp} />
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
