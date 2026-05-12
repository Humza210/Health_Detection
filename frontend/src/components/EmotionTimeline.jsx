import React from 'react';

const EMOTION_META = {
  happy:    { label: 'Happy',    color: '#4cd964' },
  neutral:  { label: 'Neutral',  color: '#8a93b3' },
  surprise: { label: 'Surprise', color: '#ffd34e' },
  sad:      { label: 'Sad',      color: '#5da9ff' },
  fear:     { label: 'Fear',     color: '#b889ff' },
  angry:    { label: 'Angry',    color: '#ff6b6b' },
  disgust:  { label: 'Disgust',  color: '#7ad95a' },
};

const ORDER = ['happy', 'neutral', 'surprise', 'sad', 'fear', 'angry', 'disgust'];

function formatTime(ms) {
  const total = Math.max(0, Math.round(ms / 1000));
  const m = Math.floor(total / 60).toString().padStart(2, '0');
  const s = (total % 60).toString().padStart(2, '0');
  return `${m}:${s}`;
}

/**
 * Inline SVG chart: each emotion is a line over time, y = probability.
 * Pure React/SVG — no chart library dependency, build stays small.
 */
export default function EmotionTimeline({ frames, height = 220 }) {
  if (!frames || frames.length === 0) {
    return <p className="muted-label">No timeline data.</p>;
  }

  const width = 800;
  const padding = { top: 16, right: 12, bottom: 26, left: 36 };
  const innerW = width - padding.left - padding.right;
  const innerH = height - padding.top - padding.bottom;

  // determine x scale based on timestamp range
  const tMin = frames[0].timestamp_ms;
  const tMax = frames[frames.length - 1].timestamp_ms || (tMin + 1);
  const xOf = (t) => padding.left + ((t - tMin) / (tMax - tMin || 1)) * innerW;
  const yOf = (v) => padding.top + (1 - v) * innerH;

  // ticks
  const yTicks = [0, 0.25, 0.5, 0.75, 1.0];
  const xTickCount = 5;
  const xTicks = Array.from({ length: xTickCount + 1 }, (_, i) => tMin + ((tMax - tMin) * i) / xTickCount);

  return (
    <div className="timeline-wrap">
      <svg
        viewBox={`0 0 ${width} ${height}`}
        preserveAspectRatio="xMidYMid meet"
        role="img"
        aria-label="Emotion timeline"
        className="timeline-svg"
      >
        {/* grid */}
        {yTicks.map((y) => (
          <g key={`gy-${y}`}>
            <line
              x1={padding.left}
              x2={width - padding.right}
              y1={yOf(y)}
              y2={yOf(y)}
              stroke="#1f2748"
              strokeDasharray="3 4"
            />
            <text
              x={padding.left - 6}
              y={yOf(y) + 4}
              fontSize="10"
              fill="#8a93b3"
              textAnchor="end"
            >
              {Math.round(y * 100)}%
            </text>
          </g>
        ))}
        {xTicks.map((t, i) => (
          <text
            key={`tx-${i}`}
            x={xOf(t)}
            y={height - 8}
            fontSize="10"
            fill="#8a93b3"
            textAnchor="middle"
          >
            {formatTime(t - tMin)}
          </text>
        ))}

        {/* one polyline per emotion */}
        {ORDER.map((emotion) => {
          const meta = EMOTION_META[emotion];
          const pts = frames
            .filter((f) => f.emotion && f.emotion[emotion] !== undefined)
            .map((f) => `${xOf(f.timestamp_ms)},${yOf(f.emotion[emotion])}`)
            .join(' ');
          if (!pts) return null;
          return (
            <polyline
              key={emotion}
              points={pts}
              fill="none"
              stroke={meta.color}
              strokeWidth="1.6"
              strokeLinejoin="round"
              opacity="0.85"
            />
          );
        })}
      </svg>

      <div className="timeline-legend">
        {ORDER.map((k) => (
          <span key={k} className="legend-item">
            <span className="dot" style={{ background: EMOTION_META[k].color }} />
            {EMOTION_META[k].label}
          </span>
        ))}
      </div>
    </div>
  );
}
