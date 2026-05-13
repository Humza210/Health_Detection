import React from 'react';

/**
 * Per-client longitudinal chart — one bar per past session, height = distress %,
 * color-coded by dominant emotion. Pure SVG, no deps.
 */
const EMOTION_COLOR = {
  happy: '#4cd964', neutral: '#8a93b3', surprise: '#ffd34e', sad: '#5da9ff',
  fear: '#b889ff', angry: '#ff6b6b', disgust: '#7ad95a',
};

export default function ClientTrendChart({ points = [], height = 200 }) {
  if (!points.length) {
    return <p className="muted-label">No sessions yet — once you record some, the trend will show here.</p>;
  }

  const width = 800;
  const padding = { top: 16, right: 12, bottom: 36, left: 36 };
  const innerW = width - padding.left - padding.right;
  const innerH = height - padding.top - padding.bottom;

  // x position by index (sessions in chronological order)
  const n = points.length;
  const slot = innerW / Math.max(n, 1);
  const barW = Math.max(8, Math.min(28, slot * 0.7));
  const xOf = (i) => padding.left + i * slot + (slot - barW) / 2;
  const yOf = (v) => padding.top + (1 - v) * innerH;

  const yTicks = [0, 0.25, 0.5, 0.75, 1.0];

  return (
    <div className="timeline-wrap">
      <svg
        viewBox={`0 0 ${width} ${height}`}
        preserveAspectRatio="xMidYMid meet"
        role="img"
        aria-label="Distress trend across sessions"
        className="timeline-svg"
      >
        {yTicks.map((y) => (
          <g key={`gy-${y}`}>
            <line
              x1={padding.left} x2={width - padding.right}
              y1={yOf(y)} y2={yOf(y)}
              stroke="#1f2748" strokeDasharray="3 4"
            />
            <text x={padding.left - 6} y={yOf(y) + 4} fontSize="10" fill="#8a93b3" textAnchor="end">
              {Math.round(y * 100)}%
            </text>
          </g>
        ))}

        {points.map((p, i) => {
          const h = innerH - (yOf(p.distress_pct || 0) - padding.top);
          const fill = EMOTION_COLOR[p.dominant_emotion] || '#5da9ff';
          return (
            <g key={p.session_id}>
              <rect
                x={xOf(i)}
                y={yOf(p.distress_pct || 0)}
                width={barW}
                height={Math.max(2, h)}
                fill={fill}
                rx="3"
                opacity="0.85"
              >
                <title>
                  {p.session_label}: distress {Math.round((p.distress_pct || 0) * 100)}%, dominant {p.dominant_emotion || 'n/a'}
                </title>
              </rect>
              <text
                x={xOf(i) + barW / 2}
                y={height - 20}
                fontSize="9"
                fill="#8a93b3"
                textAnchor="middle"
              >
                {new Date(p.started_at).toLocaleDateString(undefined, { month: 'short', day: 'numeric' })}
              </text>
              <text
                x={xOf(i) + barW / 2}
                y={height - 8}
                fontSize="9"
                fill="#8a93b3"
                textAnchor="middle"
              >
                {p.dominant_emotion || ''}
              </text>
            </g>
          );
        })}
      </svg>
      <p className="muted-label" style={{ marginTop: 8 }}>
        Bar height = distress % for the session. Bar color = dominant emotion.
      </p>
    </div>
  );
}
