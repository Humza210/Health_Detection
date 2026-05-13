import React from 'react';

/**
 * Per-client longitudinal chart.
 *   bars   = one per past session, height = distress %, color = dominant emotion
 *   lines  = PHQ-9 / GAD-7 self-report scores overlaid (right axis, 0..27 / 0..21)
 *
 * Pure SVG — no chart library dependency.
 */
const EMOTION_COLOR = {
  happy: '#4cd964', neutral: '#8a93b3', surprise: '#ffd34e', sad: '#5da9ff',
  fear: '#b889ff', angry: '#ff6b6b', disgust: '#7ad95a',
};

const MEASURE_COLOR = {
  phq9: '#ff6b6b',  // depression — red
  gad7: '#b889ff',  // anxiety — purple
};

const MEASURE_MAX = { phq9: 27, gad7: 21 };

export default function ClientTrendChart({ points = [], assessments = [], height = 240 }) {
  if (!points.length && !assessments.length) {
    return <p className="muted-label">No sessions or scores yet — once you record some, the trend will show here.</p>;
  }

  const width = 800;
  const padding = { top: 16, right: 48, bottom: 38, left: 36 };
  const innerW = width - padding.left - padding.right;
  const innerH = height - padding.top - padding.bottom;

  // Time range spans both bars and assessment dots
  const allTimes = [
    ...points.map((p) => new Date(p.started_at).getTime()),
    ...assessments.map((a) => new Date(a.administered_at).getTime()),
  ];
  const tMin = allTimes.length ? Math.min(...allTimes) : 0;
  const tMax = allTimes.length ? Math.max(...allTimes) : 1;
  const tRange = tMax - tMin || 1;

  const xOf = (t) => padding.left + ((t - tMin) / tRange) * innerW;
  const yLeft = (v) => padding.top + (1 - v) * innerH;          // distress 0..1
  const yRight = (v, max) => padding.top + (1 - v / max) * innerH;

  // bars: width based on density
  const barW = points.length ? Math.max(8, Math.min(24, innerW / (points.length * 1.6))) : 12;

  const yTicks = [0, 0.25, 0.5, 0.75, 1.0];

  // group assessments by measure for polylines
  const byMeasure = {};
  assessments.forEach((a) => {
    if (!byMeasure[a.measure]) byMeasure[a.measure] = [];
    byMeasure[a.measure].push(a);
  });
  Object.values(byMeasure).forEach((arr) => arr.sort((a, b) => new Date(a.administered_at) - new Date(b.administered_at)));

  return (
    <div className="timeline-wrap">
      <svg
        viewBox={`0 0 ${width} ${height}`}
        preserveAspectRatio="xMidYMid meet"
        role="img"
        aria-label="Client distress trend with outcome measures"
        className="timeline-svg"
      >
        {/* gridlines (left axis = distress %) */}
        {yTicks.map((y) => (
          <g key={`gy-${y}`}>
            <line
              x1={padding.left} x2={width - padding.right}
              y1={yLeft(y)} y2={yLeft(y)}
              stroke="#1f2748" strokeDasharray="3 4"
            />
            <text x={padding.left - 6} y={yLeft(y) + 4} fontSize="10" fill="#8a93b3" textAnchor="end">
              {Math.round(y * 100)}%
            </text>
          </g>
        ))}
        {/* right-axis labels (PHQ-9 ceiling 27) */}
        <text x={width - padding.right + 6} y={yLeft(1) + 4} fontSize="10" fill="#8a93b3">27</text>
        <text x={width - padding.right + 6} y={yLeft(0.5) + 4} fontSize="10" fill="#8a93b3">14</text>
        <text x={width - padding.right + 6} y={yLeft(0) + 4} fontSize="10" fill="#8a93b3">0</text>

        {/* session bars */}
        {points.map((p) => {
          const x = xOf(new Date(p.started_at).getTime()) - barW / 2;
          const top = yLeft(p.distress_pct || 0);
          const h = innerH - (top - padding.top);
          const fill = EMOTION_COLOR[p.dominant_emotion] || '#5da9ff';
          return (
            <rect
              key={p.session_id}
              x={x}
              y={top}
              width={barW}
              height={Math.max(2, h)}
              fill={fill}
              rx="3"
              opacity="0.85"
            >
              <title>
                {p.session_label}: distress {Math.round((p.distress_pct || 0) * 100)}%
                {p.dominant_emotion ? `, dominant ${p.dominant_emotion}` : ''}
              </title>
            </rect>
          );
        })}

        {/* assessment polylines (one per measure) */}
        {Object.entries(byMeasure).map(([measure, arr]) => {
          const color = MEASURE_COLOR[measure] || '#5da9ff';
          const max = MEASURE_MAX[measure] || 100;
          const pts = arr
            .map((a) => `${xOf(new Date(a.administered_at).getTime())},${yRight(a.score, max)}`)
            .join(' ');
          return (
            <g key={measure}>
              <polyline points={pts} fill="none" stroke={color} strokeWidth="2" strokeLinejoin="round" />
              {arr.map((a) => (
                <circle
                  key={a.measure + a.administered_at}
                  cx={xOf(new Date(a.administered_at).getTime())}
                  cy={yRight(a.score, max)}
                  r="4"
                  fill={color}
                  stroke="#0b1020"
                  strokeWidth="1"
                >
                  <title>{`${measure.toUpperCase()}: ${a.score} (${a.severity}) on ${new Date(a.administered_at).toLocaleDateString()}`}</title>
                </circle>
              ))}
            </g>
          );
        })}
      </svg>
      <div className="timeline-legend">
        <span className="legend-item">
          <span className="dot" style={{ background: '#5da9ff' }} /> bars = session distress %
        </span>
        {Object.keys(byMeasure).map((m) => (
          <span key={m} className="legend-item">
            <span className="dot" style={{ background: MEASURE_COLOR[m] }} /> {m.toUpperCase()} (right axis)
          </span>
        ))}
      </div>
    </div>
  );
}
