import React from 'react';
import EmotionPanel from './EmotionPanel';

const INDICATOR_META = {
  depression: { label: 'Depression cues', color: '#5da9ff' },
  anxiety:    { label: 'Anxiety cues',    color: '#b889ff' },
  neutral:    { label: 'Calm / neutral',  color: '#4cd964' },
};

function indicatorVerdict(top, confidence) {
  if (confidence < 0.45) return 'Inconclusive — model is uncertain';
  if (top === 'neutral') return 'No strong wellbeing indicators';
  if (top === 'depression') return 'Possible low-mood cues detected';
  if (top === 'anxiety') return 'Possible anxiety-like cues detected';
  return top;
}

function IndicatorsPanel({ indicators, topIndicator, confidence }) {
  if (!indicators) return null;
  const sorted = Object.keys(indicators).sort((a, b) => indicators[b] - indicators[a]);
  return (
    <section className="indicators-panel" aria-label="Wellbeing indicators">
      <div className="indicators-header">
        <h3>Wellbeing indicators</h3>
        <span className="experimental-tag">experimental · derived</span>
      </div>
      <p className="verdict">{indicatorVerdict(topIndicator, confidence)}</p>
      {sorted.map((k) => {
        const meta = INDICATOR_META[k] || { label: k, color: '#5da9ff' };
        const pct = Math.round((indicators[k] || 0) * 100);
        return (
          <div className="bar-row" key={k}>
            <span className="bar-label">
              <span className="dot" style={{ background: meta.color }} aria-hidden="true" />
              {meta.label}
            </span>
            <div className="bar-track">
              <div className="bar-fill" style={{ width: `${pct}%`, background: meta.color }} />
            </div>
            <span className="bar-pct">{pct}%</span>
          </div>
        );
      })}
      <p className="fine-print">
        These three indicators are computed from the facial emotion above
        (depression ← sadness, anxiety ← fear, neutral ← happy + neutral).
        Not a clinical diagnosis.
      </p>
    </section>
  );
}

function DescriptionCard({ text }) {
  if (!text) return null;
  return (
    <section className="description-card" aria-label="Result summary">
      <p className="description-label">In plain words</p>
      <p className="description-text">{text}</p>
    </section>
  );
}

export default function ResultDisplay({ result }) {
  if (!result) return null;
  const {
    emotion,
    top_emotion,
    emotion_confidence,
    indicators,
    top_indicator,
    indicator_confidence,
    description,
    face_detected,
  } = result;

  return (
    <div className="result">
      {!face_detected && (
        <p className="warning">
          No face was detected — results may be unreliable. Try a clearer, well-lit, front-facing photo.
        </p>
      )}

      <DescriptionCard text={description} />

      <EmotionPanel
        emotion={emotion}
        topEmotion={top_emotion}
        confidence={emotion_confidence}
      />

      <IndicatorsPanel
        indicators={indicators}
        topIndicator={top_indicator}
        confidence={indicator_confidence}
      />
    </div>
  );
}
