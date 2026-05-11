import React from 'react';

const LABEL_TEXT = {
  depression: 'Possible signs of low mood',
  anxiety: 'Possible signs of anxiety',
  neutral: 'No strong indicators detected',
};

function Bar({ label, value }) {
  const pct = Math.round(value * 100);
  return (
    <div className="bar-row">
      <span className="bar-label">{label}</span>
      <div className="bar-track">
        <div className="bar-fill" style={{ width: `${pct}%` }} />
      </div>
      <span className="bar-pct">{pct}%</span>
    </div>
  );
}

export default function ResultDisplay({ result }) {
  if (!result) return null;
  const { scores, top_label, confidence, face_detected } = result;
  return (
    <div className="result">
      <h3>Result</h3>
      {!face_detected && (
        <p className="warning">
          No face was detected — result quality may be poor.
        </p>
      )}
      <p className="top">
        {LABEL_TEXT[top_label] || top_label}{' '}
        <span className="conf">({Math.round(confidence * 100)}% confidence)</span>
      </p>
      <Bar label="Depression cues" value={scores.depression} />
      <Bar label="Anxiety cues" value={scores.anxiety} />
      <Bar label="Neutral" value={scores.neutral} />
      <p className="fine-print">
        Reminder: this is an experimental indicator, not a diagnosis.
      </p>
    </div>
  );
}
