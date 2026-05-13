import React, { useState } from 'react';

export default function Disclaimer() {
  const [open, setOpen] = useState(true);
  if (!open) return null;
  return (
    <div className="disclaimer" role="alert">
      <strong>Clinical decision support · not a diagnostic tool.</strong>
      <span>
        AgileWorld surfaces visible facial affect to help clinicians review
        sessions. It is <em>not</em> a medical device and does <em>not</em>
        diagnose mental-health conditions. Use alongside, never instead of,
        clinical judgement.
      </span>
      <button type="button" onClick={() => setOpen(false)} aria-label="dismiss">
        ×
      </button>
    </div>
  );
}
