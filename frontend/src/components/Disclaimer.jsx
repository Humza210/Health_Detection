import React, { useState } from 'react';

const DISMISS_KEY = 'tessera.disclaimer_dismissed';

export default function Disclaimer() {
  const [open, setOpen] = useState(() => {
    try { return localStorage.getItem(DISMISS_KEY) !== '1'; }
    catch { return true; }
  });
  if (!open) return null;
  function dismiss() {
    setOpen(false);
    try { localStorage.setItem(DISMISS_KEY, '1'); } catch { /* ignore */ }
  }
  return (
    <div className="disclaimer" role="status">
      <strong>Decision support · not a diagnosis.</strong>
      <span>
        Tessera surfaces visible signals — affect, language, longitudinal trend —
        to assist a clinician's review. It is not a medical device and does not
        diagnose mental-health conditions.
      </span>
      <button type="button" onClick={dismiss} aria-label="Dismiss disclaimer">×</button>
    </div>
  );
}
