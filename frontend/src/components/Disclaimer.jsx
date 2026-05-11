import React, { useState } from 'react';

export default function Disclaimer() {
  const [open, setOpen] = useState(true);
  if (!open) return null;
  return (
    <div className="disclaimer" role="alert">
      <strong>Research demo — not a medical device.</strong>
      <span>
        This tool gives an experimental indicator based on facial appearance. It
        is <em>not</em> a clinical diagnosis. If you need help, contact a
        licensed mental-health professional.
      </span>
      <button type="button" onClick={() => setOpen(false)} aria-label="dismiss">
        x
      </button>
    </div>
  );
}
