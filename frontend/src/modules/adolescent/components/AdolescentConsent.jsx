import React from 'react';

/**
 * Three-track consent gate for adolescent screening.
 *
 * Minors require dual consent (guardian/parent) + assent (the student
 * understands and agrees). The counselor attests they verified both.
 * Jurisdiction is captured for audit (FERPA / COPPA / state student-
 * privacy laws apply differently).
 */
const JURISDICTIONS = [
  { value: 'US-CA', label: 'California — CalEdCode + AB375 student-privacy' },
  { value: 'US-IL', label: 'Illinois — SOPPA' },
  { value: 'US-NY', label: 'New York — Education Law §2-d' },
  { value: 'US-TX', label: 'Texas — TEC §32.151+ (SBOPS)' },
  { value: 'US-FL', label: 'Florida — FERPA-aligned student records rule' },
  { value: 'US-OTHER', label: 'Other US state' },
  { value: 'OTHER', label: 'Outside the US' },
];

export default function AdolescentConsent({ consent, onChange }) {
  function set(field, value) { onChange({ ...consent, [field]: value }); }
  return (
    <section className="consent-gate">
      <header className="consent-header">
        <h3>Pre-screening consent</h3>
        <span className="risk-sev passive">Required</span>
      </header>

      <p style={{ fontSize: 13, color: 'var(--ink-2)', marginTop: 0 }}>
        Adolescent screenings collect facial-affect and voice data from a
        minor. Guardian consent + student assent + counselor attestation
        are required before screening begins.
      </p>

      <label className="consent-row">
        <input
          type="checkbox"
          checked={!!consent.guardian_consent}
          onChange={(e) => set('guardian_consent', e.target.checked)}
        />
        <span>
          A <strong>parent or guardian</strong> has consented to this
          screening (or the school's standing consent for mental-health
          services applies).
        </span>
      </label>

      <label className="consent-row">
        <input
          type="checkbox"
          checked={!!consent.student_assent}
          onChange={(e) => set('student_assent', e.target.checked)}
        />
        <span>
          The <strong>student has been informed</strong> about what is being
          recorded (webcam frames + voice prompts) and why, and has
          assented to participate.
        </span>
      </label>

      <label className="consent-row">
        <input
          type="checkbox"
          checked={!!consent.counselor_attestation}
          onChange={(e) => set('counselor_attestation', e.target.checked)}
        />
        <span>
          I, the counselor, <strong>attest</strong> that I verified the
          above consents and that the screening environment is appropriate
          (private space, no third parties).
        </span>
      </label>

      <label className="consent-row consent-jurisdiction">
        <span className="muted-label">Jurisdiction (for audit)</span>
        <select
          value={consent.jurisdiction || ''}
          onChange={(e) => set('jurisdiction', e.target.value)}
        >
          <option value="">Select…</option>
          {JURISDICTIONS.map((j) => (
            <option key={j.value} value={j.value}>{j.label}</option>
          ))}
        </select>
      </label>
    </section>
  );
}
