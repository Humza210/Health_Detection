import React, { useState } from 'react';

/**
 * Consent gate — shown before any recording starts.
 *
 * Why this exists (compliance):
 *   - HIPAA: the patient must give informed consent for capture + use of
 *     PHI. The clinician attests they have obtained that consent.
 *   - State two-party-consent recording laws (IL 720 ILCS 5/14-2,
 *     CA Penal Code §632, MA, MD, PA, WA, etc.): audio recording without
 *     all-parties consent is a criminal offence in those states. The
 *     clinician confirms patient consent explicitly.
 *   - Illinois BIPA (740 ILCS 14): facial geometry processing requires
 *     written informed consent. The clinician attests separately.
 *
 * The gate refuses to enable the Start button until all three boxes are
 * checked. The attestation timestamps are persisted with the session.
 */
const JURISDICTIONS = [
  { value: 'US-IL', label: 'Illinois (US-IL) — two-party recording consent, BIPA' },
  { value: 'US-CA', label: 'California (US-CA) — two-party recording consent, CCPA/CPRA' },
  { value: 'US-MA', label: 'Massachusetts (US-MA) — two-party recording consent' },
  { value: 'US-MD', label: 'Maryland (US-MD) — two-party recording consent' },
  { value: 'US-PA', label: 'Pennsylvania (US-PA) — two-party recording consent' },
  { value: 'US-WA', label: 'Washington (US-WA) — biometric privacy + two-party' },
  { value: 'US-NY', label: 'New York (US-NY) — SHIELD Act, one-party' },
  { value: 'US-TX', label: 'Texas (US-TX) — CUBI biometric law, one-party' },
  { value: 'US-OTHER', label: 'Other US state' },
  { value: 'OTHER', label: 'Outside the US' },
];

export default function ConsentGate({
  consent, onChange, audioEnabled, onAudioToggle,
  transcriptionAvailable = true,
}) {
  const [expanded, setExpanded] = useState(false);

  function set(field, value) {
    onChange({ ...consent, [field]: value });
  }

  return (
    <section className="consent-gate">
      <header className="consent-header">
        <h3>Pre-session consent</h3>
        <button
          type="button"
          className="link-btn"
          onClick={() => setExpanded((v) => !v)}
        >
          {expanded ? 'Hide details' : 'Why this is required'}
        </button>
      </header>

      {expanded && (
        <div className="consent-detail">
          <p>
            AgileWorld processes facial-emotion data and (optionally) session
            audio. Under HIPAA, US state two-party-consent recording laws
            (Illinois, California, Massachusetts, Maryland, Pennsylvania,
            Washington, and others), and Illinois BIPA (facial geometry),
            <strong> patient consent is required before recording starts</strong>.
            The boxes below attest that you, the clinician, have already
            obtained that consent and are responsible for documenting it
            in the patient's record.
          </p>
          <p className="fine-print">
            AgileWorld is a research / decision-support tool. It is not a
            certified HIPAA-compliant platform yet — request a BAA before
            using with PHI in production.
          </p>
        </div>
      )}

      <label className="consent-row">
        <input
          type="checkbox"
          checked={!!consent.recording_consent}
          onChange={(e) => set('recording_consent', e.target.checked)}
        />
        <span>
          The patient has given informed consent for <strong>webcam capture
          and facial-emotion analysis</strong> for the duration of this session.
        </span>
      </label>

      <label className="consent-row">
        <input
          type="checkbox"
          checked={!!consent.audio_consent}
          onChange={(e) => set('audio_consent', e.target.checked)}
          disabled={!audioEnabled}
        />
        <span>
          The patient has given <strong>explicit audio-recording consent</strong>{' '}
          (required for transcription; mandatory in two-party-consent
          jurisdictions including Illinois under 720 ILCS 5/14-2).
        </span>
      </label>

      <label className="consent-row">
        <input
          type="checkbox"
          checked={!!consent.clinician_attestation}
          onChange={(e) => set('clinician_attestation', e.target.checked)}
        />
        <span>
          I attest that I have <strong>documented the above consents</strong> in
          the patient's record and that I am responsible for compliance with
          HIPAA, applicable state law, and my licensing board's requirements.
        </span>
      </label>

      <label className="consent-row consent-jurisdiction">
        <span className="muted-label">Patient's jurisdiction (for audit)</span>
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

      <label className={`consent-row consent-toggle${!transcriptionAvailable ? ' disabled' : ''}`}>
        <input
          type="checkbox"
          checked={audioEnabled && transcriptionAvailable}
          disabled={!transcriptionAvailable}
          onChange={(e) => onAudioToggle(e.target.checked)}
        />
        <span>
          Record audio for transcription (Whisper, runs locally on the
          server — audio bytes are deleted immediately after STT).
          {!transcriptionAvailable && (
            <em className="muted-label" style={{ display: 'block', marginTop: 4 }}>
              Transcription is disabled on this deployment (server-side
              ENABLE_TRANSCRIPTION=false). Video-only sessions still work.
            </em>
          )}
        </span>
      </label>
    </section>
  );
}
