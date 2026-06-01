import React, { useMemo } from 'react';
import { SEVERITY } from '../lib/streamingRisk';

/**
 * Mid-session risk surveillance banner.
 *
 * Renders ONLY when at least one hit at severity >= 3 (active/imminent)
 * has landed during the live session. Severity 1-2 stay in the
 * post-session RiskPanel — they're not actionable mid-call and a
 * cluttered banner desensitizes the clinician to the cases that do
 * matter.
 *
 * Each hit shows phrase + context + segment timestamp. Click on a hit
 * row triggers the optional `onJumpToTimestamp` callback so the
 * SessionRecord page can scrub the audio review to that moment (when
 * the audio is being reviewed post-end; during live recording the
 * timestamp is informational).
 */
const CATEGORY_LABEL = {
  suicide_active: 'Active ideation',
  suicide_passive: 'Passive ideation',
  plan_means: 'Method / means',
  intent: 'Intent / timing',
  self_harm: 'Self-harm',
  hopelessness: 'Hopelessness',
  harm_other: 'Harm to others',
};

function fmtTime(sec) {
  if (sec == null || Number.isNaN(sec)) return '';
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return `${m}:${String(s).padStart(2, '0')}`;
}

export default function StreamingRiskBanner({
  hits = [],
  overallSeverity = 0,
  overallLabel = 'none',
  onJumpToTimestamp,
  onDismiss,
}) {
  // Only surface high-severity hits — sev >= 3 means active ideation or
  // imminent (active + plan/intent).
  const highSeverityHits = useMemo(
    () => hits.filter((h) => (h.severity ?? 0) >= 3),
    [hits],
  );
  if (highSeverityHits.length === 0 || overallSeverity < 3) return null;

  const tier = SEVERITY[overallSeverity] || SEVERITY[3];
  const title = overallSeverity === 4
    ? 'IMMINENT RISK — review immediately'
    : 'ACTIVE risk language detected';
  const body = overallSeverity === 4
    ? 'Active ideation co-occurs with a named method or stated timeline. '
      + 'Consider safety planning, reducing access to means, and a higher level of care.'
    : 'Explicit suicidal ideation or active harm-to-other language was detected. '
      + 'Pause and assess directly with the patient.';

  return (
    <div
      role="alert"
      data-testid="streaming-risk-banner"
      style={{
        borderLeft: `4px solid ${tier.color}`,
        background: '#fff5f5',
        padding: '12px 16px',
        borderRadius: 6,
        marginBottom: 16,
        boxShadow: '0 1px 3px rgba(0,0,0,0.08)',
      }}
    >
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', gap: 12 }}>
        <div>
          <strong style={{ color: tier.color, fontSize: '0.95rem', letterSpacing: 0.4 }}>
            {title}
          </strong>
          <div style={{ marginTop: 6, fontSize: '0.9rem', color: '#374151' }}>{body}</div>
        </div>
        {onDismiss && (
          <button
            type="button"
            onClick={onDismiss}
            aria-label="Acknowledge alert"
            style={{
              background: 'transparent', border: '1px solid #d1d5db',
              borderRadius: 4, padding: '4px 10px', cursor: 'pointer',
              fontSize: '0.8rem', color: '#374151',
            }}
          >
            Acknowledge
          </button>
        )}
      </div>

      <ul style={{ listStyle: 'none', padding: 0, margin: '12px 0 0 0' }}>
        {highSeverityHits.map((h, i) => (
          <li
            key={`${h.start}-${h.end}-${i}`}
            data-testid="streaming-risk-hit"
            onClick={() => onJumpToTimestamp && h.segment_start_sec != null && onJumpToTimestamp(h.segment_start_sec)}
            style={{
              padding: '8px 10px',
              borderTop: i === 0 ? 'none' : '1px solid #fecaca',
              cursor: onJumpToTimestamp && h.segment_start_sec != null ? 'pointer' : 'default',
            }}
          >
            <div style={{ display: 'flex', justifyContent: 'space-between', gap: 8 }}>
              <span style={{ fontFamily: 'monospace', color: '#991b1b' }}>
                &ldquo;{h.phrase}&rdquo;
              </span>
              <span style={{ color: '#6b7280', fontSize: '0.8rem' }}>
                {CATEGORY_LABEL[h.category] || h.category} · sev {h.severity}
                {h.segment_start_sec != null && ` · ${fmtTime(h.segment_start_sec)}`}
              </span>
            </div>
            {h.context && (
              <div style={{ marginTop: 4, fontSize: '0.85rem', color: '#4b5563', fontStyle: 'italic' }}>
                …{h.context}…
              </div>
            )}
          </li>
        ))}
      </ul>
    </div>
  );
}
