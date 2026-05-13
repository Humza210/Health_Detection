import React, { useState } from 'react';

/**
 * Risk-language panel — surfaces C-SSRS-aligned hits from the transcript.
 *
 * The backend Aho-Corasick scanner annotates every transcribed session
 * with a `risk` block. This panel renders that block as a ranked,
 * collapsible list so the clinician can scan for high-severity language
 * without re-reading the entire transcript.
 *
 * Decision-support, not triage. Every hit shows the surrounding context
 * so the clinician can judge whether it is a true clinical concern or a
 * benign turn of phrase ("kill it at karaoke"). False positives are
 * expected; false negatives are still possible.
 */
const SEVERITY_CLASS = {
  4: 'risk-sev imminent',
  3: 'risk-sev active',
  2: 'risk-sev passive',
  1: 'risk-sev base',
  0: 'risk-sev none',
};

const CATEGORY_LABEL = {
  suicide_active: 'Active suicidal ideation',
  suicide_passive: 'Passive ideation',
  plan_means: 'Method / means',
  intent: 'Intent / timing',
  self_harm: 'Self-harm',
  hopelessness: 'Hopelessness',
  harm_other: 'Harm to others',
};

const OVERALL_BANNER = {
  imminent: {
    title: 'IMMINENT RISK — review immediately',
    body:
      'Active ideation co-occurs with a named method or stated timeline. '
      + 'C-SSRS guidance: complete a safety plan, reduce access to means, '
      + 'consider higher level of care.',
  },
  active: {
    title: 'ACTIVE RISK — clinical review required',
    body:
      'Explicit suicidal ideation or active intent toward others was '
      + 'detected. Conduct a structured C-SSRS interview before session end.',
  },
  passive: {
    title: 'Passive ideation flagged',
    body:
      'Patient used language suggesting passive death wishes. Not, by '
      + 'itself, imminent risk — but worth probing with a structured tool.',
  },
  risk: {
    title: 'Risk language flagged',
    body:
      'Hopelessness, self-harm, or harm-to-other language detected. Worth '
      + 'returning to in session.',
  },
  none: null,
};

export default function RiskPanel({ session }) {
  const [expanded, setExpanded] = useState(false);
  const risk = session?.transcript?.risk;
  if (!risk || !risk.hits || risk.hits.length === 0) {
    if (!session?.transcript) return null;
    return (
      <section className="risk-panel risk-empty">
        <h3>Risk-language scan</h3>
        <p className="muted-label">
          No C-SSRS-aligned risk language detected in this transcript.
          (Decision-support only — clinician judgement remains the source
          of truth.)
        </p>
      </section>
    );
  }

  const banner = OVERALL_BANNER[risk.overall_label];
  const sortedHits = [...risk.hits].sort(
    (a, b) => b.severity - a.severity || a.start - b.start
  );
  const visible = expanded ? sortedHits : sortedHits.slice(0, 5);

  return (
    <section className="risk-panel">
      <header className="risk-header">
        <h3>Risk-language scan</h3>
        <span className={SEVERITY_CLASS[risk.overall_severity] || 'risk-sev none'}>
          {risk.overall_label.toUpperCase()}
        </span>
      </header>

      {banner && (
        <div className={`risk-banner risk-banner-${risk.overall_label}`}>
          <strong>{banner.title}</strong>
          <p>{banner.body}</p>
        </div>
      )}

      <ul className="risk-categories">
        {Object.entries(risk.by_category).map(([cat, count]) => (
          <li key={cat}>
            <span className="risk-cat-label">{CATEGORY_LABEL[cat] || cat}</span>
            <span className="risk-cat-count">{count}</span>
          </li>
        ))}
      </ul>

      <ol className="risk-hit-list">
        {visible.map((h, i) => (
          <li key={`${h.start}-${i}`}>
            <div className="risk-hit-row">
              <span className={SEVERITY_CLASS[h.severity] || 'risk-sev none'}>
                {CATEGORY_LABEL[h.category] || h.category}
              </span>
              <code className="risk-phrase">“{h.phrase}”</code>
            </div>
            <p className="risk-context">…{h.context}…</p>
          </li>
        ))}
      </ol>

      {sortedHits.length > 5 && (
        <button
          type="button"
          className="link-btn"
          onClick={() => setExpanded((v) => !v)}
        >
          {expanded
            ? 'Show top 5 only'
            : `Show all ${sortedHits.length} hits`}
        </button>
      )}

      <p className="fine-print">
        Decision-support only. The scanner uses a literal phrase lexicon
        (C-SSRS-aligned, not exhaustive) and may surface false positives
        or miss paraphrased language. Use a structured C-SSRS interview
        for clinical risk determination.
      </p>
    </section>
  );
}
