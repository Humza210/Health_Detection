import React from 'react';
import { Link } from 'react-router-dom';
import { MODULES } from '../modules';

/**
 * Platform module directory. Lists every Tessera module — live and
 * planned — so the signed-in user can pick one to enter. The Telehealth
 * tile links into its sub-app; planned tiles show a "coming soon" badge.
 */
export default function Modules() {
  return (
    <section>
      <div className="page-header">
        <div>
          <h2>Tessera modules</h2>
          <p className="page-sub">
            Each module is a self-contained decision-support tool for a
            specific clinical setting. Pick one to enter.
          </p>
        </div>
      </div>

      <div className="value-grid" style={{ marginTop: 8 }}>
        {MODULES.map((m) => {
          const live = m.status === 'live';
          const content = (
            <>
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 8 }}>
                <h3 style={{ margin: 0 }}>{m.name}</h3>
                {!live && <span className="risk-sev passive">Coming soon</span>}
              </div>
              <p style={{ color: 'var(--ink-2)', marginBottom: 8 }}>{m.tagline}</p>
              <p className="fine-print" style={{ marginTop: 0 }}>{m.description}</p>
              <p className="fine-print" style={{ marginTop: 8, marginBottom: 0 }}>
                <strong style={{ color: 'var(--ink-2)' }}>For:</strong> {m.audience}
              </p>
            </>
          );
          return live ? (
            <Link
              key={m.id}
              to={m.path}
              className="value-card"
              style={{ display: 'block', textDecoration: 'none', color: 'inherit' }}
            >
              {content}
            </Link>
          ) : (
            <div
              key={m.id}
              className="value-card"
              aria-disabled="true"
              style={{ opacity: 0.7 }}
            >
              {content}
            </div>
          );
        })}
      </div>
    </section>
  );
}
