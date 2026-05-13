import React, { useEffect, useState } from 'react';
import { api } from '../api/client';

/**
 * AI clinical-note drafter — sits on the SessionDetail page.
 *
 * Flow:
 *   1. Therapist clicks "Generate clinical note draft" → POST /sessions/{id}/note-draft
 *      → backend calls Claude → returns the session with note_draft populated.
 *   2. We render note_final (or note_draft if no edits saved yet) in a textarea.
 *   3. Therapist edits, clicks "Save note" → PATCH /sessions/{id}/note.
 *   4. Therapist can re-generate any time — overwrites note_draft but keeps note_final.
 */
export default function NoteDraftPanel({ session, onSessionUpdated }) {
  const draft = session.note_draft || '';
  const final = session.note_final || '';
  const initial = final || draft;

  const [text, setText] = useState(initial);
  const [generating, setGenerating] = useState(false);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState(null);
  const [info, setInfo] = useState(null);

  // Keep local state in sync when the parent re-fetches the session
  useEffect(() => {
    setText(final || draft);
  }, [draft, final]);

  async function handleGenerate() {
    setGenerating(true);
    setError(null);
    setInfo(null);
    try {
      const updated = await api.generateNoteDraft(session.id);
      onSessionUpdated?.(updated);
      // Don't auto-overwrite the therapist's saved edits — surface new draft below
      setInfo('A new draft was generated. Compare and copy what you want into the editor.');
    } catch (e) {
      setError(e.message || 'Failed to generate draft.');
    } finally {
      setGenerating(false);
    }
  }

  async function handleSave() {
    if (!text.trim()) {
      setError('Note is empty.');
      return;
    }
    setSaving(true);
    setError(null);
    setInfo(null);
    try {
      const updated = await api.saveNoteFinal(session.id, text);
      onSessionUpdated?.(updated);
      setInfo('Saved.');
    } catch (e) {
      setError(e.message || 'Failed to save.');
    } finally {
      setSaving(false);
    }
  }

  function handleCopyDraft() {
    setText(draft);
    setInfo('Loaded latest AI draft into the editor.');
  }

  return (
    <section className="note-panel">
      <div className="note-header">
        <div>
          <h3>Clinical note (SOAP)</h3>
          <p className="muted-label">
            AI-drafted, therapist-edited. Never the final clinical record on its own.
          </p>
        </div>
        <div className="note-actions">
          <button type="button" onClick={handleGenerate} disabled={generating}>
            {generating ? 'Generating…' : draft ? 'Re-generate draft' : 'Generate draft'}
          </button>
          <button
            type="button"
            className="primary-btn"
            onClick={handleSave}
            disabled={saving || !text.trim()}
          >
            {saving ? 'Saving…' : 'Save note'}
          </button>
        </div>
      </div>

      <textarea
        className="note-textarea"
        value={text}
        onChange={(e) => setText(e.target.value)}
        rows={16}
        placeholder="Click 'Generate draft' for an AI starting point, or type your note here."
      />

      {draft && final && text !== draft && (
        <button type="button" className="link-btn" onClick={handleCopyDraft}>
          Load the latest AI draft into the editor (replaces current text)
        </button>
      )}

      {info && <p className="info">{info}</p>}
      {error && <p className="error">{error}</p>}

      <p className="fine-print">
        Draft generated with Claude. Always review and edit before treating as a clinical record.
      </p>
    </section>
  );
}
