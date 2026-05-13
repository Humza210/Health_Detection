import React from 'react';
import { api } from '../api/client';

function formatTime(sec) {
  const total = Math.max(0, Math.round(sec));
  const m = Math.floor(total / 60).toString().padStart(2, '0');
  const s = (total % 60).toString().padStart(2, '0');
  return `${m}:${s}`;
}

export default function TranscriptPanel({ session, onSessionUpdated }) {
  const transcript = session.transcript;
  const consent = session.consent || {};
  const hasConsent = !!consent.audio_consent && !!consent.recording_consent;

  async function handleDelete() {
    if (!window.confirm(
      'Delete this transcript? The session keeps everything else (frames, summary, notes).'
    )) return;
    try {
      await api.deleteTranscript(session.id);
      onSessionUpdated?.({ ...session, transcript: null });
    } catch (e) {
      window.alert(`Failed to delete: ${e.message}`);
    }
  }

  if (!transcript) {
    return (
      <section className="transcript-panel transcript-empty">
        <h3>Session transcript</h3>
        <p className="muted-label">
          {hasConsent
            ? 'No transcript captured for this session.'
            : 'Audio recording was not consented to — transcription unavailable.'}
        </p>
      </section>
    );
  }

  return (
    <section className="transcript-panel">
      <header className="transcript-header">
        <div>
          <h3>Session transcript</h3>
          <p className="muted-label">
            Whisper {transcript.model} · {transcript.language.toUpperCase()} ·
            {' '}{Math.round(transcript.duration_sec)} sec audio ·
            {' '}{transcript.segments.length} segments
          </p>
        </div>
        <button type="button" className="danger-btn" onClick={handleDelete}>
          Delete transcript
        </button>
      </header>

      <div className="transcript-segments">
        {transcript.segments.map((seg, i) => (
          <div className="transcript-segment" key={`${seg.start}-${i}`}>
            <span className="transcript-time">{formatTime(seg.start)}</span>
            <span className="transcript-text">{seg.text}</span>
          </div>
        ))}
      </div>

      <p className="fine-print">
        Audio bytes were deleted on the server immediately after
        transcription. Only the text + segment timings shown here are
        retained. Transcripts are protected as PHI under HIPAA — restrict
        access to authorised clinicians.
      </p>
    </section>
  );
}
