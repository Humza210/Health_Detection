import React from 'react';

export default function About() {
  return (
    <section className="about" style={{ maxWidth: 720 }}>
      <div className="page-header">
        <div>
          <h2>How Tessera works</h2>
          <p className="page-sub">
            A multimodal decision-support layer for telehealth therapy.
            Composed of small clinical signals — affect, language, longitudinal
            trend — surfaced to the clinician at the moments they matter.
          </p>
        </div>
      </div>

      <h3>The session pipeline</h3>
      <ol>
        <li>
          <strong>Face detection.</strong> OpenCV's YuNet (C++ DNN backend,
          ONNX) finds the subject's face frame by frame. Robust to beards,
          off-angle, partial occlusion; ~3× faster than a Haar cascade.
        </li>
        <li>
          <strong>Preprocessing.</strong> Bilinear resize to 224×224 plus
          [0,1] normalisation, routed through a native C++17 / SSE2 kernel
          when available (NumPy fallback otherwise).
        </li>
        <li>
          <strong>Affect inference.</strong> EfficientNetB0 backbone fine-tuned
          on FER-2013 + RAF-DB across seven classes (angry, disgust, fear,
          happy, neutral, sad, surprise). Per-frame softmax distribution.
        </li>
        <li>
          <strong>HMM smoothing.</strong> Viterbi over the per-frame softmax,
          with a "stickiness" prior, collapses sub-second flickers into
          clinically-meaningful runs. Reported transitions reflect real
          affect changes, not classifier noise.
        </li>
        <li>
          <strong>Local Whisper transcription.</strong> Faster-whisper /
          CTranslate2 transcribes consented audio on the server. Audio bytes
          are deleted immediately after STT; only timed text segments persist.
        </li>
        <li>
          <strong>Risk-language scan.</strong> Aho-Corasick automaton over a
          C-SSRS-aligned lexicon (~100 phrases across seven categories) flags
          ideation, plan, means, intent, hopelessness, and harm-to-other in
          O(n + matches). Decision support, not triage.
        </li>
        <li>
          <strong>Clinical note draft.</strong> Claude (Haiku 4.5 by default)
          drafts a SOAP note from the affect summary, transcript, and any
          PHQ-9 / GAD-7 outcomes. The clinician edits and signs the final.
        </li>
      </ol>

      <h3>Honest disclosure</h3>
      <ul>
        <li>
          Visible facial affect is a <em>weak</em> proxy for internal state.
          Tessera surfaces affect, not feelings.
        </li>
        <li>
          The training corpora skew toward certain demographics. Performance
          varies across skin tone, age, and gender presentation.
        </li>
        <li>
          The risk-language scanner uses literal phrase matching against a
          curated lexicon. It will miss paraphrased language and may surface
          false positives. Use it as a re-listening cue, not a determination.
        </li>
        <li>
          The AI-drafted SOAP note is unsigned until a licensed clinician
          reviews and accepts it.
        </li>
      </ul>

      <h3>Privacy posture</h3>
      <p>
        Every clinician account is tenant-isolated. Sessions and clients are
        scoped to the signed-in user. Clients are stored under pseudonyms
        only — Tessera never asks for or stores real names. Audio bytes are
        held in memory long enough to transcribe and then discarded.
        Encryption-at-rest and a BAA path are on the roadmap before any
        real PHI deployment.
      </p>

      <h3>Not a medical device</h3>
      <p>
        Tessera is decision-support for licensed clinicians. It does not
        replace a clinical interview, the DSM, or your training. If you or a
        patient is in crisis, contact a local crisis line. In the US, dial or
        text <strong>988</strong>.
      </p>
    </section>
  );
}
