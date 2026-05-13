import React from 'react';

export default function About() {
  return (
    <section className="about">
      <h2>How AgileWorld works</h2>
      <p>
        A clinician records a telehealth session through the browser. While
        the call runs, AgileWorld silently captures a webcam still every two
        seconds and runs it through a facial-emotion CNN. After the session
        ends, the clinician gets a per-second timeline and post-session
        summary statistics they can review or attach to their notes.
      </p>

      <h3>The pipeline</h3>
      <ol>
        <li>
          <strong>Face detection</strong> — OpenCV's Haar cascade finds the
          subject's face and crops a padded region. Frames with no face are
          flagged but still stored.
        </li>
        <li>
          <strong>Preprocessing</strong> — bilinear resize to 224×224, scale
          to [0, 1]. A native C++17 path is available; pure-NumPy by default.
        </li>
        <li>
          <strong>CNN inference</strong> — MobileNetV2 backbone, head trained
          on the seven FER-2013 emotion classes (angry, disgust, fear, happy,
          neutral, sad, surprise). Two-stage transfer-learning fine-tune.
        </li>
        <li>
          <strong>Derived indicators</strong> — three "wellbeing" scores
          (depression / anxiety / neutral) derived from the emotion softmax
          via a transparent, documented mapping. Not from a separate model.
        </li>
        <li>
          <strong>Description</strong> — a template-based 2-3 sentence
          summary, never an LLM call. Deterministic, reviewable, free.
        </li>
        <li>
          <strong>Session aggregation</strong> — dominant emotion, distress
          fraction, emotion-transition count, and per-emotion means across
          the full session.
        </li>
      </ol>

      <h3>The honest disclosure</h3>
      <ul>
        <li>
          Facial appearance is a <em>weak</em> proxy for internal state.
          AgileWorld surfaces visible affect, not feelings.
        </li>
        <li>
          The wellbeing indicators are derived from the proxy mapping
          <em> sadness → depression cues</em>, <em>fear → anxiety cues</em>.
          They are not clinical signals and should not be treated as such.
        </li>
        <li>
          The training corpus (FER-2013) skews toward certain demographics.
          Performance varies across skin tone, age, and gender presentation.
        </li>
        <li>
          The model's per-frame top-1 accuracy on the validation split is
          modest — we surface top-2 and an "inconclusive" verdict when
          confidence falls below 45%.
        </li>
      </ul>

      <h3>Privacy posture</h3>
      <p>
        Every clinician account is isolated. Sessions and clients are scoped
        by user — no cross-tenant reads. Clients are stored under pseudonyms
        only; AgileWorld never asks for or accepts real names. Future
        production deployments will add at-rest encryption and a BAA path.
      </p>

      <h3>Not a diagnosis</h3>
      <p>
        AgileWorld is decision support for licensed clinicians. It does not
        replace a clinical interview, the DSM, or your training. Outputs are
        descriptive measurements. If you or a patient is in crisis, contact
        a crisis line or licensed mental-health professional.
      </p>
    </section>
  );
}
