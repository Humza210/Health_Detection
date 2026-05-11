import React from 'react';

export default function About() {
  return (
    <section className="about">
      <h2>How this works</h2>
      <p>
        A MobileNetV2 CNN, fine-tuned on facial-affect datasets, produces three
        scores per image: depression-like cues, anxiety-like cues, and neutral.
        Inputs are face-cropped via OpenCV's Haar cascade. A native C++
        preprocessor handles resize and normalisation; predictions are cached
        per image hash to avoid recomputation.
      </p>
      <h3>Limits</h3>
      <ul>
        <li>Facial appearance is at best a weak proxy for mental-health states.</li>
        <li>The model can mis-fire on uncommon poses, low light, or partial faces.</li>
        <li>Datasets used to train similar models are biased toward certain demographics.</li>
      </ul>
      <h3>Not a diagnosis</h3>
      <p>
        Treat results as a curiosity, not advice. If you're worried about
        yourself or someone else, talk to a doctor or a crisis line.
      </p>
    </section>
  );
}
