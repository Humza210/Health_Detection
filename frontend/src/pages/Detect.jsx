import React, { useState } from 'react';
import CameraCapture from '../components/CameraCapture';
import PhotoUpload from '../components/PhotoUpload';
import ResultDisplay from '../components/ResultDisplay';
import { api } from '../api/client';

export default function Detect() {
  const [preview, setPreview] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  async function submit(blob, previewUrl) {
    setPreview(previewUrl);
    setResult(null);
    setError(null);
    setLoading(true);
    try {
      const r = await api.predict(blob);
      setResult(r);
    } catch (e) {
      setError(e.message || 'Prediction failed');
    } finally {
      setLoading(false);
    }
  }

  return (
    <section className="detect">
      <h2>Detect</h2>
      <div className="detect-grid">
        <div>
          <CameraCapture onCapture={submit} disabled={loading} />
          <PhotoUpload onUpload={submit} disabled={loading} />
        </div>
        <div className="preview-pane">
          {preview && <img src={preview} alt="preview" className="preview" />}
          {loading && <p>Analysing...</p>}
          {error && <p className="error">{error}</p>}
          <ResultDisplay result={result} />
        </div>
      </div>
    </section>
  );
}
