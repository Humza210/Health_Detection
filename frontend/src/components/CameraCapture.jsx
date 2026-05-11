import React, { useCallback, useRef } from 'react';
import Webcam from 'react-webcam';

const VIDEO_CONSTRAINTS = { width: 480, height: 480, facingMode: 'user' };

export default function CameraCapture({ onCapture, disabled }) {
  const webcamRef = useRef(null);

  const handleCapture = useCallback(() => {
    if (!webcamRef.current) return;
    const dataUrl = webcamRef.current.getScreenshot();
    if (!dataUrl) return;
    fetch(dataUrl)
      .then((r) => r.blob())
      .then((blob) => onCapture(blob, dataUrl));
  }, [onCapture]);

  return (
    <div className="capture">
      <Webcam
        ref={webcamRef}
        audio={false}
        screenshotFormat="image/png"
        videoConstraints={VIDEO_CONSTRAINTS}
        className="webcam"
      />
      <button type="button" onClick={handleCapture} disabled={disabled}>
        Capture from camera
      </button>
    </div>
  );
}
