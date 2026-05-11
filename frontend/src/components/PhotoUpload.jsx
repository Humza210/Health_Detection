import React, { useRef } from 'react';

export default function PhotoUpload({ onUpload, disabled }) {
  const inputRef = useRef(null);

  function handleChange(e) {
    const file = e.target.files && e.target.files[0];
    if (!file) return;
    const previewUrl = URL.createObjectURL(file);
    onUpload(file, previewUrl);
  }

  return (
    <div className="upload">
      <button
        type="button"
        onClick={() => inputRef.current && inputRef.current.click()}
        disabled={disabled}
      >
        Upload a photo
      </button>
      <input
        ref={inputRef}
        type="file"
        accept="image/png,image/jpeg,image/webp"
        onChange={handleChange}
        style={{ display: 'none' }}
      />
    </div>
  );
}
