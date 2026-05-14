/**
 * Adolescent module API client.
 *
 * Talks to /api/v1/adolescent/* on the backend. Lives alongside the
 * platform-level api/client.js — we re-use its `request` plumbing for
 * auth + error handling.
 */
import { api as platform } from '../../api/client';

const BASE = process.env.REACT_APP_API_BASE_URL || 'http://localhost:8000/api/v1';
const TOKEN_KEY = 'tessera.token';
const ROOT = '/adolescent';

function getToken() {
  return localStorage.getItem(TOKEN_KEY);
}

async function request(path, { method = 'GET', body, isForm = false } = {}) {
  const token = getToken();
  const headers = { Authorization: token ? `Bearer ${token}` : '' };
  if (!isForm) headers['Content-Type'] = 'application/json';
  const res = await fetch(`${BASE}${ROOT}${path}`, {
    method,
    headers,
    body: isForm ? body : body ? JSON.stringify(body) : undefined,
  });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`${res.status}: ${text || res.statusText}`);
  }
  return res.status === 204 ? null : res.json();
}

export const adolescent = {
  runAgeGate: (frames) =>
    request('/screenings/age-gate', { method: 'POST', body: { frames } }),
  createScreening: (payload) => request('/screenings', { method: 'POST', body: payload }),
  listScreenings: (limit = 50, skip = 0) =>
    request(`/screenings?limit=${limit}&skip=${skip}`),
  getScreening: (id) => request(`/screenings/${id}`),
  deleteScreening: (id) => request(`/screenings/${id}`, { method: 'DELETE' }),

  appendFrame: (id, frame) =>
    request(`/screenings/${id}/frame`, { method: 'POST', body: frame }),
  appendVoice: (id, audioBlob) => {
    const form = new FormData();
    form.append('audio', audioBlob, 'prompt.webm');
    return request(`/screenings/${id}/voice`, { method: 'POST', body: form, isForm: true });
  },
  finalise: (id, payload) =>
    request(`/screenings/${id}/finalise`, { method: 'POST', body: payload || {} }),

  // Face frames in the adolescent flow run through the SAME /predict
  // endpoint as Telehealth — face emotion is a shared service. We
  // re-export it here so adolescent pages don't import telehealth API.
  predictFrame: platform.predict,
};
