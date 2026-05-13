const BASE = process.env.REACT_APP_API_BASE_URL || 'http://localhost:8000/api/v1';
const TOKEN_KEY = 'tessera.token';
const LEGACY_TOKEN_KEY = 'agileworld.token';

export function getToken() {
  const t = localStorage.getItem(TOKEN_KEY);
  if (t) return t;
  // Migrate users who signed in under the old brand without forcing a re-login.
  const legacy = localStorage.getItem(LEGACY_TOKEN_KEY);
  if (legacy) {
    localStorage.setItem(TOKEN_KEY, legacy);
    localStorage.removeItem(LEGACY_TOKEN_KEY);
  }
  return legacy;
}

export function setToken(t) {
  if (t) localStorage.setItem(TOKEN_KEY, t);
  else { localStorage.removeItem(TOKEN_KEY); localStorage.removeItem(LEGACY_TOKEN_KEY); }
}

export function isAuthed() {
  return Boolean(getToken());
}

async function request(path, { method = 'GET', body, headers = {}, isForm = false } = {}) {
  const token = getToken();
  const finalHeaders = { ...headers };
  if (!isForm) finalHeaders['Content-Type'] = 'application/json';
  if (token) finalHeaders['Authorization'] = `Bearer ${token}`;
  const res = await fetch(`${BASE}${path}`, {
    method,
    headers: finalHeaders,
    body: isForm ? body : body ? JSON.stringify(body) : undefined,
  });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`${res.status}: ${text || res.statusText}`);
  }
  return res.status === 204 ? null : res.json();
}

export const api = {
  register: (email, password, fullName) =>
    request('/auth/register', { method: 'POST', body: { email, password, full_name: fullName } }),
  login: async (email, password) => {
    const data = await request('/auth/login', { method: 'POST', body: { email, password } });
    setToken(data.access_token);
    return data;
  },
  logout: () => setToken(null),
  predict: (blob) => {
    const form = new FormData();
    form.append('file', blob, 'capture.png');
    return request('/predict', { method: 'POST', body: form, isForm: true });
  },
  history: (limit = 50, skip = 0) =>
    request(`/history?limit=${limit}&skip=${skip}`),
  createSession: (payload) =>
    request('/sessions', { method: 'POST', body: payload }),
  listSessions: (limit = 50, skip = 0, clientId = null) => {
    const q = `limit=${limit}&skip=${skip}` + (clientId ? `&client_id=${clientId}` : '');
    return request(`/sessions?${q}`);
  },
  getSession: (id) => request(`/sessions/${id}`),
  deleteSession: (id) => request(`/sessions/${id}`, { method: 'DELETE' }),

  listClients: () => request('/clients?limit=200'),
  createClient: (payload) => request('/clients', { method: 'POST', body: payload }),
  getClient: (id) => request(`/clients/${id}`),
  updateClient: (id, payload) => request(`/clients/${id}`, { method: 'PATCH', body: payload }),
  deleteClient: (id) => request(`/clients/${id}`, { method: 'DELETE' }),
  clientTrend: (id) => request(`/clients/${id}/trend`),

  listAssessments: (clientId) => request(`/assessments?client_id=${clientId}`),
  createAssessment: (payload) => request('/assessments', { method: 'POST', body: payload }),
  deleteAssessment: (id) => request(`/assessments/${id}`, { method: 'DELETE' }),

  sessionPdfUrl: (id) => `${BASE}/sessions/${id}/pdf`,
  generateNoteDraft: (id) =>
    request(`/sessions/${id}/note-draft`, { method: 'POST' }),
  saveNoteFinal: (id, noteFinal) =>
    request(`/sessions/${id}/note`, { method: 'PATCH', body: { note_final: noteFinal } }),
  transcribeSession: (id, audioBlob) => {
    const form = new FormData();
    form.append('audio', audioBlob, 'session.webm');
    return request(`/sessions/${id}/transcribe`, { method: 'POST', body: form, isForm: true });
  },
  deleteTranscript: (id) =>
    request(`/sessions/${id}/transcript`, { method: 'DELETE' }),
  sessionsConfig: () => request('/sessions/config'),
};
