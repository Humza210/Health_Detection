/**
 * Tessera platform API client.
 *
 * Top-level helpers (auth, request) are platform-wide. Module-specific
 * endpoints live under `api.<module>` so a future Adolescent / Cortex
 * module slots in alongside Telehealth without polluting the platform
 * surface:
 *
 *   api.login(...)                ← platform shell
 *   api.telehealth.createSession(...)
 *   api.adolescent.startSession(...)   // future
 */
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

// --- Platform shell -----------------------------------------------------
const platform = {
  register: (email, password, fullName) =>
    request('/auth/register', { method: 'POST', body: { email, password, full_name: fullName } }),
  login: async (email, password) => {
    const data = await request('/auth/login', { method: 'POST', body: { email, password } });
    setToken(data.access_token);
    return data;
  },
  logout: () => setToken(null),
  listModules: () => request('/_modules'),
};

// --- Telehealth module -------------------------------------------------
// Every endpoint here lives under /api/v1/telehealth/* on the backend.
const TH = '/telehealth';
const telehealth = {
  predict: (blob) => {
    const form = new FormData();
    form.append('file', blob, 'capture.png');
    return request(`${TH}/predict`, { method: 'POST', body: form, isForm: true });
  },
  history: (limit = 50, skip = 0) => request(`${TH}/history?limit=${limit}&skip=${skip}`),

  createSession: (payload, { draft = false } = {}) =>
    request(`${TH}/sessions${draft ? '?draft=true' : ''}`, { method: 'POST', body: payload }),
  finalizeSession: (id, payload) =>
    request(`${TH}/sessions/${id}`, { method: 'PATCH', body: payload }),
  listSessions: (limit = 50, skip = 0, clientId = null) => {
    const q = `limit=${limit}&skip=${skip}` + (clientId ? `&client_id=${clientId}` : '');
    return request(`${TH}/sessions?${q}`);
  },
  getSession: (id) => request(`${TH}/sessions/${id}`),
  deleteSession: (id) => request(`${TH}/sessions/${id}`, { method: 'DELETE' }),
  sessionPdfUrl: (id) => `${BASE}${TH}/sessions/${id}/pdf`,
  generateNoteDraft: (id) => request(`${TH}/sessions/${id}/note-draft`, { method: 'POST' }),
  saveNoteFinal: (id, noteFinal) =>
    request(`${TH}/sessions/${id}/note`, { method: 'PATCH', body: { note_final: noteFinal } }),
  transcribeSession: (id, audioBlob) => {
    const form = new FormData();
    form.append('audio', audioBlob, 'session.webm');
    return request(`${TH}/sessions/${id}/transcribe`, { method: 'POST', body: form, isForm: true });
  },
  // Per-chunk (5 s) transcription for live risk surveillance. Does NOT
  // persist — caller forwards segments to the streaming-risk WebSocket.
  transcribeChunk: (id, audioBlob) => {
    const form = new FormData();
    form.append('audio', audioBlob, 'chunk.webm');
    return request(`${TH}/sessions/${id}/transcribe-chunk`, { method: 'POST', body: form, isForm: true });
  },
  deleteTranscript: (id) => request(`${TH}/sessions/${id}/transcript`, { method: 'DELETE' }),
  sessionsConfig: () => request(`${TH}/sessions/config`),

  listClients: () => request(`${TH}/clients?limit=200`),
  createClient: (payload) => request(`${TH}/clients`, { method: 'POST', body: payload }),
  getClient: (id) => request(`${TH}/clients/${id}`),
  updateClient: (id, payload) => request(`${TH}/clients/${id}`, { method: 'PATCH', body: payload }),
  deleteClient: (id) => request(`${TH}/clients/${id}`, { method: 'DELETE' }),
  clientTrend: (id) => request(`${TH}/clients/${id}/trend`),

  listAssessments: (clientId) => request(`${TH}/assessments?client_id=${clientId}`),
  createAssessment: (payload) => request(`${TH}/assessments`, { method: 'POST', body: payload }),
  deleteAssessment: (id) => request(`${TH}/assessments/${id}`, { method: 'DELETE' }),
};

// Public `api` object — platform-level helpers at the root, modules under
// their own namespace. Top-level aliases for the most-used telehealth
// endpoints are kept for one release so existing call sites don't break;
// new code should reach for `api.telehealth.*` directly.
export const api = {
  ...platform,
  telehealth,

  // Back-compat aliases (telehealth was the only module historically).
  predict: telehealth.predict,
  history: telehealth.history,
  createSession: telehealth.createSession,
  listSessions: telehealth.listSessions,
  getSession: telehealth.getSession,
  deleteSession: telehealth.deleteSession,
  sessionPdfUrl: telehealth.sessionPdfUrl,
  generateNoteDraft: telehealth.generateNoteDraft,
  saveNoteFinal: telehealth.saveNoteFinal,
  transcribeSession: telehealth.transcribeSession,
  deleteTranscript: telehealth.deleteTranscript,
  sessionsConfig: telehealth.sessionsConfig,
  listClients: telehealth.listClients,
  createClient: telehealth.createClient,
  getClient: telehealth.getClient,
  updateClient: telehealth.updateClient,
  deleteClient: telehealth.deleteClient,
  clientTrend: telehealth.clientTrend,
  listAssessments: telehealth.listAssessments,
  createAssessment: telehealth.createAssessment,
  deleteAssessment: telehealth.deleteAssessment,
};
