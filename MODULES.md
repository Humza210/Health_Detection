# Tessera — module architecture

Tessera is a multi-module clinical decision-support platform. Each module
is a self-contained tile in the mosaic — its own routes, its own UI,
its own data — mounted onto a shared platform shell that owns identity,
infrastructure, and cross-module concerns.

```
┌─────────────────────────────────────────────────────────────────┐
│                       Tessera platform shell                     │
│  Auth · Health · CORS · DB lifecycle · /docs · Module directory │
└─────────────────────────────────────────────────────────────────┘
         │                       │                        │
   ┌─────▼──────┐         ┌──────▼──────┐         ┌───────▼──────┐
   │ Telehealth │         │ Adolescent  │         │ Cortex (EEG) │
   │   (live)   │         │  (planned)  │         │   (planned)  │
   └────────────┘         └─────────────┘         └──────────────┘
   /api/v1/                /api/v1/                /api/v1/
   telehealth/*            adolescent/*            cortex/*
   ↓ frontend              ↓ frontend              ↓ frontend
   /telehealth/*           /adolescent/*           /cortex/*
```

## Live modules

### `telehealth` — Clinician decision-support for therapy sessions
The first module. Multimodal: facial-emotion CNN (EfficientNetB0 +
FER-2013 / RAF-DB), local Whisper STT, C-SSRS Aho-Corasick risk-language
scanner, HMM/Viterbi affect smoothing, longitudinal client trends,
PHQ-9 / GAD-7 outcomes, Claude-drafted SOAP notes. Audience: licensed
clinicians. See [README.md](./README.md) for the full architecture.

## Planned modules

### `adolescent` — High-school mental-health screening
Multimodal facial-expression + voice paralinguistic model for detecting
social anxiety, stress, isolation, and peer-conflict signals in
high-school students. Built from scratch (CNN + RNN/LSTM stack, heavy
C++ OOP, DSA primitives where they earn their place). Audience: school
counselors and adolescent mental-health providers. Consent + FERPA /
COPPA aware.

### `neuro` — Prodromal-Parkinson's screening (multimodal voice + facial hypomimia)
Phase A.1 of a multimodal early-detection screen for prodromal
Parkinson's disease. The voice acoustic head (jitter / shimmer / HNR /
MFCC / PPE) is trained on UCI Sakar + Czech PD Speech corpus; the
facial-expressivity hypomimia head (Phase A.2) is fine-tuned from the
Telehealth EfficientNetB0 emotion CNN; the multimodal late-fusion
composer (Phase A.5) yields an adjunctive PD-risk band routed to a
neurologist for confirmation. The defensible contribution is *fusion*:
voice-only PD screening is FDA-cleared (Aural Analytics, acquired by
Linus Health Mar 2024) but multimodal voice+face is whitespace, and the
~10-year prodromal diagnostic gap (Schrag, Lancet Neurology 2015) is
the public-health stake. Adjunctive only — not a diagnosis. Audience:
primary care + neurology.

### `cortex` — EEG-based ADHD and brain-abnormality screening
Time-series signal processing + CNN/RNN over EEG epochs for ADHD
screening and abnormality flagging. Audience: neurodevelopmental
clinicians, research labs.

## How a module is wired

### Backend (FastAPI)

A module is a Python subpackage under `backend/app/modules/<name>/`
that exposes a class with a `mount(app, api_prefix)` method and an
`info` attribute (`ModuleInfo`-like) describing it. Example:

```python
# backend/app/modules/telehealth/__init__.py
class TelehealthModule:
    def mount(self, app: FastAPI, *, api_prefix: str = "/api/v1") -> None:
        app.include_router(self._router, prefix=api_prefix)
```

Register the module in `backend/app/main.py`:

```python
_MODULE_FACTORIES = (
    ("telehealth", TelehealthModule),
    ("adolescent", AdolescentModule),  # when ready
)
```

The platform shell automatically mounts every entry and exposes
`GET /api/v1/_modules` so the frontend can render the module directory.

### Frontend (React)

A module is a directory under `frontend/src/modules/<name>/` exporting
a default component that owns its own `<Routes>` plus a `moduleMeta`
named export:

```jsx
// frontend/src/modules/telehealth/index.jsx
export const moduleMeta = {
  id: 'telehealth',
  name: 'Telehealth',
  path: '/telehealth',
  status: 'live',
};

export default function TelehealthModule() {
  return (
    <Routes>
      <Route index element={<Navigate to="sessions" replace />} />
      <Route path="sessions" element={<Sessions />} />
      ...
    </Routes>
  );
}
```

Register it in `frontend/src/modules/index.jsx`:

```jsx
import Telehealth, { moduleMeta as thMeta } from './telehealth';
export const MODULES = [
  { ...thMeta, component: Telehealth, status: 'live' },
  { id: 'adolescent', /* planned */ status: 'planned' },
];
```

`App.jsx` iterates `MODULES` and mounts every live module at its
declared `path`. Planned modules show as "coming soon" tiles on
the `/modules` landing page.

### API surface

Module-specific endpoints land under `/api/v1/<module>/*`. The frontend
client mirrors this — `api.telehealth.createSession(...)` calls
`POST /api/v1/telehealth/sessions`. Each module gets its own namespace:

```js
api.login(...)                    // platform
api.telehealth.createSession(...) // module 1
api.adolescent.startSession(...)  // module 2 (future)
```

## Cross-cutting concerns

These stay at the platform shell (not in any module):

- **Identity / auth** — single sign-on across all modules.
- **Health probes** — `/api/v1/health/*`.
- **CORS, error mapping, lifecycle** — `app/main.py`.
- **Module directory** — `GET /api/v1/_modules`.
- **Header, footer, disclaimer, design system** — `frontend/src/App.jsx`
  and `frontend/src/styles/App.css`.
