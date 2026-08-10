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
         │                  │                  │               │
   ┌─────▼──────┐    ┌──────▼─────┐    ┌───────▼──────┐  ┌─────▼──────┐
   │ Telehealth │    │ Adolescent │    │    Neuro     │  │   Cortex   │
   │   (live)   │    │   (live)   │    │  (API only)  │  │ (planned)  │
   └────────────┘    └────────────┘    └──────────────┘  └────────────┘
   /api/v1/          /api/v1/          /api/v1/           — not mounted
   telehealth/*      adolescent/*      neuro/*
   ↓ frontend        ↓ frontend        ↓ no frontend
   /telehealth/*     /adolescent/*        route yet
```

Status vocabulary, and where each value is actually set:

| Status | Backend | Frontend |
|---|---|---|
| live | in `_MODULE_FACTORIES` (`app/main.py`) | `status: 'live'` **and** a `component` in `frontend/src/modules/index.jsx` |
| API only | in `_MODULE_FACTORIES` | no component, so `App.jsx` mounts no route |
| planned | not mounted | no component |

`App.jsx` mounts `MODULES.filter((m) => m.status === 'live' && m.component)`,
so a module needs both halves before it is reachable in the browser.

## Live modules

### `telehealth` — Clinician decision-support for therapy sessions
The first module. Multimodal: facial-emotion CNN (EfficientNetB0 +
FER-2013 / RAF-DB), local Whisper STT, C-SSRS Aho-Corasick risk-language
scanner, HMM/Viterbi affect smoothing, longitudinal client trends,
PHQ-9 / GAD-7 outcomes, Claude-drafted SOAP notes. Audience: licensed
clinicians. See [README.md](./README.md) for the full architecture.

### `adolescent` — High-school mental-health screening
Multimodal facial-expression + voice paralinguistic model for detecting
social anxiety, stress, isolation, and peer-conflict signals in
high-school students. Built from scratch (CNN + RNN/LSTM stack, heavy
C++ OOP, DSA primitives where they earn their place). Audience: school
counselors and adolescent mental-health providers. Consent + FERPA /
COPPA aware. Trained Keras checkpoints for the age gate, face-construct
and voice-construct heads ship in
`backend/ml/checkpoints/adolescent/` and are loaded at runtime; the
age gate is warmed in the background ~10 s after boot
(`app/main.py::_warm_adolescent_models`) and the other two lazy-load on
first inference.

## API-only modules

### `neuro` — Prodromal-Parkinson's screening (multimodal voice + facial hypomimia)
Phase A.5. The voice acoustic head (jitter / shimmer / HNR / MFCC / PPE)
is trained by `backend/ml/neuro/colab_train_pd_voice_v2.ipynb` on UCI
Little (174) + UCI Telemonitoring (189) + the Sakar 2018 Kaggle mirror;
the facial-expressivity hypomimia head (Phase A.4) uses dense optical
flow over the face crop; the multimodal late-fusion composer (Phase A.5,
`services/pd_fusion.py`) yields an adjunctive PD-risk band —
`minimal` / `watch` / `refer` / `urgent-refer` — routed to a neurologist
for confirmation. All three endpoints (`/screens/voice`, `/screens/face`,
`/screens/fuse`) are mounted; there is no frontend route yet. See the
caveats on the reported voice AUC in the root
[README.md](./README.md#research-outputs). The defensible contribution is
*fusion*:
voice-only PD screening is FDA-cleared (Aural Analytics, acquired by
Linus Health Mar 2024) but multimodal voice+face is whitespace, and the
~10-year prodromal diagnostic gap (Schrag, Lancet Neurology 2015) is
the public-health stake. Adjunctive only — not a diagnosis. Audience:
primary care + neurology.

## Planned modules

### `cortex` — EEG-based ADHD and brain-abnormality screening
Not implemented — no backend package, no frontend component, no routes.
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
    ("adolescent", AdolescentModule),
    ("neuro", NeuroModule),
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
import Adolescent, { moduleMeta as adMeta } from './adolescent';
export const MODULES = [
  { ...thMeta, component: Telehealth, status: 'live' },
  { ...adMeta, component: Adolescent, status: 'live' },
  { id: 'neuro', /* backend mounted, no UI yet */ status: 'planned' },
];
```

`App.jsx` iterates `MODULES` and mounts every module that is both
`status: 'live'` and carries a `component`. Everything else shows as a
"coming soon" tile on the `/modules` landing page — including a module
whose backend is already mounted, which is why Neuro is reachable at
`/api/v1/neuro/*` but has no browser route.

### API surface

Module-specific endpoints land under `/api/v1/<module>/*`. The frontend
client mirrors this — `api.telehealth.createSession(...)` calls
`POST /api/v1/telehealth/sessions`. Each module gets its own namespace:

```js
api.login(...)                    // platform
api.telehealth.createSession(...) // module 1
api.adolescent.startSession(...)  // module 2
```

## Cross-cutting concerns

These stay at the platform shell (not in any module):

- **Identity / auth** — single sign-on across all modules.
- **Health probes** — `/api/v1/health/*`.
- **CORS, error mapping, lifecycle** — `app/main.py`.
- **Module directory** — `GET /api/v1/_modules`.
- **Header, footer, disclaimer, design system** — `frontend/src/App.jsx`
  and `frontend/src/styles/App.css`.
