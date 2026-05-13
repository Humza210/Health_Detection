# AgileWorld — emotion-aware companion for telehealth clinicians

AgileWorld is a clinical-decision-support tool for licensed mental-health
clinicians who run sessions over video. While a telehealth session
records, AgileWorld silently samples the patient's webcam every two
seconds, runs each frame through a facial-emotion CNN, and produces a
post-session report — emotion timeline, distress fraction, emotional
volatility, and longitudinal trends across multiple sessions with the
same client.

> **It is not a medical device.** Outputs are descriptive measurements of
> visible affect, not diagnoses. Use alongside, never instead of, clinical
> judgement. If you or a patient is in crisis, contact a crisis line or
> licensed mental-health professional.

> **Privacy & compliance.** AgileWorld is *not* HIPAA-certified. It is
> designed to support a BAA path — owner-scoped data access, consent-gated
> audio capture (Illinois two-party consent, BIPA, etc.), and immediate
> deletion of raw audio after Whisper STT. See [PRIVACY.md](./PRIVACY.md)
> for the full posture and roadmap to a HIPAA-ready deployment.

---

## Table of contents

- [Why this exists](#why-this-exists)
- [What it does today](#what-it-does-today)
- [Use cases](#use-cases)
- [Tech stack](#tech-stack)
- [Architecture](#architecture)
- [Local development](#local-development)
- [Training the model](#training-the-model)
- [Deployment](#deployment)
- [Environment variables](#environment-variables)
- [API reference](#api-reference)
- [Tests](#tests)
- [Honest limitations](#honest-limitations)
- [Roadmap](#roadmap)

---

## Why this exists

Telehealth sessions don't have body language. Therapists spend 5–10
minutes after each call writing notes from memory, and subtle emotional
patterns across weeks of treatment are easy to miss. AgileWorld watches
the call so you don't have to remember it.

The research comp is **Lyssn** ($7M Series A 2023, audio-only). AgileWorld
is the video equivalent — and not a medical device, by design, so the
regulatory path is short.

## What it does today

| Capability | Status |
|---|---|
| Per-frame facial emotion (7 FER-2013 classes) | shipping |
| Derived wellbeing indicators (depression / anxiety / neutral) | shipping |
| Natural-language session description | shipping |
| Live in-session emotion timeline | shipping |
| Post-session report: dominant emotion, distress %, volatility | shipping |
| Pseudonymous client management | shipping |
| Longitudinal trend across all sessions for a client | shipping |
| Per-clinician auth, isolated tenants | shipping |
| Consent-gated audio recording (HIPAA + IL/CA two-party consent + BIPA) | shipping |
| Local speech-to-text (faster-whisper, no audio bytes retained) | shipping |
| AI clinical-note drafter (Claude Haiku 4.5) | shipping |
| Prediction history | shipping |
| Webcam capture + photo upload (quick check, no session) | shipping |
| Native C++17 image preprocessing path | optional |
| LRU prediction cache | shipping |
| Sliding-window rate limiter | shipping |
| PDF session export | planned |
| BAA / HIPAA-ready encryption at rest | planned |
| Live video (vs. post-session upload) | planned |

## Use cases

1. **Solo therapist post-session review.** Therapist records a Zoom call
   to disk (or uses AgileWorld's built-in recorder), uploads, gets a
   per-second emotion timeline + summary. Replaces hand-written notes.
2. **Practice-level longitudinal monitoring.** Across 12 weeks of weekly
   sessions with a client, see whether distress fraction is trending
   down. Useful for outcome measurement (FIT / ROM equivalents).
3. **Training programs.** Supervisors review trainee sessions with the
   emotional arc on a single timeline, instead of scrubbing through video.
4. **Research.** Anonymised aggregate emotion data over a cohort. The
   pipeline is fully open and reproducible from a CC0 dataset (FER-2013).

## Tech stack

| Layer | Tech | Why |
|---|---|---|
| Frontend | React 18 + react-router-dom + react-webcam | Standard, no chart-lib dependency |
| Frontend charts | Pure SVG (no recharts/d3) | Small bundle (~60 KB gzipped) |
| API | FastAPI + Uvicorn | Async, OpenAPI auto-docs, fast |
| Auth | JWT (HS256) + bcrypt password hashing | Stateless, easy to scale |
| ML inference | TensorFlow CPU 2.20 (lazy-imported) | Standard Keras `.keras` load |
| Model | MobileNetV2 + 7-class head, two-stage transfer learning | Small (~10 MB params), good for CPU inference |
| Image preprocessing | OpenCV (headless) + PIL, optional C++17 path | Fast & portable |
| Database | MongoDB Atlas (Motor async driver) | Schemaless, easy iteration |
| Native | pybind11 image resize/normalise | Optional speedup |
| Deployment | DigitalOcean App Platform (Docker buildpack) | One-click git autodeploy |
| CI | GitHub Actions (pytest + jest) | Fail-fast pre-merge |
| Training | Google Colab (T4/L4 GPU) | Free / cheap, reproducible notebook |

## Architecture

```
                              ┌──────────────────────────────────────┐
   Clinician's browser        │  React SPA (DO Static Site)          │
   (Chrome / Edge / Firefox)  │  - webcam capture every 2 sec        │
                              │  - live timeline (SVG)               │
                              └──────────────────┬───────────────────┘
                                                 │ HTTPS / JWT
                                                 ▼
                              ┌──────────────────────────────────────┐
                              │  FastAPI backend (DO web service)    │
                              │  /api/v1/                            │
                              │    /auth      /predict               │
                              │    /sessions  /clients   /history    │
                              │    /health/db (Mongo ping)           │
                              └──────────────────┬───────────────────┘
                                                 │
                ┌────────────────────────────────┼────────────────────────────────┐
                ▼                                ▼                                ▼
   ┌────────────────────────┐    ┌────────────────────────┐    ┌────────────────────────┐
   │ MobileNetV2 CNN        │    │ MongoDB Atlas          │    │ OpenCV face detect     │
   │ 7-class FER softmax    │    │ users / clients /      │    │ Haar cascade           │
   │ + derived 3-class      │    │ sessions / predictions │    │                        │
   └────────────────────────┘    └────────────────────────┘    └────────────────────────┘
```

Inference order, per frame:

1. Face detected via Haar cascade. Padded crop.
2. Bilinear resize 224×224, scale to [0,1].
3. MobileNetV2 forward → 7-class softmax.
4. Top emotion + per-emotion probabilities returned.
5. 3-class wellbeing indicators derived from the softmax
   (`depression = P(sad)`, `anxiety = P(fear)`, `neutral = P(happy) + P(neutral)`,
    renormalised).
6. 2–3 sentence natural-language description generated server-side from
   thresholds. No LLM call.

## Local development

### Requirements

- Python 3.11 (the backend pins this via `runtime.txt` for DO)
- Node.js 20+ (frontend)
- MongoDB — easiest is a free Atlas M0 cluster; `mongodb://localhost:27017`
  works too if you have it installed

### Backend

```bash
cd backend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

cp ../.env.example .env       # then fill the MONGODB_URI + JWT_SECRET_KEY
uvicorn app.main:app --reload --port 8000
```

Visit `http://localhost:8000/docs` for the auto-generated OpenAPI UI.

### Frontend

```bash
cd frontend
npm install
echo "REACT_APP_API_BASE_URL=http://localhost:8000/api/v1" > .env
npm start
```

Visit `http://localhost:3000`. The dev server proxies `/api/*` to the
backend.

## Training the model

You don't have to train to run the app — the deployed image already ships
a pre-trained 7-class checkpoint. To retrain:

1. Get a Kaggle API token (**Legacy API Credentials** → New token →
   `kaggle.json`).
2. Open the notebook in Colab using this URL:

   `https://colab.research.google.com/github/Humza210/Health_Detectiion/blob/main/backend/ml/colab_train.ipynb`

3. Cells 1–7 do the whole pipeline: clone repo (private — paste a PAT),
   download FER-2013 from Kaggle, remap to the 7-class FER layout,
   train MobileNetV2 with two-stage transfer learning, push the new
   `.keras` to GitHub. DO autodeploys on push.

Expected total time on a Colab T4 GPU: ~60–90 minutes for a full retrain.
See `backend/ml/DATASETS.md` for the full dataset rationale.

## Deployment

### DigitalOcean App Platform (current)

The `.do/app.yaml` spec at the repo root defines the whole app:

- Backend Python service on port 8080, route `/api`
- Frontend static site, route `/`, env var `REACT_APP_API_BASE_URL=${APP_URL}/api/v1`

Deploy from scratch with `doctl`:

```bash
doctl auth init
doctl apps create --spec .do/app.yaml
```

Then add the two secrets in the DO dashboard:
`MONGODB_URI`, `JWT_SECRET_KEY`. Subsequent `git push origin main` deploys
automatically via the DO autodeploy hook.

### AWS Amplify (frontend only)

The repo also includes `amplify.yml`. Connect Amplify to the repo with
`appRoot: frontend`. Amplify will pick the spec up automatically.

## Environment variables

See `.env.example` for the complete list.

### Backend (required in production)

| Variable | What |
|---|---|
| `APP_ENV` | `production` |
| `APP_PORT` | `8080` (DO convention) |
| `MONGODB_URI` | Atlas connection string, URL-encoded password |
| `MONGODB_DB_NAME` | `agileworld` (or your name) |
| `JWT_SECRET_KEY` | long random string — generate with `python -c "import secrets; print(secrets.token_urlsafe(48))"` |
| `JWT_EXPIRES_MINUTES` | `60` |
| `MODEL_PATH` | `ml/checkpoints/mental_health_cnn.keras` |
| `MODEL_INPUT_SIZE` | `224` |
| `PREDICTION_CACHE_SIZE` | `512` |
| `MAX_UPLOAD_BYTES` | `8388608` (8 MB) |
| `ALLOWED_ORIGINS` | `${APP_URL}` on DO |

### Frontend (build time)

| Variable | What |
|---|---|
| `REACT_APP_API_BASE_URL` | `${APP_URL}/api/v1` on DO |

## API reference

Full OpenAPI doc at `/docs` on a running backend. Highlights:

```
POST   /api/v1/auth/register     register a clinician
POST   /api/v1/auth/login        get JWT
POST   /api/v1/predict           single-image inference
GET    /api/v1/history           past predictions

POST   /api/v1/clients           create a client (pseudonym + tags)
GET    /api/v1/clients           list clients
GET    /api/v1/clients/{id}      one client (includes session count + last-session)
PATCH  /api/v1/clients/{id}      update pseudonym / notes / tags
DELETE /api/v1/clients/{id}      remove a client
GET    /api/v1/clients/{id}/trend  longitudinal points across sessions

POST   /api/v1/sessions          save a recorded session
GET    /api/v1/sessions          list sessions (optional ?client_id=...)
GET    /api/v1/sessions/{id}     one session w/ full frame timeline
DELETE /api/v1/sessions/{id}     remove a session

GET    /api/v1/health            liveness
GET    /api/v1/health/db         Mongo ping (returns the cluster host + error if down)
```

All endpoints below `/auth` are JWT-protected. Tenants are user-scoped:
clinician A cannot read clinician B's clients or sessions (returns 404,
not 403, to avoid existence leakage).

## Tests

```bash
cd backend && pytest -q          # 41 tests
cd frontend && npm test -- --watchAll=false
```

Backend tests cover:

- Algorithms (LRU, priority queue, rate limiter, top-k, sliding window)
- Auth (register / login / token)
- Predict endpoint (7-class shape, MIME validation, auth required)
- Description generator (every branch of the template)
- Session aggregator (transitions, distress %, dominant emotion)
- Sessions API (create / list / get / delete, owner isolation)
- Clients API (CRUD, trend, foreign-client-id rejection)
- Dataset preparation script (label remap + abort on empty class)

Frontend tests are minimal right now (smoke test on Home). UI work is
fast-iterating; we'll harden tests once the product surface stabilises.

## Honest limitations

- **FER-2013 is biased.** The dataset skews toward certain demographics.
  Performance will vary across skin tones, ages, and gender presentations.
- **Top-1 accuracy is modest** (~0.5 on val). Top-2 is much better (~0.8).
  The UI surfaces an "Inconclusive" verdict when confidence drops below
  45% to stop the product from sounding more confident than the model.
- **Wellbeing indicators are derived, not learned.** The model never saw
  clinical depression / anxiety labels — those buckets are post-hoc
  mappings from emotion probabilities and should be treated as proxies.
- **Static images, not video understanding.** We sample frames; we do not
  reason over temporal dynamics within the model. The aggregator does
  some of that work, but it's a heuristic, not a sequence model.

## Roadmap

Near term:

- PDF session export
- Live video (WebRTC) instead of upload-only
- Better dataset balance (oversample disgust, augment to reduce demographic bias)
- TFLite conversion to drop runtime image to ~50 MB

Medium term:

- BAA + at-rest encryption for production HIPAA path
- Multi-clinician practice accounts
- Outcome-measure integration (PHQ-9 / GAD-7 score correlation)
- Workshop paper (target ML4H @ NeurIPS or EMBC)
- Provisional patent on the derived-indicator + longitudinal-trend stack

Stretch:

- Replace MobileNetV2 with a vision-language model fine-tuned on
  consented clinical video data (years away, requires IRB + dataset
  acquisition).

---

## Contributing

The repo is currently single-author. Issues + PRs welcome but expect a
slow response.

## Licence

The code is research / educational. Choose a licence before any
commercial use — none is declared yet.
