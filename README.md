# Tessera

**Clinical signals, surfaced.**

Tessera is a multimodal decision-support layer for telehealth therapy. While
a session runs, Tessera watches every channel a clinician can't fully
attend to — facial affect frame-by-frame, the transcript line-by-line, the
arc of measurable outcomes across weeks of care — and surfaces the signals
that would otherwise slip past. Decision support, not diagnosis.

> **Not a medical device.** Outputs are descriptive measurements: visible
> affect, literal phrase matches, longitudinal trend. They are decision-
> support for a licensed clinician's review, never a substitute for the
> clinical interview, the DSM, or your training. If you or a patient is in
> crisis, contact a local crisis line — in the US, dial or text **988**.

> **Privacy & compliance.** Tessera is *not* HIPAA-certified. It is
> designed to support a BAA path: owner-scoped data access, consent-gated
> audio capture (Illinois two-party consent, BIPA, California §632,
> etc.), and immediate deletion of raw audio after local Whisper STT. See
> [PRIVACY.md](./PRIVACY.md) for the full posture.

---

## Table of contents

- [What it does](#what-it-does)
- [Architecture](#architecture)
- [Why this matters](#why-this-matters)
- [Tech stack](#tech-stack)
- [Local development](#local-development)
- [Deployment](#deployment)
- [Project layout](#project-layout)
- [License](#license)

---

## What it does

Each telehealth session in Tessera produces:

1. **A per-frame affect timeline.** Webcam samples are taken every 2 s, the
   face is detected via OpenCV's **YuNet** (C++ DNN backend), preprocessed
   through a native **C++17 / SSE2** image kernel, and classified by an
   **EfficientNetB0** model fine-tuned on FER-2013 + RAF-DB across seven
   emotion classes.
2. **HMM-smoothed volatility metrics.** Naive transition counts overstate
   volatility because the CNN flickers. Tessera runs **Viterbi** over the
   per-frame softmax with a stickiness prior to collapse sub-second
   flickers — so the transitions you see reflect real affect changes, not
   classifier noise.
3. **A local transcript.** Consented audio is transcribed on the server by
   **faster-whisper** (CTranslate2-backed Whisper). Audio bytes are
   discarded immediately after STT; only the timed text segments persist.
4. **A C-SSRS-aligned risk-language scan.** An **Aho-Corasick** automaton
   spots ideation, plan, means, intent, hopelessness, self-harm, and
   harm-to-other language in O(n + matches), independent of lexicon size.
   Each hit is surfaced with surrounding context for a clinician to judge.
5. **A SOAP-format clinical note draft.** Claude (Haiku 4.5 by default)
   synthesises the affect summary, transcript, and any PHQ-9 / GAD-7
   outcomes into an unsigned SOAP draft. The clinician edits and signs.
6. **Longitudinal trend.** Client-scoped, pseudonymous trend chart across
   multiple sessions, with PHQ-9 and GAD-7 outcomes overlaid on distress.
7. **A signed PDF report.** Per-session — affect summary, SOAP note, risk
   table when applicable — for the clinical record.

---

## Architecture

```
┌────────────────────────────────────────────────────────────────────────┐
│                              Browser (React)                            │
│  ConsentGate ─→ SessionRecord (webcam 0.5 Hz + audio) ─→ /predict      │
│                                                          /sessions     │
│                                                          /transcribe   │
└──────────────────┬─────────────────────────────────────────────────────┘
                   │
┌──────────────────▼─────────────────────────────────────────────────────┐
│                     Backend (FastAPI · Uvicorn)                         │
│                                                                         │
│  /predict  ──→  C++ preprocessor (SSE2)  ──→  EfficientNetB0 inference │
│                       │                              │                  │
│                       └─→  YuNet (C++ DNN)           │                  │
│                                                      │                  │
│  /sessions ──→  HMM/Viterbi smoother  ──→  Mongo (per-clinician)       │
│                                                                         │
│  /transcribe ─→ faster-whisper (audio bytes deleted post-STT)          │
│            └─→ Aho-Corasick risk-language scan (C-SSRS lexicon)        │
│                                                                         │
│  /note-draft ─→ Claude (Anthropic SDK) ─→ SOAP draft                   │
│  /pdf        ─→ reportlab                                              │
└────────────────────────────────────────────────────────────────────────┘
```

Single-tenant per clinician. All session, client, and assessment records
are scoped to the authenticated user; there is no cross-tenant read path.

---

## Why this matters

Therapists are asked to do an impossible job in real time: hold full
clinical context, attune to the patient, drive the session, and document
it — all in 50 minutes. The most useful signals (the unprompted phrase
that hints at ideation, the moment the patient's affect collapsed, the
shape of distress across the last 6 weeks) routinely get lost.

Tessera doesn't try to replace any of that. It puts a competent second
pair of eyes on every channel the clinician can't fully attend to in real
time and presents the result for the clinician's review. The same way a
radiologist's CAD overlay doesn't read the scan for them — it just makes
sure they don't miss the spot.

---

## Tech stack

### Backend
- **FastAPI** 0.115 · **Uvicorn** · **Pydantic v2**
- **Motor** (async MongoDB) · **MongoDB Atlas**
- **TensorFlow-CPU** 2.20 (EfficientNetB0 fine-tuned on FER-2013 + RAF-DB)
- **OpenCV** 4.10 (YuNet C++ DNN face detector)
- **pybind11** native C++17 image preprocessing kernel (`cpp_modules/`)
- **faster-whisper** 1.0 (local CTranslate2-backed Whisper)
- **pyahocorasick** 2.1 (C-backed Aho-Corasick for the risk scanner)
- **anthropic** 0.69 (Claude for SOAP note drafting)
- **reportlab** 4.2 (PDF reports)
- **JWT** auth (`python-jose`) · **bcrypt** password hashing

### Frontend
- **React** 18 · **react-router-dom** 6
- **react-webcam**
- Pure SVG charts (no chart libraries)
- Calm-clinical design system: serif display + Inter body, single accent

### Infra
- **Digital Ocean App Platform** (backend + static frontend, single repo)
- **MongoDB Atlas** (Flex cluster)

---

## Local development

### Prerequisites
- Python 3.11 (the project pins 3.11.10 for DO compatibility)
- Node 20+
- A MongoDB cluster (Atlas Flex works fine for dev) or a local `mongod`
- An Anthropic API key for the note drafter (optional — drafter degrades
  gracefully if absent)

### Backend
```bash
cd backend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# YuNet weights — only needed if you want the C++ DNN detector locally;
# Haar fallback works without it.
python scripts/download_yunet.py
cp ../.env.example ../.env  # then edit
uvicorn app.main:app --reload --port 8000
```

### Frontend
```bash
cd frontend
npm ci
echo "REACT_APP_API_BASE_URL=http://localhost:8000/api/v1" > .env
npm start
```

Open http://localhost:3000.

### Tests
```bash
cd backend
pytest -q
```

---

## Deployment

A working `.do/app.yaml` ships in the repo. To deploy on DigitalOcean:

1. Push to `main`.
2. In the DO dashboard: **Create App → Import App Spec → point at this file**.
3. Fill in the secrets when prompted: `MONGODB_URI`, `JWT_SECRET_KEY`,
   `ANTHROPIC_API_KEY`.
4. Deploy. Verify with
   `curl https://<your-app>.ondigitalocean.app/api/v1/health/db`.

Cost: backend on `basic-xs` (~$12/mo, 1 GB RAM) + frontend static site
(free). Set `ENABLE_TRANSCRIPTION=false` on `basic-xs` if you're not
ready to bump to `basic-s` (2 GB RAM) — Whisper-tiny adds ~600 MB
resident.

---

## Project layout

```
backend/
  app/
    routers/       # FastAPI route modules
    services/      # face_detector, preprocessor (C++), inference,
                   # transcriber, risk_scanner (Aho-Corasick),
                   # emotion_hmm (Viterbi), note_drafter, pdf_report
    models/        # MongoDB repositories
    schemas/       # Pydantic models
    utils/         # auth, rate limiting
  cpp_modules/     # pybind11 native image kernel
  scripts/         # build-time helpers (download_yunet.py)
  ml/              # training pipeline (Colab notebook + scripts)
  tests/           # pytest suite
frontend/
  src/
    pages/         # Home, Login, Sessions, SessionRecord, SessionDetail,
                   # Clients, ClientDetail, Detect, About
    components/    # ConsentGate, TranscriptPanel, RiskPanel,
                   # NoteDraftPanel, AssessmentPanel, ClientTrendChart, ...
    api/           # JWT-aware fetch wrapper
    styles/        # design system (single App.css)
.do/app.yaml       # DO App Platform spec
PRIVACY.md         # compliance posture + BAA roadmap
```

---

## License

All rights reserved. Tessera is a research / decision-support project; no
license to use, copy, modify, or distribute is granted without explicit
written permission from the author. The training corpora (FER-2013, RAF-DB)
and the open-source dependencies retain their original licenses.
