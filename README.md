# Tessera

**Clinical signals, surfaced.**

Tessera is a multimodal clinical decision-support **platform**. It started as
a telehealth-therapy layer and is now a multi-module mosaic — each module a
self-contained screening surface mounted on a shared platform shell that owns
identity, infrastructure, and cross-cutting concerns. While a session runs,
Tessera watches every channel a clinician can't fully attend to — facial
affect frame-by-frame, the transcript line-by-line, voice acoustics, the arc
of measurable outcomes across weeks of care — and surfaces the signals that
would otherwise slip past. Decision support, not diagnosis.

### Modules

| Module | Status | What it screens | Audience |
|---|---|---|---|
| **Telehealth** | live | Facial affect, transcript risk-language (C-SSRS), longitudinal outcomes, SOAP notes | Licensed therapists |
| **Adolescent** | live | Multimodal face + voice screening for social anxiety / stress / withdrawal (bilingual EN + ES) | School counselors |
| **Neuro** | live (Phase A.4) | Prodromal Parkinson's — voice acoustic ensemble + facial-hypomimia head | Primary care + neurology |
| **Cortex (EEG)** | planned | EEG-based ADHD + abnormality screening | Neurodevelopmental clinicians |

See [MODULES.md](./MODULES.md) for the module architecture and how a new
module is wired into the platform shell.

### Research outputs

- **Neuro / Parkinson's voice screening:** a multi-task MLP + XGBoost ensemble
  over a 26-d acoustic feature contract, trained on three open PD voice
  corpora (UCI Little, UCI Telemonitoring, Sakar 2018; ~325 unique subjects)
  achieves **AUC 0.978 ± 0.009 on subject-disjoint 5-fold cross-validation** —
  beating the Sakar 2018 single-corpus baseline (0.88). Training is fully
  reproducible from `backend/ml/neuro/colab_train_pd_voice_v2.ipynb`. See
  [`paper/`](./paper/) for the manuscript.
- **Streaming risk surveillance:** a stateful Aho-Corasick scanner with a
  native C++17 sliding-window densitometer detects C-SSRS-aligned risk
  language *during* a live session, with a mid-session escalation rule.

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

### Beyond the telehealth session

8. **Live mid-session risk surveillance.** Beyond the post-session scan, a
   stateful `StreamingRiskScan` (chunk-safe, dedup'd) consumes transcript
   segments over a WebSocket as they arrive. A native C++17 sliding-window
   densitometer (`cpp_modules_risk/`, `std::deque` + per-tier counters,
   O(1) amortized) tracks the *rate* of high-severity hits and emits an
   escalation event when risk language is accelerating — the "spiraling"
   pattern a per-hit severity scan can't see.
9. **Bilingual risk + screening.** The C-SSRS scanner ships English and
   Spanish lexicons keyed by Whisper-detected language, with mid-stream
   language switching for code-switching speakers. The Adolescent module's
   voice prompts are bilingual.
10. **Prodromal Parkinson's screening (Neuro module).** A voice acoustic
    ensemble (`POST /api/v1/neuro/screens/voice`, AUC 0.978) plus a
    facial-hypomimia head (`/screens/face`, dense optical flow over the
    face crop, after Bandini et al. *Cortex* 2017). The defensible
    contribution is the *fusion* — voice-only PD screening is already
    FDA-cleared elsewhere; voice + facial-hypomimia is open whitespace.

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
- **FastAPI** 0.115 · **Uvicorn** · **Pydantic v2** · WebSockets (streaming risk)
- **Motor** (async MongoDB) · **MongoDB Atlas**
- **TensorFlow-CPU** 2.20 (EfficientNetB0 affect CNN; Keras heads for adolescent + neuro)
- **XGBoost** 2.1 (gradient-boosted PD voice classifier + severity regressor)
- **OpenCV** 4.10 (YuNet C++ DNN face detector; Farneback optical flow for hypomimia)
- **praat-parselmouth** 0.4 + **librosa** 0.10 (PD voice acoustic features)
- **faster-whisper** 1.0 (local CTranslate2-backed Whisper, EN + ES)
- **pyahocorasick** 2.1 (C-backed Aho-Corasick risk scanner, bilingual)
- **anthropic** 0.69 (Claude for SOAP note drafting)
- **reportlab** 4.2 (PDF reports)
- **JWT** auth (`python-jose`) · **bcrypt** password hashing

### Native C++17 (pybind11) kernels
- `cpp_modules/` — image preprocessing (bilinear resize + normalize, SSE2)
- `cpp_modules_audio/` — log-mel spectrogram + FFT + DSA primitives
- `cpp_modules_risk/` — sliding-window risk densitometer (`std::deque` +
  per-tier counters; O(1) amortized add / count / escalation-slope). Each
  has a pure-Python fallback so the platform runs even when the extension
  isn't built.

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
    main.py        # platform shell — mounts every module via _MODULE_FACTORIES
    routers/       # platform-level routes (auth, health) + telehealth +
                   # streaming_risk (WebSocket mid-session surveillance)
    services/      # face_detector, preprocessor (C++), inference,
                   # transcriber, risk_scanner (bilingual Aho-Corasick),
                   # risk_window (C++ densitometer + Py fallback),
                   # emotion_hmm (Viterbi), note_drafter, pdf_report
    modules/
      telehealth/  # module 1 — therapy decision support
      adolescent/  # module 2 — face + voice screening (bilingual)
      neuro/       # module 3 — PD voice ensemble + face hypomimia
    models/        # MongoDB repositories
    schemas/       # Pydantic models
    utils/         # auth, rate limiting
  cpp_modules/        # pybind11 image kernel
  cpp_modules_audio/  # pybind11 spectrogram + FFT + DSA kernel
  cpp_modules_risk/   # pybind11 sliding-window risk densitometer
  ml/
    adolescent/    # face/age/voice training notebooks
    neuro/         # PD voice training notebook (v2) + keras_models + README
    checkpoints/   # trained .keras / .json model artifacts
  tests/           # pytest suite (streaming risk, spanish, risk window,
                   # neuro module, pd voice + face inference, ...)
frontend/
  src/
    modules/       # telehealth, adolescent, neuro (per-module React routes)
    pages/         # platform pages (Home, Login, Modules, ...)
    components/    # ConsentGate, RiskPanel, StreamingRiskBanner, ...
    lib/           # streamingRisk.js (WebSocket client)
    api/           # JWT-aware fetch wrapper
    styles/        # design system (single App.css)
.do/app.yaml       # DO App Platform spec
MODULES.md         # module architecture + how to wire a new module
PRIVACY.md         # compliance posture + BAA roadmap
paper/             # research manuscript (Parkinson's voice screening)
```

---

## License

All rights reserved. Tessera is a research / decision-support project; no
license to use, copy, modify, or distribute is granted without explicit
written permission from the author. The training corpora (FER-2013, RAF-DB)
and the open-source dependencies retain their original licenses.
