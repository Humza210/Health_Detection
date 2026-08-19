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
| **Neuro** | API only (Phase A.5) | Prodromal Parkinson's — voice acoustic ensemble + facial-hypomimia head + late fusion | Primary care + neurology |
| **Cortex (EEG)** | planned | EEG-based ADHD + abnormality screening | Neurodevelopmental clinicians |

"API only" means the backend endpoints are mounted and tested but no UI
ships: `frontend/src/modules/index.jsx` registers Neuro with
`status: 'planned'` and no component, and `App.jsx` mounts only modules
that are both `live` and have one — so there is no `/neuro` route in the
browser. Reach it via the API (see `/docs`).

See [MODULES.md](./MODULES.md) for the module architecture and how a new
module is wired into the platform shell.

### Research outputs

- **Neuro / Parkinson's voice screening — corpus-identity leakage.** A
  multi-task MLP + XGBoost ensemble over a 26-d acoustic feature contract,
  trained on three pooled open PD voice corpora (UCI Little, UCI
  Telemonitoring, Sakar 2018), originally reported a high AUC under what
  was described as subject-disjoint 5-fold CV. **That result did not
  survive audit and should not be cited.** The pooled set is 96.5%
  positive, the folds were not in fact subject-disjoint, and corpus
  identity is recoverable from the shared acoustic features at AUC
  0.999–1.000 — so a model nominally detecting dysphonia can reach ceiling
  performance by detecting recording protocol. Under leave-one-corpus-out
  the model transfers at or below chance; the honest within-corpus
  estimate is **approximately 0.76**, below the Sakar 2018 single-corpus
  baseline of 0.88.

  The corrected analysis is
  [`paper/corpus_identity_leakage.pdf`](./paper/corpus_identity_leakage.pdf),
  with a runnable eight-protocol harness and its output in
  [`paper/`](./paper/). The earlier manuscript is retained there, marked
  superseded. See
  [`backend/ml/neuro/README.md`](./backend/ml/neuro/README.md) for the
  training runbook.

  **The two caveats below were written before the audit; the audit
  supersedes them and quantifies what they left open.**

  1. *The grouping is not fully subject-disjoint.* The split
     (`colab_train_pd_voice_v2.ipynb` cell 16) is
     `GroupKFold(groups=subjects_full)`, and the group key is built in
     cell 12 from each corpus's id column. For Telemonitoring
     (`subject#`, 42 groups) and Sakar 2018 (`id`, 252 groups) that key
     is the subject. For UCI Little the column is `name`, whose values
     are per-*recording* (`phon_R01_S01_1`, `phon_R01_S01_2`, …), so its
     195 rows from 31 people become 195 groups and one person's
     recordings can land on both sides of a fold. The pipeline therefore
     forms 489 groups, not 325. Little is 2.9% of rows, so the direct
     effect is small — but it is the same recording-level leak the
     manuscript identifies as the flaw in prior work.
  2. *Corpus identity is close to a label, and is readable from the
     features.* Telemonitoring has no status column, so cell 12 labels
     all 5 875 of its rows PD; the pooled set is ~96% PD. Feature
     coverage differs by corpus — `f0_mean`/`f0_min`/`f0_max` come only
     from Little, `mfcc_mean_1..5` only from Sakar 2018 — so "neither
     present" identifies Telemonitoring, which is 100% PD. Grouping by
     subject does not break this: subjects nest inside corpora, so every
     fold sees all three corpora on both sides. The audit measured this
     share directly: a classifier given only the *missingness mask* — no
     acoustic values at all — reaches AUC 0.943, and corpus identity is
     recoverable from the shared feature values at 0.999–1.000. The
     shortcut is not a component of the reported figure; it is
     substantially the whole of it.

  **Reproducing the AUC figure.** It is *not* reproducible from what is
  committed. The notebook is stored with **no cell outputs**, so the
  figure appears nowhere in it — its provenance is the commit subject of
  `e1e600c`, which cell 22 generates automatically from the run's
  `ens_auc`. The committed checkpoints cannot be used to recompute it
  either: they come from cell 20, which trains on all data with no fold
  held out. To regenerate it you need to re-run the training:

  1. *Data.* Nothing is vendored. UCI 174 (Little) and 189
     (Telemonitoring) are fetched by `ucimlrepo` from
     `archive.ics.uci.edu` — no credentials, but outbound access to that
     host is required. Sakar 2018 comes from the Kaggle mirror
     `dipayanbiswas/parkinsons-disease-speech-signal-features`, which
     needs a `kaggle.json` API token (cell 8 uploads it interactively).
  2. *Cells to run,* in order, in Colab on a CPU runtime: **2** (deps),
     **6** (clone the repo for `keras_models.py`; prompts for a GitHub
     PAT), **8** (Kaggle credentials), **10** (download), **12** (map to
     the 26-d contract), **14** (assemble arrays), **16** (build the
     folds), **18** (per-fold MLP + XGBoost; this is the cell that prints
     `ens_auc` mean ± std — the reported figure). Cells 4, 20 and 22 are
     only needed to save and push new checkpoints; cell 24 (mPower) is
     unrun scaffolding and requires separate Synapse authorization.
  3. *Expect drift.* Cell 18 seeds only the augmentation
     (`augment_features(seed=fold_idx)`); Keras initialization, shuffling
     and XGBoost subsampling are unseeded, so fold metrics vary run to
     run. `GroupKFold` itself is deterministic.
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
- [Reproducibility](#reproducibility)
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
    ensemble (`POST /api/v1/neuro/screens/voice` — its reported AUC is
    superseded, see [Research outputs](#research-outputs)) plus a
    facial-hypomimia head (`/screens/face`, dense optical flow over the
    face crop, after Bandini et al. *Cortex* 2017), combined by
    `POST /screens/fuse` into a single risk band. The defensible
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

### Native modules

The three C++17 / pybind11 extensions are **not opt-in** — they are listed
as path requirements in `backend/requirements.txt`:

```
./cpp_modules
./cpp_modules_audio
./cpp_modules_risk
```

so the `pip install -r requirements.txt` above builds and installs them,
and so does `.do/app.yaml`'s `build_command`. The deployed image runs the
native kernels, not the Python parity implementations. Build deps
(gcc/g++, Python headers) ship with the DO Python buildpack; pybind11 is
pulled per-extension via `build-system.requires` in each `pyproject.toml`.

Every extension still has a pure-Python parity implementation
(`services/preprocessor.py`, `services/risk_window.py`,
`modules/adolescent/services/audio_features.py`) that is selected
automatically if the import fails, so a broken toolchain degrades rather
than breaking the deploy. That fallback is the safety net, not the
default.

To build them on their own, without reinstalling the whole dependency
set:

```bash
cd backend
make native          # pip install ./cpp_modules ./cpp_modules_audio ./cpp_modules_risk
make native-verify   # import all three; non-zero exit if any is missing
```

Equivalently, without make:

```bash
cd backend
pip install ./cpp_modules ./cpp_modules_audio ./cpp_modules_risk
python -c "import agile_image, agile_audio, tessera_risk"
```

To confirm which path a running backend took, check the startup log —
`services/preprocessor.py` logs `Using native C++ image preprocessor` or
`Native C++ preprocessor unavailable — using NumPy fallback`.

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

Cost: `.do/app.yaml` ships `instance_size_slug: basic-xxs` (~$5/mo,
512 MB RAM) + frontend static site (free). At 512 MB, set
`ENABLE_TRANSCRIPTION=false` (the spec defaults it to `true`) unless you
bump the slug — Whisper-tiny adds ~600 MB resident, which does not fit.
`basic-xs` (~$12/mo, 1 GB) is the smallest slug that holds
transcription.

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
paper/             # leakage manuscript (current) + superseded manuscript
                   # + reproducibility harness and results
```

---

## Reproducibility

The corpus-identity leakage analysis ships as a manuscript
([`paper/corpus_identity_leakage.pdf`](./paper/corpus_identity_leakage.pdf),
source alongside it) plus a runnable harness:
[`paper/pd_leakage_experiment.py`](./paper/pd_leakage_experiment.py)
evaluates eight protocols over the same pooled data and the same model,
changing only the split, and [`paper/results.json`](./paper/results.json)
holds the run reported in the paper. No corpora are vendored — all three
are fetched from their public sources at runtime; see
[`paper/README.md`](./paper/README.md) to run it.

---

## License

All rights reserved. Tessera is a research / decision-support project; no
license to use, copy, modify, or distribute is granted without explicit
written permission from the author. The training corpora (FER-2013, RAF-DB)
and the open-source dependencies retain their original licenses.
