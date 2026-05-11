# AgileWorld — CNN Mental-Health Indicator Detector

A research/educational project that uses a CNN to estimate visible cues that
correlate with self-reported depression / anxiety from a facial image. The
user can capture an image via webcam or upload a photo; the result is shown
on the frontend and persisted in MongoDB.

> **DISCLAIMER**
> This system is for research and educational use only. It is **not** a
> medical device and does **not** provide a clinical diagnosis. Detecting
> depression or anxiety from a face is an open research problem; outputs
> should never be used as a substitute for evaluation by a licensed
> professional. If you or someone you know is struggling, please contact a
> local crisis hotline or mental-health professional.

## Architecture

```
        ┌─────────────────────┐         ┌───────────────────────────────┐
        │   React frontend    │  HTTPS  │  FastAPI backend (Python)     │
        │  (AWS Amplify)      ├────────►│  - /api/v1/predict            │
        │  webcam + upload    │  JWT    │  - /api/v1/history            │
        └─────────────────────┘         │  - /api/v1/auth               │
                                        └─────────┬─────────────────────┘
                                                  │
                          ┌───────────────────────┼───────────────────────┐
                          │                       │                       │
                  ┌───────▼────────┐     ┌────────▼────────┐     ┌────────▼─────────┐
                  │  CNN model     │     │  MongoDB Atlas  │     │  C++ preprocess  │
                  │  (Keras/TF)    │     │  users + preds  │     │  (pybind11)      │
                  └────────────────┘     └─────────────────┘     └──────────────────┘
```

### Stack

| Layer        | Tech                                                   |
| ------------ | ------------------------------------------------------ |
| Frontend     | React 18, AWS Amplify hosting, Webcam API              |
| API          | FastAPI (Python 3.11), Uvicorn                         |
| ML           | TensorFlow/Keras CNN (MobileNetV2 transfer-learning)   |
| Native       | C++17 image preprocessor exposed via pybind11          |
| Algorithms   | Custom LRU cache, min-heap priority queue, sliding-win |
| Database     | MongoDB (Motor async driver) — Atlas in prod           |
| Auth         | JWT (HS256), bcrypt password hashing                   |
| CI           | GitHub Actions (pytest + jest)                         |
| Deploy       | AWS Amplify (frontend) — Digital Ocean App Platform later |

## Quick start (local)

```bash
# backend
cd backend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp ../.env.example .env       # edit values
uvicorn app.main:app --reload --port 8000

# frontend
cd ../frontend
npm install
npm start
```

## Tests

```bash
cd backend && pytest -q
cd ../frontend && npm test -- --watchAll=false
```

## Training the model

We use Kaggle's FER-2013-family datasets and remap their expression labels
to `{depression, anxiety, neutral}` as a research proxy. Full rationale,
dataset slugs and label table are in `backend/ml/DATASETS.md`.

```bash
cd backend
pip install -r ml/requirements-train.txt
# auth: place kaggle.json at ~/.kaggle/ OR set KAGGLE_USERNAME / KAGGLE_KEY
python -m ml.kaggle_download
python -m ml.prepare_dataset --clean
python -m ml.train --data ml/data/prepared --output ml/checkpoints \
    --epochs 12 --fine-tune-epochs 6
```

Or open `backend/ml/colab_train.ipynb` in Colab for a one-click GPU run.
The resulting `ml/checkpoints/mental_health_cnn.keras` is what `MODEL_PATH`
in `.env` should point to.

## Deployment

- **Frontend** — pushed to `main` is auto-built by AWS Amplify using
  `amplify.yml`. The frontend's API base URL is injected at build time via
  `REACT_APP_API_BASE_URL`.
- **Backend** — currently deployable to Digital Ocean App Platform or any
  container host. Provide MongoDB and JWT secrets via env vars (see below).

## Environment variables

See `.env.example` for the full list.
