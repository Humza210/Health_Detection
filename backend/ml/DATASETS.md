# Datasets

## What's actually on Kaggle

There is **no** Kaggle dataset that labels faces as "depressed" or
"anxious" with clinically validated ground truth — those datasets
(DAIC-WOZ, AVEC) live behind ethics-review gates. What Kaggle *does* have
is facial-expression datasets (FER-2013 and re-distributions). The
standard research workaround — and the one this project uses — is to map
expression labels to a depression / anxiety / neutral proxy.

> **This mapping is a proxy, not a clinical label.** A face labelled
> "sad" in FER-2013 is not a depressed person. Models trained this way
> can pick up surface cues correlated with low mood / anxiety in
> photographs, nothing more. The frontend disclaimer reflects this.

## Datasets used

| Slug (Kaggle)                                       | Why                              | Approx size |
| --------------------------------------------------- | -------------------------------- | ----------- |
| `msambare/fer2013`                                  | Primary — 7 expressions, ~35k    | ~60 MB      |
| `jonathanoheix/face-expression-recognition-dataset` | Secondary — same 7 expressions   | ~60 MB      |
| `ananthu017/emotion-detection-fer`                  | Optional augmentation             | ~60 MB      |

All three follow an ImageFolder layout with classes:

```
angry / disgust / fear / happy / neutral / sad / surprise
```

## Label mapping

```
sad      → depression
fear     → anxiety
neutral  → neutral
angry    → (dropped — ambiguous)
disgust  → (dropped)
happy    → (dropped — not a useful negative for this task)
surprise → (dropped)
```

We drop ambiguous classes rather than force them into the 3-way bucket;
the result is a cleaner training signal at the cost of a smaller dataset.
If you need more data, point `prepare_dataset.py` at multiple Kaggle
slugs and it will merge them.

## Getting credentials

1. Log in to <https://www.kaggle.com>.
2. Account → "Create New API Token" → downloads `kaggle.json`.
3. `mkdir -p ~/.kaggle && mv kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json`
   *— or — export `KAGGLE_USERNAME` and `KAGGLE_KEY` as env vars.*

## One-shot pipeline

```bash
cd backend
pip install -r ml/requirements-train.txt
python -m ml.kaggle_download                  # downloads + unzips
python -m ml.prepare_dataset                  # remaps to depression/anxiety/neutral
python -m ml.train --data ./ml/data/prepared \
    --output ./ml/checkpoints --epochs 10 --fine-tune-epochs 5
```

Outputs `./ml/checkpoints/mental_health_cnn.keras`, which is what
`MODEL_PATH` in `.env` should point at.

## Why not include the data in the repo

* Licence (FER-2013 is CC0 but redistribution etiquette is to link).
* Size (≈150 MB across the three).
* CI doesn't need it — `data_loader.py` is the only consumer and the
  inference service has a stub fallback.
