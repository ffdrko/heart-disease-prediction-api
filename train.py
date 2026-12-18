"""Train the heart-disease classifier and save it with joblib.

Dataset: Kaggle "Heart Disease Dataset" by johnsmith88
https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset

Kaggle requires authentication for a direct download, so this script reuses
``data/heart.csv`` if present. Otherwise it downloads a GitHub mirror of the
exact same ``heart.csv`` (same columns/header; verified at build time to have
1025 data rows) and saves it to ``data/heart.csv`` for future runs.
"""

import io
import json
from pathlib import Path
from urllib.request import urlopen

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "heart.csv"
MODEL_PATH = BASE_DIR / "model" / "heart_model.joblib"
METADATA_PATH = BASE_DIR / "model" / "metadata.json"

FEATURES = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal",
]
TARGET = "target"

# GitHub mirrors of the Kaggle heart.csv (Kaggle itself needs auth).
MIRROR_URLS = [
    "https://raw.githubusercontent.com/GehadGad/Heart-disease-dataset/main/heart.csv",
    "https://raw.githubusercontent.com/trishakumar/Data-Science-Projects/main/Project%208%3A%20Heart%20Disease%20Classification/heart.csv",
]


def load_data() -> pd.DataFrame:
    if DATA_PATH.exists():
        df = pd.read_csv(DATA_PATH)
        print(f"Loaded local dataset {DATA_PATH}: {df.shape}")
        return df

    errors = []
    for url in MIRROR_URLS:
        try:
            print(f"Downloading dataset mirror: {url}")
            raw = urlopen(url, timeout=30).read().decode("utf-8")
            df = pd.read_csv(io.StringIO(raw))
            if list(df.columns) == FEATURES + [TARGET]:
                DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
                df.to_csv(DATA_PATH, index=False)
                print(f"Saved dataset to {DATA_PATH}: {df.shape}")
                return df
            errors.append(f"{url}: unexpected columns {list(df.columns)}")
        except Exception as exc:
            errors.append(f"{url}: {exc}")

    raise RuntimeError(
        "Could not obtain heart.csv. Download it manually from "
        "https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset "
        f"and place it at {DATA_PATH}. Errors: {errors}"
    )


def build_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=300,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def main() -> None:
    df = load_data()
    missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing columns: {missing}")

    X = df[FEATURES]
    y = df[TARGET].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    eval_model = build_pipeline()
    eval_model.fit(X_train, y_train)
    holdout_accuracy = accuracy_score(y_test, eval_model.predict(X_test))
    print(f"Holdout accuracy (train/test split, before refit): {holdout_accuracy:.4f}")
    print(classification_report(y_test, eval_model.predict(X_test), zero_division=0))

    # Refit on all available data for the deployed model.
    final_model = build_pipeline()
    final_model.fit(X, y)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, MODEL_PATH)
    print(f"Saved model to {MODEL_PATH}")

    metadata = {
        "model_type": "RandomForestClassifier",
        "pipeline": "SimpleImputer(median) -> RandomForestClassifier(n_estimators=300, random_state=42)",
        "features": FEATURES,
        "target": TARGET,
        "dataset_rows": int(len(df)),
        "dataset_source": "https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset",
        "holdout_accuracy": round(float(holdout_accuracy), 4),
        "note": "Holdout accuracy measured on a 20% stratified split before refitting on all rows.",
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved metadata to {METADATA_PATH}")


if __name__ == "__main__":
    main()
