from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"


def split_data():
    df = pd.read_csv(ROOT / "data" / "reviews_clean.csv")
    return train_test_split(
        df["text"], df["label"], test_size=0.2,
        stratify=df["label"], random_state=42,
    )


def make_pipeline(classifier):
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2)),
        ("clf", classifier),
    ])


def logistic():
    return LogisticRegression(
        max_iter=1000, class_weight="balanced", random_state=42,
    )


if __name__ == "__main__":
    x_train, x_test, y_train, y_test = split_data()
    model = make_pipeline(logistic())
    model.fit(x_train, y_train)
    print(classification_report(y_test, model.predict(x_test), digits=4))
    MODELS.mkdir(exist_ok=True)
    joblib.dump(model, MODELS / "sentiment_v1.joblib")
