from pathlib import Path

import joblib

path = Path(__file__).resolve().parents[1] / "models" / "sentiment_tuned.joblib"
model = joblib.load(path)


def predict(text: str) -> tuple[str, float]:
    probabilities = model.predict_proba([text])[0]
    index = probabilities.argmax()
    return str(model.classes_[index]), float(probabilities[index])


if __name__ == "__main__":
    label, score = predict(input("Введите отзыв: "))
    print(f"{label} ({score:.4f})")
