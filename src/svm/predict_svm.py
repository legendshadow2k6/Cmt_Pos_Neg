import joblib
import torch
import os
import numpy as np


# =========================================================
# Load model + vectorizer
# =========================================================

BASE_DIR = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        "..",
        ".."
    )
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "svm",
    "svm_sentiment_model.pkl"
)

VECTORIZER_PATH = os.path.join(
    BASE_DIR,
    "models",
    "svm",
    "tfidf_vectorizer.pkl"
)


svm_model = joblib.load(
    MODEL_PATH
)

vectorizer = joblib.load(
    VECTORIZER_PATH
)


# =========================================================
# Device
# =========================================================

device = "cpu"


# =========================================================
# Prediction function
# =========================================================

def predict_sentiment(text):

    # TF-IDF
    text_tfidf = vectorizer.transform(
        [text]
    )

    # Prediction
    prediction = svm_model.predict(
        text_tfidf
    )[0]

    # Decision score
    decision_score = svm_model.decision_function(
        text_tfidf
    )[0]

    # Convert decision score to a confidence-like value
    confidence = 1 / (
        1 + np.exp(-abs(decision_score))
    )

    # Label
    if prediction == 1:
        label = "POSITIVE"
    else:
        label = "NEGATIVE"

    return label, confidence


def predict_batch(texts):
    """Dự đoán nhiều bình luận cùng lúc. Trả về list[(label, confidence)]."""

    if not texts:
        return []

    X = vectorizer.transform(texts)

    predictions = svm_model.predict(X)
    scores = svm_model.decision_function(X)

    results = []

    for pred, score in zip(predictions, scores):
        confidence = 1 / (1 + np.exp(-abs(score)))
        label = "POSITIVE" if pred == 1 else "NEGATIVE"
        results.append((label, float(confidence)))

    return results


# =========================================================
# Main
# =========================================================

print("=" * 50)
print("SVM SENTIMENT PREDICTION")
print("=" * 50)

print("Model  : TF-IDF + SVM")
print("Device :", device)

print("\nNhập 'exit' để thoát.")


# =========================================================
# Interactive prediction
# =========================================================

if __name__ == "__main__":
    print("=" * 50)
    print("SVM SENTIMENT PREDICTION")
    print("=" * 50)

    print("Model  : TF-IDF + SVM")
    print("Device : cpu")

    print("\nNhập 'exit' để thoát.")

    while True:
        text = input("\nNhập bình luận: ")

        if text.lower() == "exit":
            print("Đã thoát.")
            break

        if not text.strip():
            continue

        label, confidence = predict_sentiment(text)

        print("\nKết quả:")
        print("Sentiment :", label)
        print(f"Confidence: {confidence:.2%}")