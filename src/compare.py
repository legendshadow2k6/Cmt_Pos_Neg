import os
import joblib
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification


# ============================================================
# PATH
# ============================================================

BASE_DIR = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        ".."
    )
)

# ---------------- SVM ----------------

SVM_MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "svm",
    "svm_sentiment_model.pkl"
)

TFIDF_PATH = os.path.join(
    BASE_DIR,
    "models",
    "svm",
    "tfidf_vectorizer.pkl"
)

# ---------------- PhoBERT ----------------

PHOBERT_MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "phobert",
    "phobert_sentiment",
    "final_model"
)


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# LOAD SVM
# ============================================================

print("Loading SVM...")

svm_model = joblib.load(
    SVM_MODEL_PATH
)

tfidf_vectorizer = joblib.load(
    TFIDF_PATH
)


# ============================================================
# LOAD PHOBERT
# ============================================================

print("Loading PhoBERT...")

tokenizer = AutoTokenizer.from_pretrained(
    PHOBERT_MODEL_PATH
)

phobert_model = AutoModelForSequenceClassification.from_pretrained(
    PHOBERT_MODEL_PATH
)

phobert_model.to(device)
phobert_model.eval()


# ============================================================
# LABEL
# ============================================================

LABEL_MAP = {
    0: "NEGATIVE",
    1: "POSITIVE"
}


# ============================================================
# SVM PREDICTION
# ============================================================

def predict_svm(text):

    text_tfidf = tfidf_vectorizer.transform(
        [text]
    )

    prediction = svm_model.predict(
        text_tfidf
    )[0]

    label = LABEL_MAP.get(
        int(prediction),
        str(prediction)
    )

    return label


# ============================================================
# PHOBERT PREDICTION
# ============================================================

def predict_phobert(text):

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=256
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    with torch.no_grad():

        outputs = phobert_model(
            **inputs
        )

        probabilities = torch.softmax(
            outputs.logits,
            dim=-1
        )

    prediction = torch.argmax(
        probabilities,
        dim=-1
    ).item()

    confidence = probabilities[
        0,
        prediction
    ].item()

    label = LABEL_MAP.get(
        prediction,
        str(prediction)
    )

    return label, confidence


# ============================================================
# DISPLAY
# ============================================================

def display_result(
    text,
    svm_label,
    phobert_label,
    phobert_confidence
):

    print()
    print("=" * 70)
    print("                    SO SÁNH 2 MODEL")
    print("=" * 70)

    print()
    print("Bình luận:")
    print(text)

    print()
    print("-" * 70)

    print(
        f"{'Model':<25}"
        f"{'Sentiment':<20}"
        f"{'Confidence':<20}"
    )

    print("-" * 70)

    print(
        f"{'TF-IDF + SVM':<25}"
        f"{svm_label:<20}"
        f"{'N/A':<20}"
    )

    print(
        f"{'PhoBERT':<25}"
        f"{phobert_label:<20}"
        f"{phobert_confidence:.2%}"
    )

    print("-" * 70)

    if svm_label == phobert_label:

        print(
            f"\nKết luận: Hai model cùng dự đoán "
            f"{svm_label}"
        )

    else:

        print(
            "\nKết luận: Hai model cho kết quả khác nhau"
        )

    print("=" * 70)


# ============================================================
# MAIN
# ============================================================

print()
print("=" * 70)
print("              SENTIMENT MODEL COMPARISON")
print("=" * 70)

print(f"Device: {device}")

if torch.cuda.is_available():

    print(
        f"GPU: {torch.cuda.get_device_name(0)}"
    )

print()
print("Nhập 'exit' để thoát.")


while True:

    text = input(
        "\nNhập bình luận: "
    ).strip()

    if text.lower() == "exit":

        print("\nĐã thoát.")
        break

    if not text:

        print("Vui lòng nhập bình luận.")

        continue

    # SVM
    svm_label = predict_svm(
        text
    )

    # PhoBERT
    phobert_label, phobert_confidence = predict_phobert(
        text
    )

    # Display
    display_result(
        text,
        svm_label,
        phobert_label,
        phobert_confidence
    )