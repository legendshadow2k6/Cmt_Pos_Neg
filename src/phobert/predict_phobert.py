import os
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)


# ==========================================
# PROJECT ROOT
# ==========================================

BASE_DIR = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        "..",
        ".."
    )
)


# ==========================================
# MODEL PATH
# ==========================================

MODEL_DIR = os.path.join(
    BASE_DIR,
    "models",
    "phobert",
    "phobert_sentiment",
    "final_model"
)


print("Model path:")
print(MODEL_DIR)


# ==========================================
# DEVICE
# ==========================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)


# ==========================================
# LOAD TOKENIZER
# ==========================================

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_DIR
)


# ==========================================
# LOAD MODEL
# ==========================================

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_DIR
)

model.to(device)

model.eval()


# ==========================================
# PREDICT
# ==========================================

def predict_sentiment(text):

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

        outputs = model(**inputs)

        probabilities = torch.softmax(
            outputs.logits,
            dim=1
        )

        prediction = torch.argmax(
            probabilities,
            dim=1
        ).item()


    confidence = probabilities[0][prediction].item()


    if prediction == 0:
        label = "NEGATIVE"
    else:
        label = "POSITIVE"


    return label, confidence


def predict_batch(texts, batch_size=16):
    """Dự đoán nhiều bình luận theo batch (nhanh hơn gọi từng câu)."""

    results = []

    for i in range(0, len(texts), batch_size):

        chunk = texts[i:i + batch_size]

        inputs = tokenizer(
            chunk,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=256
        )

        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            logits = model(**inputs).logits
            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(probs, dim=1)

        for j in range(len(chunk)):
            p = preds[j].item()
            label = "NEGATIVE" if p == 0 else "POSITIVE"
            results.append((label, probs[j][p].item()))

    return results


# ==========================================
# TEST IN TERMINAL
# ==========================================

if __name__ == "__main__":

    while True:

        text = input(
            "\nNhập bình luận "
            "(gõ exit để thoát): "
        )

        if text.lower() == "exit":
            break


        label, confidence = predict_sentiment(
            text
        )


        print(
            f"\nPhoBERT: {label}"
        )

        print(
            f"Confidence: {confidence:.2%}"
        )