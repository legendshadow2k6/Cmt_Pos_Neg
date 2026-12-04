import os
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# ============================================================
# 1. CONFIG
# ============================================================

MODEL_NAME = "vinai/phobert-base"

# ============================================================
# PATH
# ============================================================

BASE_DIR = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        "..",
        ".."
    )
)

TRAIN_FILE = os.path.join(
    BASE_DIR,
    "data",
    "train_phobert.csv"
)

TEST_FILE = os.path.join(
    BASE_DIR,
    "data",
    "test_phobert.csv"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "models",
    "phobert",
    "phobert_sentiment"
)

# True = test nhanh 500 mẫu
# False = train toàn bộ dataset
QUICK_TEST = False

QUICK_TRAIN_SIZE = 500
QUICK_TEST_SIZE = 200

MAX_LENGTH = 128

BATCH_SIZE = 2
EVAL_BATCH_SIZE = 2

GRADIENT_ACCUMULATION_STEPS = 4

LEARNING_RATE = 2e-5

EPOCHS = 1 if QUICK_TEST else 3

RANDOM_STATE = 42


# ============================================================
# 2. CHECK GPU
# ============================================================

print("=" * 70)
print("PHOBERT SENTIMENT ANALYSIS")
print("=" * 70)

print("\nPyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():

    device = torch.device("cuda")

    gpu_name = torch.cuda.get_device_name(0)

    gpu_memory = (
        torch.cuda.get_device_properties(0).total_memory
        / 1024**3
    )

    print("GPU:", gpu_name)
    print(f"VRAM: {gpu_memory:.2f} GB")

else:

    device = torch.device("cpu")

    print("WARNING: CUDA không khả dụng.")
    print("Model sẽ chạy bằng CPU.")


# ============================================================
# 3. LOAD DATASET
# ============================================================

print("\n" + "=" * 70)
print("LOADING DATASET")
print("=" * 70)

if not os.path.exists(TRAIN_FILE):
    raise FileNotFoundError(
        f"Không tìm thấy {TRAIN_FILE}"
    )

if not os.path.exists(TEST_FILE):
    raise FileNotFoundError(
        f"Không tìm thấy {TEST_FILE}"
    )


train_df = pd.read_csv(TRAIN_FILE)
test_df = pd.read_csv(TEST_FILE)

print("\nTrain shape:", train_df.shape)
print("Test shape :", test_df.shape)

print("\nTrain columns:")
print(train_df.columns.tolist())

print("\nTest columns:")
print(test_df.columns.tolist())


# ============================================================
# 4. KIỂM TRA CỘT
# ============================================================

if "text" not in train_df.columns:
    raise ValueError(
        "Train dataset không có cột 'text'."
    )

if "label" not in train_df.columns:
    raise ValueError(
        "Train dataset không có cột 'label'."
    )

if "text" not in test_df.columns:
    raise ValueError(
        "Test dataset không có cột 'text'."
    )

if "label" not in test_df.columns:
    raise ValueError(
        "Test dataset không có cột 'label'."
    )


# ============================================================
# 5. XỬ LÝ LABEL
# ============================================================

print("\n" + "=" * 70)
print("LABEL DISTRIBUTION BEFORE FILTER")
print("=" * 70)

print("\nTrain:")
print(train_df["label"].value_counts())

print("\nTest:")
print(test_df["label"].value_counts())


# Chuyển label về chữ thường
train_df["label"] = (
    train_df["label"]
    .astype(str)
    .str.upper()
    .str.strip()
)

test_df["label"] = (
    test_df["label"]
    .astype(str)
    .str.upper()
    .str.strip()
)


# ============================================================
# 6. CHỈ GIỮ POSITIVE / NEGATIVE
# ============================================================

train_df = train_df[
    train_df["label"].isin(["POS", "NEG"])
].copy()

test_df = test_df[
    test_df["label"].isin(["POS", "NEG"])
].copy()


print("\n" + "=" * 70)
print("AFTER REMOVING NEUTRAL")
print("=" * 70)

print("\nTrain:")
print(train_df["label"].value_counts())

print("\nTest:")
print(test_df["label"].value_counts())


# ============================================================
# 7. CHUYỂN LABEL
# ============================================================

label_map = {
    "NEG": 0,
    "POS": 1
}

train_df["label"] = train_df["label"].map(label_map)
test_df["label"] = test_df["label"].map(label_map)


# Xóa null
train_df = train_df.dropna(
    subset=["text", "label"]
)

test_df = test_df.dropna(
    subset=["text", "label"]
)


# Chuyển text về string
train_df["text"] = train_df["text"].astype(str)
test_df["text"] = test_df["text"].astype(str)


# ============================================================
# 8. SHUFFLE DATA
# ============================================================

train_df = train_df.sample(
    frac=1,
    random_state=RANDOM_STATE
).reset_index(drop=True)

test_df = test_df.sample(
    frac=1,
    random_state=RANDOM_STATE
).reset_index(drop=True)


# ============================================================
# 9. QUICK TEST
# ============================================================

if QUICK_TEST:

    print("\n" + "=" * 70)
    print("QUICK TEST MODE")
    print("=" * 70)

    print(
        f"Train samples: {QUICK_TRAIN_SIZE}"
    )

    print(
        f"Test samples : {QUICK_TEST_SIZE}"
    )

    train_df = train_df.head(
        QUICK_TRAIN_SIZE
    )

    test_df = test_df.head(
        QUICK_TEST_SIZE
    )

else:

    print("\nFULL TRAINING MODE")

print("\nFinal train:", len(train_df))
print("Final test :", len(test_df))


# ============================================================
# 10. CREATE HUGGINGFACE DATASET
# ============================================================

train_dataset = Dataset.from_pandas(
    train_df[["text", "label"]],
    preserve_index=False
)

test_dataset = Dataset.from_pandas(
    test_df[["text", "label"]],
    preserve_index=False
)


# ============================================================
# 11. TOKENIZER
# ============================================================

print("\n" + "=" * 70)
print("LOADING PHOBERT TOKENIZER")
print("=" * 70)

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME
)


def tokenize_function(examples):

    return tokenizer(
        examples["text"],
        truncation=True,
        padding="max_length",
        max_length=MAX_LENGTH
    )


print("\nTokenizing train...")

train_dataset = train_dataset.map(
    tokenize_function,
    batched=True
)

print("Tokenizing test...")

test_dataset = test_dataset.map(
    tokenize_function,
    batched=True
)


# ============================================================
# 12. LOAD PHOBERT
# ============================================================

print("\n" + "=" * 70)
print("LOADING PHOBERT MODEL")
print("=" * 70)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2
)


# ============================================================
# 13. METRICS
# ============================================================

def compute_metrics(eval_pred):

    logits, labels = eval_pred

    predictions = np.argmax(
        logits,
        axis=-1
    )

    accuracy = accuracy_score(
        labels,
        predictions
    )

    precision = precision_score(
        labels,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        labels,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        labels,
        predictions,
        zero_division=0
    )

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1
    }


# ============================================================
# 14. TRAINING ARGUMENTS
# ============================================================

training_args = TrainingArguments(

    output_dir=OUTPUT_DIR,

    # Training
    num_train_epochs=EPOCHS,

    learning_rate=LEARNING_RATE,

    per_device_train_batch_size=BATCH_SIZE,

    per_device_eval_batch_size=EVAL_BATCH_SIZE,

    gradient_accumulation_steps=
        GRADIENT_ACCUMULATION_STEPS,

    # Evaluation
    eval_strategy="epoch",

    save_strategy="epoch",

    logging_strategy="steps",

    logging_steps=20,

    # Best model
    load_best_model_at_end=True,

    metric_for_best_model="f1",

    greater_is_better=True,

    # Memory
    fp16=torch.cuda.is_available(),

    # Other
    report_to="none",

    save_total_limit=1,

    seed=RANDOM_STATE
)


# ============================================================
# 15. TRAINER
# ============================================================

trainer = Trainer(

    model=model,

    args=training_args,

    train_dataset=train_dataset,

    eval_dataset=test_dataset,

    processing_class=tokenizer,

    compute_metrics=compute_metrics
)


# ============================================================
# 16. TRAIN
# ============================================================

print("\n" + "=" * 70)
print("START TRAINING")
print("=" * 70)

if torch.cuda.is_available():

    torch.cuda.empty_cache()

    print(
        "\nGPU memory before training:"
    )

    print(
        round(
            torch.cuda.memory_allocated()
            / 1024**2,
            2
        ),
        "MB"
    )


trainer.train()


# ============================================================
# 17. EVALUATION
# ============================================================

print("\n" + "=" * 70)
print("EVALUATION")
print("=" * 70)

results = trainer.evaluate()

print("\nResults:")

for key, value in results.items():

    if isinstance(value, float):

        print(
            f"{key}: {value:.4f}"
        )

    else:

        print(
            f"{key}: {value}"
        )


# ============================================================
# 18. PREDICTIONS
# ============================================================

print("\n" + "=" * 70)
print("GENERATING PREDICTIONS")
print("=" * 70)

prediction_output = trainer.predict(
    test_dataset
)

logits = prediction_output.predictions

y_pred = np.argmax(
    logits,
    axis=-1
)

y_true = np.array(
    test_df["label"].tolist()
)


# ============================================================
# 19. CLASSIFICATION REPORT
# ============================================================

print("\n" + "=" * 70)
print("CLASSIFICATION REPORT")
print("=" * 70)

print(
    classification_report(
        y_true,
        y_pred,
        target_names=[
            "Negative",
            "Positive"
        ],
        digits=4
    )
)


# ============================================================
# 20. CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_true,
    y_pred
)

print("\nConfusion Matrix:")
print(cm)


plt.figure(
    figsize=(7, 6)
)

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=[
        "Negative",
        "Positive"
    ],
    yticklabels=[
        "Negative",
        "Positive"
    ]
)

plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.title(
    "Confusion Matrix - PhoBERT"
)

plt.tight_layout()

cm_path = os.path.join(
    OUTPUT_DIR,
    "confusion_matrix.png"
)

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)

plt.savefig(
    cm_path,
    dpi=300
)

plt.show()

print(
    f"\nConfusion Matrix saved: {cm_path}"
)


# ============================================================
# 21. SAVE MODEL
# ============================================================

MODEL_OUTPUT = os.path.join(
    OUTPUT_DIR,
    "final_model"
)

print("\n" + "=" * 70)
print("SAVING MODEL")
print("=" * 70)

trainer.save_model(
    MODEL_OUTPUT
)

tokenizer.save_pretrained(
    MODEL_OUTPUT
)

print(
    f"Model saved to: {MODEL_OUTPUT}"
)


# ============================================================
# 22. INTERACTIVE PREDICTION
# ============================================================

print("\n" + "=" * 70)
print("INTERACTIVE PREDICTION")
print("=" * 70)

print(
    "\nNhập 'exit' để thoát."
)


def predict_sentiment(text):

    model.eval()

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=MAX_LENGTH
    )

    inputs = {
        key: value.to(model.device)
        for key, value in inputs.items()
    }

    with torch.no_grad():

        outputs = model(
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

    if prediction == 1:

        label = "Positive"

    else:

        label = "Negative"

    return label, confidence


while True:

    text = input(
        "\nNhập bình luận: "
    )

    if text.lower() == "exit":
        break

    if not text.strip():
        continue

    label, confidence = predict_sentiment(
        text
    )

    print(
        f"Prediction: {label}"
    )

    print(
        f"Confidence: {confidence:.2%}"
    )


print("\nDone!")