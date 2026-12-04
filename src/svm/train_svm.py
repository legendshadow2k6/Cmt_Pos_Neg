import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)
import matplotlib.pyplot as plt
import joblib
import os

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

MODEL_DIR = os.path.join(
    BASE_DIR,
    "models",
    "svm"
)

os.makedirs(
    MODEL_DIR,
    exist_ok=True
)


# ============================================================
# LOAD DATASET
# ============================================================

train_df = pd.read_csv(TRAIN_FILE)
test_df = pd.read_csv(TEST_FILE)

def clean_binary_dataset(df):
    df = df.copy()

    df = df.dropna(subset=["text", "label"])
    df["text"] = df["text"].astype(str).str.strip()

    # Chuẩn hóa nhãn: pos/POS → POS
    df["label"] = df["label"].astype(str).str.strip().str.upper()

    # Chỉ giữ Positive và Negative
    df = df[df["label"].isin(["POS", "NEG"])]

    # Đổi nhãn sang số
    df["label"] = df["label"].map({
        "NEG": 0,
        "POS": 1
    })

    return df.reset_index(drop=True)

raw_test_df = pd.read_csv(TEST_FILE)

print("===== TEST GỐC =====")
print(raw_test_df.head())
print(raw_test_df.columns)
print(raw_test_df["label"].value_counts(dropna=False))
print(raw_test_df["label"].unique()[:20])

train_df = clean_binary_dataset(train_df)
test_df = clean_binary_dataset(test_df)

print("Train:")
print(train_df["label"].value_counts())

print("\nTest:")
print(test_df["label"].value_counts())


X_train, X_valid, y_train, y_valid = train_test_split(
    train_df["text"],
    train_df["label"],
    test_size=0.15,
    random_state=42,
    stratify=train_df["label"]
)

X_test = test_df["text"]
y_test = test_df["label"]

print("Train:", len(X_train))
print("Validation:", len(X_valid))
print("Test:", len(X_test))


# Chuyển bình luận thành vector TF-IDF
tfidf = TfidfVectorizer(
    max_features=20000,
    ngram_range=(1, 2),
    sublinear_tf=True
)

X_train_tfidf = tfidf.fit_transform(X_train)

# Validation và Test chỉ transform, không fit lại
X_valid_tfidf = tfidf.transform(X_valid)
X_test_tfidf = tfidf.transform(X_test)

print("TF-IDF Train:", X_train_tfidf.shape)
print("TF-IDF Validation:", X_valid_tfidf.shape)
print("TF-IDF Test:", X_test_tfidf.shape)

# Train SVM
svm_model = LinearSVC()

svm_model.fit(X_train_tfidf, y_train)

print("Đã train xong SVM.")

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

# Dự đoán trên Validation
y_valid_pred = svm_model.predict(X_valid_tfidf)

print("===== KẾT QUẢ VALIDATION =====")
print("Accuracy :", accuracy_score(y_valid, y_valid_pred))
print("Precision:", precision_score(y_valid, y_valid_pred))
print("Recall   :", recall_score(y_valid, y_valid_pred))
print("F1-score :", f1_score(y_valid, y_valid_pred))

print("\n", classification_report(
    y_valid,
    y_valid_pred,
    target_names=["Negative", "Positive"]
))

# Train model cuối bằng toàn bộ tập train
final_tfidf = TfidfVectorizer(
    max_features=20000,
    ngram_range=(1, 2),
    sublinear_tf=True
)

X_full_train_tfidf = final_tfidf.fit_transform(train_df["text"])
X_final_test_tfidf = final_tfidf.transform(test_df["text"])

final_svm_model = LinearSVC()
final_svm_model.fit(X_full_train_tfidf, train_df["label"])

# Dự đoán test
y_test_pred = final_svm_model.predict(X_final_test_tfidf)

print("===== KẾT QUẢ TEST =====")
print("Accuracy :", accuracy_score(y_test, y_test_pred))
print("Precision:", precision_score(y_test, y_test_pred))
print("Recall   :", recall_score(y_test, y_test_pred))
print("F1-score :", f1_score(y_test, y_test_pred))

print("\n", classification_report(
    y_test,
    y_test_pred,
    target_names=["Negative", "Positive"]
))

# Confusion Matrix
cm = confusion_matrix(y_test, y_test_pred)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Negative", "Positive"]
)

display.plot(cmap="Blues")
plt.title("Confusion Matrix - TF-IDF + SVM")
plt.show()

SVM_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "svm_sentiment_model.pkl"
)

TFIDF_PATH = os.path.join(
    MODEL_DIR,
    "tfidf_vectorizer.pkl"
)

joblib.dump(
    final_svm_model,
    SVM_MODEL_PATH
)

joblib.dump(
    final_tfidf,
    TFIDF_PATH
)

print("Đã lưu model và vectorizer.")

# Hàm dự đoán một bình luận mới
def predict_sentiment(text):
    text = text.strip()

    if not text:
        return "Bạn chưa nhập bình luận."

    text_tfidf = final_tfidf.transform([text])
    prediction = final_svm_model.predict(text_tfidf)[0]

    if prediction == 1:
        return "Positive (Tích cực)"
    else:
        return "Negative (Tiêu cực)"


# Nhập bình luận từ bàn phím
new_comment = input("\nNhập bình luận cần dự đoán: ")

result = predict_sentiment(new_comment)

print("Kết quả:", result)