import gradio as gr
import pandas as pd

from src.svm.predict_svm import (
    predict_sentiment as predict_svm,
    predict_batch as predict_svm_batch,
)
from src.phobert.predict_phobert import (
    predict_sentiment as predict_phobert,
    predict_batch as predict_phobert_batch,
)
from src.shopee_crawler import fetch_shopee_comments, login_shopee


# =========================
# 3 CHẾ ĐỘ PHÂN TÍCH
# =========================

MODE_SVM = "Chỉ SVM"
MODE_PHOBERT = "Chỉ PhoBERT"
MODE_BOTH = "Cả hai (SVM + PhoBERT)"

MODES = [MODE_SVM, MODE_PHOBERT, MODE_BOTH]

NOT_USED = "— (không dùng)"


# =========================
# TAB 1: MỘT BÌNH LUẬN
# =========================

def analyze_single(comment, mode):
    """Phân tích một bình luận theo chế độ đã chọn."""

    if not comment or not comment.strip():
        return ("Chưa nhập bình luận", "-", "Chưa nhập bình luận", "-")

    svm_label, svm_conf = NOT_USED, "-"
    pho_label, pho_conf = NOT_USED, "-"

    if mode in (MODE_SVM, MODE_BOTH):
        label, conf = predict_svm(comment)
        svm_label, svm_conf = label, f"{conf:.2%}"

    if mode in (MODE_PHOBERT, MODE_BOTH):
        label, conf = predict_phobert(comment)
        pho_label, pho_conf = label, f"{conf:.2%}"

    return svm_label, svm_conf, pho_label, pho_conf


# =========================
# TAB 2: PHÂN TÍCH HÀNG LOẠT
# =========================

def count_stats(labels, model_name):
    """Đếm POSITIVE / NEGATIVE và tính % cho một mô hình."""

    total = len(labels)
    pos = sum(1 for lb in labels if lb == "POSITIVE")
    neg = total - pos

    return {
        "Mô hình": model_name,
        "Tổng bình luận": total,
        "POSITIVE (số lượng)": pos,
        "POSITIVE (%)": f"{pos / total:.1%}",
        "NEGATIVE (số lượng)": neg,
        "NEGATIVE (%)": f"{neg / total:.1%}",
    }


def classify_comments(comments, mode):
    """
    comments: list[dict] có khóa 'text' và 'stars' (stars có thể None).
    Trả về (câu tổng kết, bảng thống kê POS/NEG, bảng chi tiết).
    """

    texts = [c["text"] for c in comments]
    n = len(texts)

    use_svm = mode in (MODE_SVM, MODE_BOTH)
    use_pho = mode in (MODE_PHOBERT, MODE_BOTH)

    svm_res = predict_svm_batch(texts) if use_svm else None
    pho_res = predict_phobert_batch(texts) if use_pho else None

    # ---------- BẢNG CHI TIẾT ----------
    rows = []

    for i, c in enumerate(comments):
        row = {
            "Bình luận": c["text"],
            "Số sao": c.get("stars") if c.get("stars") is not None else "-",
        }

        if use_svm:
            row["SVM"] = svm_res[i][0]
            row["SVM conf"] = f"{svm_res[i][1]:.1%}"

        if use_pho:
            row["PhoBERT"] = pho_res[i][0]
            row["PhoBERT conf"] = f"{pho_res[i][1]:.1%}"

        if use_svm and use_pho:
            row["Đồng thuận"] = (
                "✅" if svm_res[i][0] == pho_res[i][0] else "⚠️ Khác nhau"
            )

        rows.append(row)

    detail_df = pd.DataFrame(rows)

    # ---------- THỐNG KÊ POS / NEG ----------
    stats_rows = []
    summary_lines = [f"Đã phân tích {n} bình luận."]

    if use_svm:
        s = count_stats([r[0] for r in svm_res], "SVM")
        stats_rows.append(s)
        summary_lines.append(
            f"• SVM     : {s['POSITIVE (số lượng)']} POSITIVE ({s['POSITIVE (%)']}) "
            f"| {s['NEGATIVE (số lượng)']} NEGATIVE ({s['NEGATIVE (%)']})"
        )

    if use_pho:
        s = count_stats([r[0] for r in pho_res], "PhoBERT")
        stats_rows.append(s)
        summary_lines.append(
            f"• PhoBERT : {s['POSITIVE (số lượng)']} POSITIVE ({s['POSITIVE (%)']}) "
            f"| {s['NEGATIVE (số lượng)']} NEGATIVE ({s['NEGATIVE (%)']})"
        )

    if use_svm and use_pho:
        agree = sum(1 for a, b in zip(svm_res, pho_res) if a[0] == b[0])
        summary_lines.append(
            f"• Hai mô hình dự đoán giống nhau: {agree}/{n} bình luận "
            f"({agree / n:.1%})"
        )

    return "\n".join(summary_lines), pd.DataFrame(stats_rows), detail_df


def analyze_shopee_link(url, max_comments, mode):
    """Lấy bình luận từ link Shopee rồi phân loại."""

    if not url or not url.strip():
        return "Chưa nhập link sản phẩm.", None, None

    try:
        comments = fetch_shopee_comments(url, max_comments=int(max_comments))
    except Exception as e:
        return f"❌ Không lấy được bình luận: {e}", None, None

    if not comments:
        return (
            "Không lấy được bình luận nào (sản phẩm chưa có đánh giá có nội "
            "dung, hoặc Shopee đã chặn). Bạn thử tải file hoặc dán thủ công.",
            None,
            None,
        )

    return classify_comments(comments, mode)


def do_login():
    """Mở trình duyệt để đăng nhập Shopee (làm 1 lần)."""
    try:
        return login_shopee()
    except Exception as e:
        return f"❌ {e}"


def analyze_file(file, mode):
    """Phân tích bình luận từ file .csv (cột text/comment/...) hoặc .txt (mỗi dòng 1 bình luận)."""

    if file is None:
        return "Chưa chọn file.", None, None

    path = file if isinstance(file, str) else file.name

    try:
        if path.lower().endswith(".csv"):
            df = pd.read_csv(path)
            wanted = ["text", "comment", "review", "binh luan",
                      "bình luận", "noi dung", "nội dung"]
            col = next(
                (c for c in df.columns if str(c).strip().lower() in wanted),
                df.columns[0]
            )
            lines = df[col].dropna().astype(str).str.strip().tolist()
        else:
            with open(path, encoding="utf-8") as f:
                lines = [ln.strip() for ln in f if ln.strip()]
    except Exception as e:
        return f"❌ Không đọc được file: {e}", None, None

    lines = [ln for ln in lines if ln][:500]   # giới hạn 500 dòng

    if not lines:
        return "File không có bình luận nào.", None, None

    return classify_comments(
        [{"text": ln, "stars": None} for ln in lines], mode
    )


def analyze_pasted(text, mode):
    """Dán nhiều bình luận, mỗi dòng một bình luận."""

    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]

    if not lines:
        return "Chưa nhập bình luận.", None, None

    return classify_comments(
        [{"text": ln, "stars": None} for ln in lines], mode
    )


# =========================
# GRADIO INTERFACE
# =========================

with gr.Blocks(title="Vietnamese Sentiment Analysis") as demo:

    gr.Markdown(
        """
        # 🧠 Vietnamese Sentiment Analysis

        ### Phân loại cảm xúc bình luận bằng TF-IDF + SVM và PhoBERT
        """
    )

    # Chọn chế độ: áp dụng cho tất cả các tab bên dưới
    mode_select = gr.Radio(
        choices=MODES,
        value=MODE_BOTH,
        label="🤖 Chọn mô hình phân tích",
        info="Chọn 1 trong 3 chế độ: chỉ SVM, chỉ PhoBERT, hoặc cả hai để so sánh.",
    )

    # ---------- TAB 1 ----------
    with gr.Tab("💬 Một bình luận"):

        comment = gr.Textbox(
            label="💬 Nhập bình luận",
            placeholder="Ví dụ: Sản phẩm rất đẹp nhưng chất lượng hơi tệ...",
            lines=5
        )

        predict_button = gr.Button("🔍 Phân tích cảm xúc", variant="primary")

        gr.Markdown("## 📊 Kết quả")

        with gr.Row():
            with gr.Column():
                gr.Markdown("### 🔵 SVM")
                svm_result = gr.Textbox(label="Prediction", interactive=False)
                svm_confidence = gr.Textbox(label="Confidence", interactive=False)

            with gr.Column():
                gr.Markdown("### 🟣 PhoBERT")
                phobert_result = gr.Textbox(label="Prediction", interactive=False)
                phobert_confidence = gr.Textbox(label="Confidence", interactive=False)

        predict_button.click(
            fn=analyze_single,
            inputs=[comment, mode_select],
            outputs=[svm_result, svm_confidence, phobert_result, phobert_confidence]
        )

    # ---------- TAB 2 ----------
    with gr.Tab("🛒 Phân tích hàng loạt (Shopee / file)"):

        gr.Markdown(
            "**Cách 1 – Từ link Shopee:** bấm *Đăng nhập Shopee* (làm một lần), "
            "đăng nhập trong cửa sổ trình duyệt hiện ra, sau đó dán link sản phẩm.\n\n"
            "**Cách 2 – Từ file hoặc dán thủ công:** dùng các khung bên dưới "
            "(ổn định hơn nếu Shopee chặn)."
        )

        login_btn = gr.Button("🔐 Đăng nhập Shopee")
        login_status = gr.Textbox(label="Trạng thái đăng nhập", interactive=False)
        login_btn.click(fn=do_login, inputs=None, outputs=login_status)

        url_in = gr.Textbox(
            label="🔗 Link sản phẩm Shopee",
            placeholder="https://shopee.vn/ten-san-pham-i.123456.7890123"
        )

        max_in = gr.Slider(
            10, 200, value=50, step=10,
            label="Số bình luận tối đa"
        )

        shopee_btn = gr.Button("🛒 Lấy bình luận & phân tích", variant="primary")

        shopee_summary = gr.Textbox(label="Tổng quan", lines=5, interactive=False)
        shopee_stats = gr.Dataframe(label="📊 Thống kê POSITIVE / NEGATIVE")
        shopee_table = gr.Dataframe(label="Chi tiết từng bình luận", wrap=True)

        shopee_btn.click(
            fn=analyze_shopee_link,
            inputs=[url_in, max_in, mode_select],
            outputs=[shopee_summary, shopee_stats, shopee_table]
        )

        with gr.Accordion("Tải file bình luận (.csv hoặc .txt, tối đa 500 dòng)", open=False):

            file_in = gr.File(
                label="File CSV (cột text/comment) hoặc TXT (mỗi dòng 1 bình luận)",
                file_types=[".csv", ".txt"]
            )
            file_btn = gr.Button("Phân tích file này")
            file_summary = gr.Textbox(label="Tổng quan", lines=5, interactive=False)
            file_stats = gr.Dataframe(label="📊 Thống kê POSITIVE / NEGATIVE")
            file_table = gr.Dataframe(label="Chi tiết", wrap=True)

            file_btn.click(
                fn=analyze_file,
                inputs=[file_in, mode_select],
                outputs=[file_summary, file_stats, file_table]
            )

        with gr.Accordion("Dán bình luận thủ công (mỗi dòng 1 bình luận)", open=False):

            paste_in = gr.Textbox(label="Danh sách bình luận", lines=8)
            paste_btn = gr.Button("Phân tích danh sách này")
            paste_summary = gr.Textbox(label="Tổng quan", lines=5, interactive=False)
            paste_stats = gr.Dataframe(label="📊 Thống kê POSITIVE / NEGATIVE")
            paste_table = gr.Dataframe(label="Chi tiết", wrap=True)

            paste_btn.click(
                fn=analyze_pasted,
                inputs=[paste_in, mode_select],
                outputs=[paste_summary, paste_stats, paste_table]
            )


# =========================
# RUN
# =========================

if __name__ == "__main__":
    demo.launch()
