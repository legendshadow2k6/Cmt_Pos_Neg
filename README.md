# Phân loại cảm xúc bình luận tiếng Việt

So sánh hai hướng tiếp cận cho bài toán phân loại cảm xúc (tích cực/tiêu cực) trên bình luận tiếng Việt:
- TF-IDF + SVM (baseline cổ điển)
- PhoBERT (fine-tune transformer tiếng Việt)

## Cấu trúc
- `src/` — mã nguồn huấn luyện/đánh giá
- `app.py` — ứng dụng demo
- `data/` — dữ liệu
- `test/` — kiểm thử

## Kết quả
| Mô hình | Accuracy | F1 |
|---|---|---|
| TF-IDF + SVM | 79,38% | 78,28% |
| PhoBERT | 85,51% | 85,88% |

F1 tính theo lớp Positive trên tập test 2.720 mẫu cân bằng (1.360 tích cực / 1.360 tiêu cực).

## Lưu ý
File trọng số model đã huấn luyện (model.safetensors ~515MB) không đưa lên GitHub do giới hạn 100MB/file; liên hệ tác giả để nhận.
