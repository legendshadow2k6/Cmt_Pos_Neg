import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_NAME = "vinai/phobert-base"

print("=" * 50)
print("PHOBERT GPU TEST")
print("=" * 50)

print("PyTorch:", torch.__version__)
print("CUDA:", torch.cuda.is_available())
print("GPU:", torch.cuda.get_device_name(0))

print(
    "VRAM:",
    round(
        torch.cuda.get_device_properties(0).total_memory / 1024**3,
        2
    ),
    "GB"
)

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# Load model
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2
)

device = torch.device("cuda")
model.to(device)
model.eval()

print("\nModel loaded successfully!")

# Test sentences
texts = [
    "Sản phẩm rất tốt, tôi rất hài lòng.",
    "Sản phẩm quá tệ, tôi không thích chút nào."
]

inputs = tokenizer(
    texts,
    padding=True,
    truncation=True,
    max_length=128,
    return_tensors="pt"
)

inputs = {
    key: value.to(device)
    for key, value in inputs.items()
}

# Inference
with torch.no_grad():
    outputs = model(**inputs)

print("\nInference successful!")
print("Output shape:", outputs.logits.shape)

print("\nGPU memory:")
print(
    round(torch.cuda.memory_allocated() / 1024**2, 2),
    "MB"
)