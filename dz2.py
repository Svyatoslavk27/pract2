import torch
import torchvision.models as models
import torchvision.transforms as transforms
from torchvision.models import ResNet50_Weights, VGG16_Weights, GoogLeNet_Weights, EfficientNet_B0_Weights
from PIL import Image
import time

# =====================================================
# 1. ЗАВАНТАЖЕННЯ МОДЕЛЕЙ
# =====================================================

models_dict = {
    "ResNet50": models.resnet50(weights=ResNet50_Weights.IMAGENET1K_V1),
    "VGG16": models.vgg16(weights=VGG16_Weights.IMAGENET1K_V1),
    "GoogLeNet": models.googlenet(weights=GoogLeNet_Weights.IMAGENET1K_V1),
    "EfficientNet": models.efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
}

for m in models_dict.values():
    m.eval()

# =====================================================
# 2. ПЕРЕТВОРЕННЯ
# =====================================================

weights = ResNet50_Weights.IMAGENET1K_V1
categories = weights.meta["categories"]

transform = weights.transforms()

# =====================================================
# 3. ДАНІ (З ІСТИННИМИ КЛАСАМИ)
# =====================================================

images = [
    ("dog.jpg", "Labrador retriever"),
    ("car.jpg", "sports car"),
    ("bird.jpg", "jay"),
    ("plane.jpg", "airliner")
]

# =====================================================
# 4. ФУНКЦІЯ ПЕРЕДБАЧЕННЯ
# =====================================================

def predict(model, image_path):
    img = Image.open(image_path).convert('RGB')
    img = transform(img).unsqueeze(0)

    start = time.time()
    with torch.no_grad():
        outputs = model(img)
    end = time.time()

    probs = torch.nn.functional.softmax(outputs[0], dim=0)
    top_prob, top_class = torch.topk(probs, 1)

    class_name = categories[top_class.item()]

    return class_name, top_prob.item(), end - start

# =====================================================
# 5. ОЦІНКА
# =====================================================

results = {}

for model_name, model in models_dict.items():
    print(f"\n=== {model_name} ===")
    correct = 0
    total = len(images)
    times = []

    for img_path, true_label in images:
        pred_class, prob, t = predict(model, img_path)
        times.append(t)

        is_correct = true_label.lower() in pred_class.lower()
        if is_correct:
            correct += 1

        print(f"{img_path}:")
        print(f"  True: {true_label}")
        print(f"  Pred: {pred_class} ({prob:.4f})")
        print(f"  Time: {t:.4f}s")
        print(f"  Correct: {is_correct}")

    accuracy = correct / total
    avg_time = sum(times) / total

    results[model_name] = (accuracy, avg_time)

    print(f"\nAccuracy: {accuracy:.2f}")
    print(f"Avg inference time: {avg_time:.4f}s")

# =====================================================
# 6. ПІДСУМКОВЕ ПОРІВНЯННЯ
# =====================================================

print("\n=== FINAL COMPARISON ===")
for model_name, (acc, t) in results.items():
    print(f"{model_name}: Accuracy={acc:.2f}, Time={t:.4f}s")