import os
import torch
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    average_precision_score
)
from sklearn.preprocessing import label_binarize

from src.models.classifier import VehicleClassifier
from src.data.dataset import create_dataloaders


def evaluate():

    device = torch.device("cpu")

    # ---------------- Paths ----------------
    model_path = "outputs/models/best_model.pth"
    metrics_dir = "outputs/metrics"
    plots_dir = "outputs/plots"

    os.makedirs(metrics_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)

    # ---------------- Load Data ----------------
    _, val_loader, class_names = create_dataloaders(
        "data/cleaned/train",
        "data/cleaned/val",
        batch_size=16
    )

    # ---------------- Load Model ----------------
    model = VehicleClassifier(num_classes=len(class_names))
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # ---------------- Storage ----------------
    y_true = []
    y_pred = []
    y_scores = []

    # ---------------- Evaluation Loop ----------------
    with torch.no_grad():
        for images, labels in tqdm(val_loader, desc="Evaluating"):

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            probs = torch.softmax(outputs, dim=1)
            preds = torch.argmax(probs, dim=1)

            y_true.extend(labels.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())
            y_scores.extend(probs.cpu().numpy())

    # Convert to numpy
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    y_scores = np.array(y_scores)

    # ---------------- Classification Report ----------------
    report = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        digits=4
    )

    with open(os.path.join(metrics_dir, "classification_report.txt"), "w") as f:
        f.write(report)

    print("\nClassification Report:\n")
    print(report)

    # ---------------- Confusion Matrix ----------------
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names
    )
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "confusion_matrix.png"))
    plt.close()

    print("[INFO] Confusion matrix saved")

    # ---------------- mAP Calculation ----------------
    y_true_bin = label_binarize(
        y_true,
        classes=list(range(len(class_names)))
    )

    ap_per_class = []

    for i, class_name in enumerate(class_names):
        ap = average_precision_score(
            y_true_bin[:, i],
            y_scores[:, i]
        )
        ap_per_class.append(ap)

    mAP = float(np.mean(ap_per_class))

    with open(os.path.join(metrics_dir, "map.txt"), "w") as f:
        f.write(f"mAP (classification): {mAP:.4f}\n")

    print(f"[INFO] mAP (classification): {mAP:.4f}")

    print("[INFO] Evaluation complete")


if __name__ == "__main__":
    evaluate()