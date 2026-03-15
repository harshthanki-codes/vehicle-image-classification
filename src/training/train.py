import os
import torch
import torch.nn as nn
from tqdm import tqdm

from src.models.classifier import VehicleClassifier
from src.data.dataset import create_dataloaders


OUTPUT_MODEL_PATH = "outputs/models/best_model.pth"
HISTORY_PATH = "outputs/metrics/training_history.pth"


def calculate_class_weights(dataset, device):
    from collections import Counter

    targets = dataset.targets
    counts = Counter(targets)

    total = sum(counts.values())
    weights = [total / counts[i] for i in range(len(counts))]

    return torch.tensor(weights, dtype=torch.float32).to(device)


def train():
    print(" TRAIN FUNCTION STARTED")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Using device: {device}")

    train_loader, val_loader, class_names = create_dataloaders(
        "data/cleaned/train",
        "data/cleaned/val",
        batch_size=16
    )

    num_classes = len(class_names)

    model = VehicleClassifier(num_classes=num_classes).to(device)

    class_weights = calculate_class_weights(train_loader.dataset, device)
    criterion = nn.CrossEntropyLoss(
    weight=class_weights,
    label_smoothing=0.1
)

    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=5e-5
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        patience=2,
        factor=0.3,
        verbose=True
    )

    epochs = 5 # I Can Put More numbers To train My Model For More Accuracy But I Have Limited Time So I Put Only 5
    best_val_acc = 0
    early_stop_counter = 0
    early_stop_patience = 5

    history = {
        "train_loss": [],
        "val_acc": []
    }

    os.makedirs("outputs/models", exist_ok=True)
    os.makedirs("outputs/metrics", exist_ok=True)

    # ================= Training Loop =================
    for epoch in range(epochs):

        model.train()
        running_loss = 0

        train_bar = tqdm(train_loader)

        for images, labels in train_bar:

            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            train_bar.set_description(
                f"Epoch {epoch+1}/{epochs} Loss {loss.item():.4f}"
            )

        avg_train_loss = running_loss / len(train_loader)

        # ---------------- Validation ----------------
        model.eval()
        correct = 0
        total = 0

        with torch.no_grad():

            for images, labels in val_loader:

                images, labels = images.to(device), labels.to(device)

                outputs = model(images)
                _, predicted = torch.max(outputs, 1)

                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        val_acc = correct / total

        scheduler.step(val_acc)

        history["train_loss"].append(avg_train_loss)
        history["val_acc"].append(val_acc)

        print(f"\nEpoch {epoch+1}")
        print(f"Train Loss: {avg_train_loss:.4f}")
        print(f"Validation Accuracy: {val_acc:.4f}")

        # ---------------- Save Best Model ----------------
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), OUTPUT_MODEL_PATH)
            early_stop_counter = 0
            print("[INFO] Best model saved!")

        else:
            early_stop_counter += 1

        # ---------------- Early Stopping ----------------
        if early_stop_counter >= early_stop_patience:
            print("[INFO] Early stopping triggered")
            break

    torch.save(history, HISTORY_PATH)
    print("[INFO] Training complete")


#  IMPORTANT EXECUTION ENTRY POINT
if __name__ == "__main__":
    train()