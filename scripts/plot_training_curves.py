import torch
import matplotlib.pyplot as plt

history = torch.load("outputs/metrics/training_history.pth")

epochs = range(1, len(history["train_loss"]) + 1)

plt.figure(figsize=(10, 4))

# Loss
plt.subplot(1, 2, 1)
plt.plot(epochs, history["train_loss"])
plt.title("Training Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")

# Accuracy
plt.subplot(1, 2, 2)
plt.plot(epochs, history["val_acc"])
plt.title("Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")

plt.tight_layout()
plt.savefig("outputs/plots/training_curves.png")
plt.close()

print("[INFO] Training curves saved")