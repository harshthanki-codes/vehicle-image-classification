import os

def count_images(folder):
    total = 0
    for root, _, files in os.walk(folder):
        total += len([f for f in files if f.lower().endswith(
            ('.png', '.jpg', '.jpeg', '.bmp', '.webp')
        )])
    return total


train = count_images("data/cleaned/train")
val = count_images("data/cleaned/val")

print(f"Train Images: {train}")
print(f"Validation Images: {val}")
print(f"Total Images: {train + val}")