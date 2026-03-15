# scripts/verify_model.py

import argparse
import os
import shutil

import numpy as np
import cv2
import torch
import torch.nn.functional as F
from torchvision import transforms

import onnxruntime as rt


# -----------------------------
# Image Transform
# -----------------------------
def get_transforms(image_size):
    return transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize(image_size),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ])


# -----------------------------
# Main Verification Function
# -----------------------------
def main(model_path, classes_path, image_size):

    if model_path is None:
        model_path = "outputs/models/vehicle_classifier.onnx"

    if classes_path is None:
        classes_path = "classes.txt"

    print("\nLoading ONNX model...")
    sess = rt.InferenceSession(model_path)
    print("Model loaded successfully")

    input_name = sess.get_inputs()[0].name

    # Load class labels
    with open(classes_path, "r") as f:
        classes = [c.strip() for c in f.readlines()]

    transform = get_transforms(image_size)

    os.makedirs("runs/org", exist_ok=True)
    os.makedirs("runs/pred", exist_ok=True)

    verification_folder = "verification_images"

    print("\nRunning verification predictions...\n")

    for image_filename in os.listdir(verification_folder):

        if not image_filename.lower().endswith((".png", ".jpg", ".jpeg")):
            continue

        src_path = os.path.join(verification_folder, image_filename)
        org_path = os.path.join("runs/org", image_filename)

        shutil.copy(src_path, org_path)

        # Load image
        org_image = cv2.imread(org_path)
        rgb_image = cv2.cvtColor(org_image, cv2.COLOR_BGR2RGB)

        image_tensor = transform(rgb_image).unsqueeze(0)

        # ONNX inference
        logits = sess.run(None, {input_name: image_tensor.numpy()})[0][0]

        # Convert logits → probabilities
        probs = F.softmax(torch.tensor(logits), dim=0).numpy()

        pred_index = np.argmax(probs)
        pred_class = classes[pred_index]
        pred_conf = probs[pred_index]

        prediction_text = f"{pred_class} ({pred_conf:.2f})"
        print(prediction_text)

        # Draw prediction
        cv2.putText(
            org_image,
            prediction_text,
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2,
        )

        save_path = os.path.join("runs/pred", f"pred_{image_filename}")
        cv2.imwrite(save_path, org_image)

        print(f"Saved -> {save_path}\n")


# -----------------------------
# CLI
# -----------------------------
if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Verify ONNX model")

    parser.add_argument(
        "-m",
        "--model_path",
        default="outputs/models/vehicle_classifier.onnx",
        help="Path to ONNX model"
    )

    parser.add_argument(
        "-c",
        "--classes_path",
        default="classes.txt",
        help="Path to classes.txt"
    )

    parser.add_argument(
        "-s",
        "--image_size",
        default=224,
        type=int,
        help="Input image size"
    )

    args = parser.parse_args()

    main(
        args.model_path,
        args.classes_path,
        image_size=(args.image_size, args.image_size),
    )