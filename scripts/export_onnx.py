import torch
from src.models.classifier import VehicleClassifier


def export_onnx():

    # USE BEST MODEL (highest validation accuracy)
    model_path = "outputs/models/best_model.pth"
    onnx_path = "outputs/models/vehicle_classifier.onnx"

    device = torch.device("cpu")

    # Load model
    model = VehicleClassifier(num_classes=12)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # Dummy input (must match training input size)
    dummy_input = torch.randn(1, 3, 224, 224)

    # Export ONNX
    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        input_names=["input"],
        output_names=["output"],
        opset_version=11
    )

    print(f"[INFO] ONNX model exported -> {onnx_path}")


if __name__ == "__main__":
    export_onnx()