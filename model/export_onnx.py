"""Export trained PyTorch model to ONNX format for C++ inference."""
import torch
from network import VisibilityNet


def export(model_path: str = "model/best_model.pt",
           output_path: str = "model/visibility.onnx"):
    model = VisibilityNet()
    model.load_state_dict(torch.load(model_path, weights_only=True))
    model.eval()

    dummy = torch.randn(1, 5)
    torch.onnx.export(
        model, dummy, output_path,
        input_names=["weather_features"],
        output_names=["visibility_probs"],
        dynamic_axes={"weather_features": {0: "batch"}, "visibility_probs": {0: "batch"}},
    )
    print(f"Exported ONNX model -> {output_path}")


if __name__ == "__main__":
    export()
