"""Benchmark Python vs C++ inference latency."""
import time
import subprocess
import torch
import numpy as np
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "model"))
from network import VisibilityNet


def benchmark_python(model_path: str, n_samples: int = 10000) -> float:
    model = VisibilityNet()
    model.load_state_dict(torch.load(model_path, weights_only=True))
    model.eval()

    inputs = torch.randn(n_samples, 5)

    start = time.perf_counter()
    with torch.no_grad():
        for i in range(n_samples):
            model(inputs[i:i+1])
    elapsed = time.perf_counter() - start
    return elapsed / n_samples * 1000  # ms per inference


def benchmark_cpp(binary_path: str = "build/inference",
                  n_samples: int = 10000) -> float:
    if not Path(binary_path).exists():
        print(f"C++ binary not found at {binary_path}. Build first.")
        return -1.0

    start = time.perf_counter()
    for _ in range(min(n_samples, 100)):
        subprocess.run([binary_path], capture_output=True, check=True)
    elapsed = time.perf_counter() - start
    return elapsed / min(n_samples, 100) * 1000


def main():
    model_path = "model/best_model.pt"
    if not Path(model_path).exists():
        print("No trained model found. Run train.py first.")
        return

    n = 10000
    py_latency = benchmark_python(model_path, n)
    cpp_latency = benchmark_cpp()

    print(f"\n=== Inference Benchmark ({n} samples) ===")
    print(f"Python (PyTorch):  {py_latency:.3f} ms/inference")
    if cpp_latency > 0:
        print(f"C++ (native):      {cpp_latency:.3f} ms/inference")
        speedup = py_latency / cpp_latency
        print(f"Speedup:           {speedup:.1f}x")
    else:
        print("C++ benchmark skipped (binary not built)")


if __name__ == "__main__":
    main()
