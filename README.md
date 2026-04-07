# Geometric & Environmental Visibility System

A weather visibility classification system combining PyTorch model training with an optimized C++ inference engine. Predicts visibility conditions across 5 categories relevant to safe autonomous navigation.

## Architecture

```
┌──────────────────────────────────────────────────┐
│                 Training Pipeline                 │
│  ┌──────────┐   ┌───────────┐   ┌────────────┐  │
│  │ Weather  │──▶│  PyTorch  │──▶│   ONNX     │  │
│  │ Dataset  │   │  Training │   │   Export    │  │
│  └──────────┘   └───────────┘   └─────┬──────┘  │
└───────────────────────────────────────┼──────────┘
                                        │
                                        ▼
┌──────────────────────────────────────────────────┐
│               C++ Inference Engine                │
│  ┌──────────┐   ┌───────────┐   ┌────────────┐  │
│  │ Sensor   │──▶│  Forward  │──▶│ Visibility │  │
│  │ Input    │   │  Pass     │   │ Category   │  │
│  └──────────┘   └───────────┘   └────────────┘  │
└──────────────────────────────────────────────────┘
                                        │
                                        ▼
┌──────────────────────────────────────────────────┐
│              Evaluation Pipeline                  │
│  Accuracy · Confusion Matrix · Per-Run Reports   │
└──────────────────────────────────────────────────┘
```

## Visibility Categories

| Category | Typical Conditions |
|----------|-------------------|
| Clear | Visibility > 10 km |
| Haze | 4-10 km, light moisture |
| Fog | 1-4 km, high humidity |
| Heavy Fog | 200m-1 km, near-saturation |
| Whiteout | < 200m, dangerous |

## Setup

```bash
pip install -r requirements.txt
mkdir build && cd build && cmake .. && cmake --build .
```

## Train

```bash
cd model
python train.py
```

## Evaluate

```bash
python pipeline/evaluate.py
```

## C++ Inference

```bash
./build/inference [weights_path]
```

## Benchmark

```bash
python pipeline/benchmark.py
```

## Project Structure

```
├── src/                   C++ inference engine
│   ├── inference.h/cpp    Forward pass, softmax, ReLU
│   └── visibility_types.h Category enums and input struct
├── model/                 PyTorch training
│   ├── train.py           Full training loop
│   ├── network.py         MLP architecture
│   ├── dataset.py         Custom dataset + synthetic data
│   └── export_onnx.py     ONNX export for C++
├── pipeline/              Evaluation tools
│   ├── evaluate.py        Per-run JSON reports
│   └── benchmark.py       Python vs C++ latency
├── tests/                 Unit tests
└── configs/               Training hyperparameters
```
