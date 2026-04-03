"""Tests for the visibility prediction model."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "model"))

import torch
import pytest
from network import VisibilityNet
from dataset import generate_synthetic_data, WeatherVisibilityDataset


def test_model_output_shape():
    model = VisibilityNet()
    x = torch.randn(8, 5)
    out = model(x)
    assert out.shape == (8, 5)


def test_model_probabilities():
    model = VisibilityNet()
    model.eval()
    x = torch.randn(4, 5)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)
    assert torch.allclose(probs.sum(dim=1), torch.ones(4), atol=1e-5)


def test_synthetic_data(tmp_path):
    path = tmp_path / "test_weather.csv"
    df = generate_synthetic_data(n_samples=500, output_path=str(path))
    assert len(df) == 500
    assert "category" in df.columns


def test_dataset_loading(tmp_path):
    path = tmp_path / "test_weather.csv"
    generate_synthetic_data(n_samples=100, output_path=str(path))
    dataset = WeatherVisibilityDataset(str(path))
    assert len(dataset) == 100
    x, y = dataset[0]
    assert x.shape == (5,)
    assert 0 <= y.item() <= 4
