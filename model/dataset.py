"""Custom PyTorch dataset for weather visibility data."""
import torch
from torch.utils.data import Dataset
import pandas as pd
import numpy as np


CATEGORIES = ["Clear", "Haze", "Fog", "Heavy_Fog", "Whiteout"]
FEATURES = ["temperature", "humidity", "dewpoint_depression",
            "wind_speed", "pressure"]


class WeatherVisibilityDataset(Dataset):
    """Dataset loading weather CSV with meteorological features and labels."""

    def __init__(self, csv_path: str, transform=None):
        df = pd.read_csv(csv_path)
        self.features = torch.tensor(
            df[FEATURES].values, dtype=torch.float32
        )
        self.labels = torch.tensor(
            df["category"].map({c: i for i, c in enumerate(CATEGORIES)}).values,
            dtype=torch.long,
        )
        self.transform = transform

        # Normalize features
        self.mean = self.features.mean(dim=0)
        self.std = self.features.std(dim=0) + 1e-8
        self.features = (self.features - self.mean) / self.std

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        x = self.features[idx]
        y = self.labels[idx]
        if self.transform:
            x = self.transform(x)
        return x, y


def generate_synthetic_data(n_samples: int = 10000,
                            output_path: str = "data/weather.csv"):
    """Generate synthetic weather data for development and testing."""
    rng = np.random.default_rng(42)

    records = []
    for cat_idx, cat_name in enumerate(CATEGORIES):
        n = n_samples // len(CATEGORIES)
        base_humidity = 40 + cat_idx * 12
        base_dewpoint = 8 - cat_idx * 1.5

        records.append(pd.DataFrame({
            "temperature": rng.normal(20 - cat_idx * 2, 5, n),
            "humidity": rng.normal(base_humidity, 8, n),
            "dewpoint_depression": rng.normal(base_dewpoint, 2, n),
            "wind_speed": rng.normal(10, 4, n),
            "pressure": rng.normal(1013, 5, n),
            "category": cat_name,
        }))

    df = pd.concat(records, ignore_index=True).sample(frac=1, random_state=42)
    df.to_csv(output_path, index=False)
    print(f"Generated {len(df)} samples -> {output_path}")
    return df
