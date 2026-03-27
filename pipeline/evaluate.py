"""Evaluation pipeline generating per-run reports."""
import json
import torch
import numpy as np
from pathlib import Path
from datetime import datetime
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, classification_report

import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "model"))
from network import VisibilityNet
from dataset import WeatherVisibilityDataset, CATEGORIES


def evaluate(model_path: str = "model/best_model.pt",
             data_path: str = "data/weather.csv"):
    dataset = WeatherVisibilityDataset(data_path)
    loader = DataLoader(dataset, batch_size=256)

    model = VisibilityNet()
    model.load_state_dict(torch.load(model_path, weights_only=True))
    model.eval()

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for X, y in loader:
            preds = model(X).argmax(1)
            all_preds.extend(preds.numpy())
            all_labels.extend(y.numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    accuracy = (all_preds == all_labels).mean()
    cm = confusion_matrix(all_labels, all_preds).tolist()
    report = classification_report(all_labels, all_preds,
                                   target_names=CATEGORIES, output_dict=True)

    result = {
        "timestamp": datetime.now().isoformat(),
        "model_path": model_path,
        "dataset_size": len(dataset),
        "accuracy": round(float(accuracy), 4),
        "confusion_matrix": cm,
        "per_category": {
            cat: {
                "precision": round(report[cat]["precision"], 4),
                "recall": round(report[cat]["recall"], 4),
                "f1": round(report[cat]["f1-score"], 4),
            }
            for cat in CATEGORIES
        },
    }

    report_path = Path("reports") / f"eval_{datetime.now():%Y%m%d_%H%M%S}.json"
    report_path.parent.mkdir(exist_ok=True)
    with open(report_path, "w") as f:
        json.dump(result, f, indent=2)

    print(f"Accuracy: {accuracy:.3f}")
    print(f"Report saved: {report_path}")
    return result


if __name__ == "__main__":
    evaluate()
