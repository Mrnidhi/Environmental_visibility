"""Training script for the visibility classifier."""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
import yaml
from pathlib import Path

from network import VisibilityNet
from dataset import WeatherVisibilityDataset, generate_synthetic_data


def train(config_path: str = "configs/training_config.yaml"):
    with open(config_path) as f:
        config = yaml.safe_load(f)

    data_path = Path("data/weather.csv")
    if not data_path.exists():
        print("Generating synthetic training data...")
        generate_synthetic_data(output_path=str(data_path))

    dataset = WeatherVisibilityDataset(str(data_path))
    val_size = int(len(dataset) * config["training"]["val_split"])
    train_size = len(dataset) - val_size
    train_set, val_set = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_set, batch_size=config["training"]["batch_size"],
                              shuffle=True)
    val_loader = DataLoader(val_set, batch_size=config["training"]["batch_size"])

    model = VisibilityNet(
        hidden_dims=config["model"]["hidden_dims"],
        dropout=config["model"]["dropout"],
        num_classes=config["model"]["num_classes"],
    )

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config["training"]["learning_rate"],
        weight_decay=config["training"]["weight_decay"],
    )

    best_val_acc = 0.0
    for epoch in range(config["training"]["epochs"]):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for X, y in train_loader:
            optimizer.zero_grad()
            logits = model(X)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * X.size(0)
            correct += (logits.argmax(1) == y).sum().item()
            total += X.size(0)

        train_acc = correct / total

        # Validation
        model.eval()
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for X, y in val_loader:
                logits = model(X)
                val_correct += (logits.argmax(1) == y).sum().item()
                val_total += X.size(0)

        val_acc = val_correct / val_total

        if (epoch + 1) % 5 == 0:
            print(f"Epoch {epoch+1}/{config['training']['epochs']} | "
                  f"Loss: {total_loss/total:.4f} | "
                  f"Train Acc: {train_acc:.3f} | Val Acc: {val_acc:.3f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), "model/best_model.pt")

    print(f"\nBest validation accuracy: {best_val_acc:.3f}")
    return model


if __name__ == "__main__":
    train()
