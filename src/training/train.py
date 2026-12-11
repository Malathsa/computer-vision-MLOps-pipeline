from __future__ import annotations
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, models, transforms

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "raw"
ARTIFACT_DIR = ROOT / "artifacts"
CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]
MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)

def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def build_model(num_classes: int = 10):
    # No pretrained weights are downloaded: the project remains reproducible
    # and avoids a hidden dependency on an external checkpoint.
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model

def evaluate(model, loader, criterion, device):
    model.eval()
    loss_sum, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            loss_sum += criterion(logits, labels).item() * labels.size(0)
            correct += (logits.argmax(1) == labels).sum().item()
            total += labels.size(0)
    return loss_sum / max(total, 1), correct / max(total, 1)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="params.yaml")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--max-train-samples", type=int, default=None)
    cli = parser.parse_args()

    import yaml
    config_path = ROOT / cli.config
    config = yaml.safe_load(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
    class Args:
        pass
    args = Args()
    args.epochs = cli.epochs if cli.epochs is not None else int(config.get("epochs", 2))
    args.batch_size = cli.batch_size if cli.batch_size is not None else int(config.get("batch_size", 64))
    args.learning_rate = cli.learning_rate if cli.learning_rate is not None else float(config.get("learning_rate", 0.001))
    args.seed = cli.seed if cli.seed is not None else int(config.get("seed", 42))
    args.max_train_samples = cli.max_train_samples if cli.max_train_samples is not None else int(config.get("max_train_samples", 12000))

    import mlflow

    seed_everything(args.seed)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_tf = transforms.Compose([
        transforms.Resize((96, 96)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((96, 96)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

    full_train = datasets.CIFAR10(str(DATA_DIR), train=True, download=True, transform=train_tf)
    # Deterministic subset keeps the first run practical on a laptop.
    n = min(args.max_train_samples, len(full_train))
    train_count = max(1, int(n * 0.8))
    val_count = n - train_count
    if val_count < 1:
        raise ValueError("max_train_samples must be at least 2 to create train and validation splits")
    train_ds, val_ds, _unused_ds = random_split(
        full_train, [train_count, val_count, len(full_train) - n],
        generator=torch.Generator().manual_seed(args.seed)
    )
    # Validation must not use random augmentation.
    val_base = datasets.CIFAR10(str(DATA_DIR), train=True, download=True, transform=eval_tf)
    val_ds.dataset = val_base
    test_ds = datasets.CIFAR10(str(DATA_DIR), train=False, download=True, transform=eval_tf)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = build_model().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    criterion = nn.CrossEntropyLoss()
    best_val = -1.0
    history = {}

    mlflow.set_tracking_uri((ROOT / "mlruns").as_uri())
    mlflow.set_experiment("VisionOps-CIFAR10")
    with mlflow.start_run() as run:
        mlflow.log_params({
            "architecture": "ResNet18", "epochs": args.epochs,
            "batch_size": args.batch_size, "learning_rate": args.learning_rate,
            "seed": args.seed, "train_samples": train_count, "validation_samples": val_count, "device": str(device),
            "image_size": "96x96",
        })
        for epoch in range(args.epochs):
            model.train()
            total_loss, total = 0.0, 0
            for images, labels in train_loader:
                images, labels = images.to(device), labels.to(device)
                optimizer.zero_grad(set_to_none=True)
                logits = model(images)
                loss = criterion(logits, labels)
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * labels.size(0)
                total += labels.size(0)

            train_loss = total_loss / max(total, 1)
            val_loss, val_acc = evaluate(model, val_loader, criterion, device)
            history[f"epoch_{epoch+1}"] = {
                "train_loss": train_loss, "val_loss": val_loss, "val_accuracy": val_acc
            }
            mlflow.log_metrics({
                "train_loss": train_loss, "val_loss": val_loss,
                "val_accuracy": val_acc
            }, step=epoch+1)
            print(f"Epoch {epoch+1}/{args.epochs} | train_loss={train_loss:.4f} "
                  f"| val_loss={val_loss:.4f} | val_acc={val_acc:.4f}")

            if val_acc > best_val:
                best_val = val_acc
                torch.save(model.state_dict(), ARTIFACT_DIR / "model.pth")

        # Evaluate the best checkpoint on held-out test data.
        model.load_state_dict(torch.load(ARTIFACT_DIR / "model.pth", map_location=device))
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)
        mlflow.log_metrics({"test_loss": test_loss, "test_accuracy": test_acc})
        mlflow.log_artifact(str(ARTIFACT_DIR / "model.pth"))

        # Baseline brightness is calculated from the raw training images and
        # later compared with incoming API images as a simple drift signal.
        reference_brightness = float(np.asarray(full_train.data, dtype=np.float32).mean() / 255.0)
        metadata = {
            "architecture": "resnet18",
            "classes": CLASSES,
            "image_size": 96,
            "mean": list(MEAN),
            "std": list(STD),
            "reference_brightness": reference_brightness,
            "best_validation_accuracy": best_val,
            "test_accuracy": test_acc,
            "mlflow_run_id": run.info.run_id,
        }
        (ARTIFACT_DIR / "model_metadata.json").write_text(
            json.dumps(metadata, indent=2), encoding="utf-8"
        )
        (ARTIFACT_DIR / "metrics.json").write_text(
            json.dumps({"best_validation_accuracy": best_val,
                        "test_accuracy": test_acc, "test_loss": test_loss,
                        "history": history}, indent=2), encoding="utf-8"
        )
        mlflow.log_artifact(str(ARTIFACT_DIR / "model_metadata.json"))
        mlflow.log_artifact(str(ARTIFACT_DIR / "metrics.json"))
        print(f"Test accuracy: {test_acc:.4f}")
        print(f"MLflow run: {run.info.run_id}")
        print(f"Saved checkpoint: {ARTIFACT_DIR / 'model.pth'}")

if __name__ == "__main__":
    main()
