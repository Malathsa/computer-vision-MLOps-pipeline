from pathlib import Path
import json
from torchvision.datasets import CIFAR10

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
MANIFEST = ROOT / "data" / "manifest.json"

def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    train = CIFAR10(root=str(RAW_DIR), train=True, download=True)
    test = CIFAR10(root=str(RAW_DIR), train=False, download=True)
    manifest = {
        "dataset": "CIFAR-10",
        "train_images": len(train),
        "test_images": len(test),
        "classes": train.classes,
        "source": "torchvision.datasets.CIFAR10",
    }
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Prepared {len(train)} training and {len(test)} test images.")
    print(f"Manifest: {MANIFEST}")

if __name__ == "__main__":
    main()
