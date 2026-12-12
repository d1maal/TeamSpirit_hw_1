import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T
from torchvision.datasets import ImageFolder


def settings():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/final.json"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--weights", type=Path, default=Path("models"))
    args = parser.parse_args()
    return args, json.loads(args.config.read_text())


def transform(size, name=None):
    if name == "base":
        steps = [
            T.RandomResizedCrop(size, scale=(0.76, 1), ratio=(0.85, 1.18)),
            T.RandomHorizontalFlip(), T.RandomRotation(8),
            T.ColorJitter(0.15, 0.15, 0.12, 0.02)
        ]
    elif name == "light":
        steps = [
            T.Resize((size, size)), T.RandomCrop(size, padding=12, padding_mode="reflect"),
            T.RandomHorizontalFlip(), T.ColorJitter(brightness=0.1, contrast=0.1)
        ]
    else:
        steps = [T.Resize((size, size))]
    return T.Compose(steps + [
        T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])


class Images(Dataset):
    def __init__(self, rows, transform):
        self.rows = rows
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        path, label = self.rows[index]
        with Image.open(path) as image:
            return self.transform(image.convert("RGB")), label


def split(root, cfg):
    data = ImageFolder(root / "train/train")
    assert len(data) == 20933 and len(data.classes) == 42
    train, val = train_test_split(
        list(range(len(data))), test_size=cfg["validation_fraction"],
        stratify=data.targets, random_state=cfg["seed"]
    )
    return data, train, val


def loader(rows, cfg, name=None):
    dataset = Images(rows, transform(cfg["size"], name))
    workers = cfg.get("workers", 2) if torch.cuda.is_available() else 0
    return DataLoader(dataset, batch_size=cfg["batch"], shuffle=name is not None,
                      num_workers=workers, persistent_workers=workers > 0)


def test_data(root, cfg):
    sample = pd.read_csv(root / "sample_submission.csv", dtype={"Id": str})
    assert list(sample.columns) == ["Id", "Expected"]
    assert len(sample) == 991 and sample.Id.is_unique and sample.Id.notna().all()
    rows = [(root / "test/testset" / filename, i) for i, filename in enumerate(sample.Id)]
    return sample, loader(rows, cfg)
