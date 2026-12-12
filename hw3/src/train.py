import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch import nn

from .data import loader, settings, split
from .model import device, make_model, predict


def train_one_epoch(model, batches, optimizer, criterion, scaler):
    model.train()
    total = torch.zeros((), device=device)
    for x, y in batches:
        x = x.to(device, memory_format=torch.channels_last)
        y = y.to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", enabled=device.type == "cuda"):
            loss = criterion(model(x), y)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total += loss.detach() * len(y)
    return total.item() / len(batches.dataset)


def train(name, data, train_ids, val_ids, cfg, folder):
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    augmentation = "base" if name == "base" else "light"
    train_dl = loader([data.samples[i] for i in train_ids], cfg, augmentation)
    val_rows = [data.samples[i] for i in val_ids]
    val_dl = loader(val_rows, cfg)
    labels = [y for _, y in val_rows]

    model = make_model(pretrained=True, name=name)
    if name == "resnet34":
        backbone = [p for key, p in model.named_parameters() if not key.startswith("fc.")]
        head = model.fc.parameters()
    else:
        backbone = model.features.parameters()
        head = model.classifier.parameters()
    groups = [{"params": backbone, "lr": cfg["lr"]},
              {"params": head, "lr": cfg["head_lr"]}]
    if cfg.get("optimizer", "AdamW") == "SGD":
        optimizer = torch.optim.SGD(groups, momentum=cfg["momentum"], weight_decay=cfg["weight_decay"])
    else:
        optimizer = torch.optim.AdamW(groups, weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["epochs"])
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg["label_smoothing"])
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    best = -1
    history = []
    for epoch in range(1, cfg["epochs"] + 1):
        start = time.monotonic()
        loss = train_one_epoch(model, train_dl, optimizer, criterion, scaler)
        preds = predict(model, val_dl).argmax(1)
        score = f1_score(labels, preds, average="micro")
        row = dict(epoch=epoch, seconds=time.monotonic() - start, train_loss=loss,
                   val_micro_f1=score, lr=optimizer.param_groups[0]["lr"])
        history.append(row)
        print(name, row, flush=True)
        pd.DataFrame(history).to_csv(folder / f"{name}_metrics.csv", index=False)
        if score > best:
            best = score
            torch.save(dict(model=model.state_dict(), classes=data.classes,
                            val_idx=val_ids, seed=cfg["seed"], epochs=cfg["epochs"], **row),
                       folder / f"{name}.pt")
        scheduler.step()


if __name__ == "__main__":
    args, cfg = settings()
    data, train_ids, val_ids = split(args.data, cfg)
    folder = Path("runs") / time.strftime("%Y%m%d-%H%M%S")
    folder.mkdir(parents=True)
    print(folder)
    (folder / "config.json").write_text(args.config.read_text())
    for run in cfg["models"]:
        train(run["name"], data, train_ids, val_ids, cfg, folder)
