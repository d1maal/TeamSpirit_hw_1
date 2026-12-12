from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import confusion_matrix

from .data import settings, split, transform
from .model import device, load_model


folder = Path("reports/figures")


def save(fig, name):
    fig.savefig(folder / name, dpi=145, bbox_inches="tight")
    plt.close(fig)


def curves():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    runs = [("base", "B2 · исходная"), ("light", "B2 · мягкие аугментации"),
            ("resnet34", "ResNet-34 · AdamW"), ("b2_sgd", "B2 · SGD")]
    for name, label in runs:
        if not Path(f"reports/{name}_metrics.csv").exists():
            continue
        df = pd.read_csv(f"reports/{name}_metrics.csv")
        axes[0].plot(df.epoch, df.train_loss, label=label, marker=".")
        axes[1].plot(df.epoch, df.val_micro_f1, label=label, marker=".")
    for ax, title in zip(axes, ["Потери на обучении", "Micro-F1 на валидации"]):
        ax.set(title=title, xlabel="Эпоха", xticks=[1, 5, 10, 15, 20])
        ax.grid(alpha=0.2)
        ax.legend()
    fig.tight_layout()
    save(fig, "curves.png")


def confusion(y, pred, classes):
    counts = confusion_matrix(y, pred, labels=range(len(classes)))
    fig, ax = plt.subplots(figsize=(16, 15))
    ax.imshow(np.log1p(counts), cmap="Blues")
    ax.set_xticks(range(len(classes)), classes, rotation=90)
    ax.set_yticks(range(len(classes)), classes)
    ax.set(xlabel="Прогноз", ylabel="Метка", title="Ансамбль B2 · число изображений в каждой ячейке")
    for i, j in zip(*np.nonzero(counts)):
        color = "crimson" if i != j else ("white" if counts[i, j] > 25 else "black")
        ax.text(j, i, counts[i, j], ha="center", va="center", fontsize=8, color=color)
    save(fig, "confusion.png")


def grad_cam(model, x, target):
    features = model.features(x)
    scores = model.classifier(model.avgpool(features).flatten(1))
    gradients = torch.autograd.grad(scores[0, target], features)[0]
    weights = gradients.mean(dim=(2, 3), keepdim=True)
    cam = (weights * features).sum(1).relu()
    cam = torch.nn.functional.interpolate(cam[:, None], size=x.shape[-2:], mode="bilinear")
    return cam[0, 0].detach().cpu().numpy(), scores.softmax(1)[0, target].item()


def maps(indices, filename, data, ids, cfg, models, results, compare_classes=False):
    fig, axes = plt.subplots(len(indices), 3, squeeze=False, figsize=(10, 3.5 * len(indices)))
    for row, i in zip(axes, indices):
        path, target = data.samples[ids[i]]
        with Image.open(path) as image:
            image = image.convert("RGB")
        x = transform(cfg["size"])(image).unsqueeze(0).to(device)
        for ax in row:
            ax.imshow(image.resize((cfg["size"], cfg["size"])))
            ax.axis("off")
        row[0].set_title("Метка · " + data.classes[target], fontsize=10)
        base = results["base"][i].argmax()
        light = results["light"][i].argmax()
        if compare_classes:
            panels = [("base", base, "Прогноз · " + data.classes[base]),
                      ("base", target, "Метка · " + data.classes[target])]
        else:
            panels = [("base", target, "base → " + data.classes[base]),
                      ("light", target, "light → " + data.classes[light])]
        maps_row = [grad_cam(models[name], x, label) for name, label, _ in panels]
        peak = max(cam.max() for cam, _ in maps_row)
        for ax, panel, (cam, prob) in zip(row[1:], panels, maps_row):
            name, label, title = panel
            scale = peak if compare_classes else cam.max()
            layer = ax.imshow(cam / max(scale, 1e-8), cmap="inferno", alpha=0.5, vmin=0, vmax=1)
            caption = "P класса карты" if compare_classes else "P метки"
            ax.set_title(f"{title}\n{caption} = {prob:.3%}", fontsize=10)
        if compare_classes:
            fig.colorbar(layer, ax=row[2], fraction=0.045, pad=0.03, ticks=[0, 0.5, 1])
    fig.tight_layout()
    save(fig, filename)


def main():
    args, cfg = settings()
    folder.mkdir(exist_ok=True, parents=True)
    data, _, ids = split(args.data, cfg)
    results = np.load("validation.npz")
    y = results["labels"]
    assert np.array_equal(y, [data.targets[i] for i in ids])
    pred = results["ensemble"].argmax(1)
    base = results["base"].argmax(1)
    light = results["light"].argmax(1)
    curves()
    confusion(y, pred, data.classes)
    models = {name: load_model(args.weights, name)[0] for name in ["base", "light"]}
    fixed = np.flatnonzero((base != y) & (light == y) & (pred == y))
    correct = np.flatnonzero((base == y) & (light == y) & (pred == y))
    errors = np.flatnonzero(pred != y)
    maps(correct[:3], "correct.png", data, ids, cfg, models, results)
    maps(fixed[:4], "fixed.png", data, ids, cfg, models, results)
    examples = [i for i in [96, 488, 1122, 2610] if i in errors] or errors[:4]
    maps(examples, "errors.png", data, ids, cfg, models, results)
    maps(examples, "targets.png", data, ids, cfg, models, results, compare_classes=True)
    fig, axes = plt.subplots(6, 5, figsize=(14, 17))
    for ax in axes.flat:
        ax.axis("off")
    for ax, i in zip(axes.flat, errors):
        with Image.open(data.samples[ids[i]][0]) as image:
            ax.imshow(image.convert("RGB"))
        ax.set_title(f"{data.classes[y[i]]}\n→ {data.classes[pred[i]]}", fontsize=9)
    fig.tight_layout()
    save(fig, "all_errors.jpg")


if __name__ == "__main__":
    main()
