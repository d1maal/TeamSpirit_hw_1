import numpy as np
from sklearn.metrics import f1_score

from .data import settings, split, loader
from .model import load_model, predict


def evaluate(labels, probs, name):
    pred = probs.argmax(1)
    score = f1_score(labels, pred, average="micro")
    print(name, round(score, 7), "errors", (labels != pred).sum(), flush=True)


def main():
    args, cfg = settings()
    data, _, ids = split(args.data, cfg)
    rows = [data.samples[i] for i in ids]
    val = loader(rows, cfg)
    labels = np.array([y for _, y in rows])
    predictions = {}
    selected = []
    for run in cfg["models"]:
        name = run["name"]
        model, checkpoint = load_model(args.weights, name)
        assert ids == checkpoint["val_idx"] and data.classes == checkpoint["classes"]
        for flip in [False, True]:
            key = name + ("_flip" if flip else "")
            probs = predict(model, val, flip)
            predictions[key] = probs
            evaluate(labels, probs, key)
            if flip == run["flip"]:
                selected.append(probs)
    ensemble = np.mean(selected, axis=0)
    if len(selected) > 1:
        evaluate(labels, ensemble, "ensemble")
    filename = "validation.npz" if args.config.stem == "final" else f"validation_{args.config.stem}.npz"
    np.savez(filename, labels=labels, ensemble=ensemble, **predictions)


if __name__ == "__main__":
    main()
