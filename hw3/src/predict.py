import numpy as np
import pandas as pd

from .data import settings, test_data
from .model import load_model, predict


def main():
    args, cfg = settings()
    sample, test = test_data(args.data, cfg)
    predictions = []
    classes = None
    for run in cfg["models"]:
        model, checkpoint = load_model(args.weights, run["name"])
        if classes is None:
            classes = checkpoint["classes"]
        assert classes == checkpoint["classes"]
        predictions.append(predict(model, test, run["flip"]))

    probs = np.mean(predictions, axis=0)
    out = sample.copy()
    out["Expected"] = [classes[i] for i in probs.argmax(1)]
    filename = "submission.csv" if args.config.stem == "final" else f"submission_{args.config.stem}.csv"
    out.to_csv(filename, index=False)
    check = pd.read_csv(filename, dtype={"Id": str})
    assert check.Id.equals(sample.Id) and check.Expected.isin(classes).all()
    print(filename, len(check))


if __name__ == "__main__":
    main()
