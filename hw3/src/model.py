from pathlib import Path

import torch
from torch import nn
from torchvision.models import efficientnet_b2, EfficientNet_B2_Weights, resnet34, ResNet34_Weights


device = torch.device("cpu")
if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")


def make_model(pretrained=False, name="base"):
    if name == "resnet34":
        weights = ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        model = resnet34(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, 42)
        return model.to(device, memory_format=torch.channels_last)

    weights = EfficientNet_B2_Weights.IMAGENET1K_V1 if pretrained else None
    model = efficientnet_b2(weights=weights)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 42)
    return model.to(device, memory_format=torch.channels_last)


def load_model(folder, name):
    checkpoint = torch.load(Path(folder) / f"{name}.pt", map_location="cpu", weights_only=True)
    model = make_model(name=name)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, checkpoint


def logits(model, x, flip):
    scores = model(x).float()
    if flip:
        scores = (scores + model(x.flip(3)).float()) / 2
    return scores


@torch.inference_mode()
def predict(model, loader, flip=False):
    model.eval()
    batches = []
    for x, _ in loader:
        x = x.to(device, memory_format=torch.channels_last)
        with torch.autocast("cuda", enabled=device.type == "cuda"):
            scores = logits(model, x, flip)
        batches.append(scores.softmax(1).cpu())
    return torch.cat(batches).numpy()
