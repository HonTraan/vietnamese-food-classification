"""Build the architectures compared on Colab with a fresh 30-class head."""
from __future__ import annotations

from torch import nn
from torchvision import models

ARCHS = ("cnn", "cnn_deep", "cnn_res", "cnn_light", "resnet50", "mobilenet_v3_large", "efficientnet_b0", "convnext_tiny")
SCRATCH_ARCHS = ("cnn", "cnn_deep", "cnn_res", "cnn_light")


def build(arch: str, num_classes: int, pretrained: bool = True, freeze_backbone: bool = False,
          use_bn: bool = True, activation: str = "relu") -> nn.Module:
    if arch not in ARCHS:
        raise ValueError(f"Unknown arch {arch!r}; choose from {ARCHS}")
    if arch in SCRATCH_ARCHS and (pretrained or freeze_backbone):
        raise ValueError(f"{arch} is trained from scratch; pretrained/freeze_backbone are not supported")
    if arch in ("cnn_deep", "cnn_res", "cnn_light"):
        from colab import scratch_models
        cls = {"cnn_deep": scratch_models.DeepCNN, "cnn_res": scratch_models.ResidualCNN,
               "cnn_light": scratch_models.LightCNN}[arch]
        return cls(num_classes, use_bn=use_bn, activation=activation)
    if not use_bn or activation != "relu":
        raise ValueError(f"use_bn/activation can only be changed for cnn_deep, cnn_res, cnn_light (got {arch})")
    if arch == "cnn":
        from src.cnn_baseline import CNNBaseline
        return CNNBaseline(num_classes)

    if arch == "resnet50":
        model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT if pretrained else None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif arch == "mobilenet_v3_large":
        model = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None)
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)
    elif arch == "efficientnet_b0":
        # Same head as src/train.build_model so checkpoints work with app.py.
        model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT if pretrained else None)
        model.classifier[1] = nn.Sequential(nn.Dropout(0.3), nn.Linear(model.classifier[1].in_features, num_classes))
    else:
        model = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None)
        model.classifier[2] = nn.Linear(model.classifier[2].in_features, num_classes)

    if freeze_backbone:
        head_ids = {id(p) for p in head(model, arch).parameters()}
        for parameter in model.parameters():
            parameter.requires_grad = id(parameter) in head_ids
    return model


def build_for_checkpoint(checkpoint: dict, num_classes: int) -> nn.Module:
    """Rebuild the architecture a run saved, including the ablation flags of self-built CNNs."""
    config = checkpoint.get("config", {})
    arch = checkpoint.get("arch", "efficientnet_b0")
    flags = {"use_bn": config.get("use_bn", True), "activation": config.get("activation", "relu")}
    return build(arch, num_classes, pretrained=False, **(flags if arch in SCRATCH_ARCHS else {}))


def head(model: nn.Module, arch: str) -> nn.Module:
    return model.fc if arch == "resnet50" else model.classifier


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
