"""CNNs designed and trained from scratch by the group, written with torch.nn layers only.

M2 (DeepCNN): 5 stages with channels 32-64-128-256-512, each stage 2 × (conv 3×3 → BN → ReLU),
MaxPool 2×2 after stages 1–4 (224 → 14), then global average pool → Dropout(0.3) → Linear(512 → classes).
"""
from __future__ import annotations

from torch import nn

CHANNELS = (32, 64, 128, 256, 512)
ACTIVATIONS = {"relu": nn.ReLU, "gelu": nn.GELU}


def _act(name: str) -> nn.Module:
    if name not in ACTIVATIONS:
        raise ValueError(f"Unknown activation {name!r}; choose from {tuple(ACTIVATIONS)}")
    return ACTIVATIONS[name]()


def _norm(channels: int, use_bn: bool) -> nn.Module:
    return nn.BatchNorm2d(channels) if use_bn else nn.Identity()


def _conv3x3(c_in: int, c_out: int, use_bn: bool) -> list[nn.Module]:
    # BatchNorm right after the conv already has a shift, so the conv bias would be redundant
    return [nn.Conv2d(c_in, c_out, 3, padding=1, bias=not use_bn), _norm(c_out, use_bn)]


class ConvBNAct(nn.Sequential):
    def __init__(self, c_in: int, c_out: int, use_bn: bool = True, activation: str = "relu"):
        super().__init__(*_conv3x3(c_in, c_out, use_bn), _act(activation))


class _StagedCNN(nn.Module):
    def __init__(self, num_classes: int, stage, use_bn: bool, activation: str):
        super().__init__()
        _act(activation)  # fail fast on an unknown name
        layers, c_in = [], 3
        for index, c_out in enumerate(CHANNELS):
            layers.append(stage(c_in, c_out, use_bn, activation))
            if index < len(CHANNELS) - 1:
                layers.append(nn.MaxPool2d(2))
            c_in = c_out
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3),
                                        nn.Linear(CHANNELS[-1], num_classes))

    def forward(self, x):
        return self.classifier(self.features(x))


def _plain_stage(c_in, c_out, use_bn, activation):
    return nn.Sequential(ConvBNAct(c_in, c_out, use_bn, activation), ConvBNAct(c_out, c_out, use_bn, activation))


class DeepCNN(_StagedCNN):
    """M2: 5 stages × 2 conv 3×3."""

    def __init__(self, num_classes: int, use_bn: bool = True, activation: str = "relu"):
        super().__init__(num_classes, _plain_stage, use_bn, activation)


def receptive_field(model: nn.Module) -> int:
    """Receptive field (pixels) of the last feature map: r += (k - 1)·j, j *= stride."""
    r, j = 1, 1
    for module in model.modules():
        if not isinstance(module, (nn.Conv2d, nn.MaxPool2d)):
            continue
        k = module.kernel_size[0] if isinstance(module.kernel_size, tuple) else module.kernel_size
        s = module.stride[0] if isinstance(module.stride, tuple) else module.stride
        r += (k - 1) * j
        j *= s
    return r
