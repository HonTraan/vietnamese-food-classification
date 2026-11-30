"""CNNs designed and trained from scratch by the group, written with torch.nn layers only.

Shared layout (M2–M4): 5 stages with channels 32-64-128-256-512, MaxPool 2×2 after stages 1–4 (224 → 14),
then global average pool → Dropout(0.3) → Linear(512 → classes). Each model changes one thing from the previous:
DeepCNN (2 conv 3×3 per stage) → ResidualCNN (same convs plus a skip per stage) → LightCNN (3×3 convs made
depthwise separable).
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


def _conv3x3(c_in: int, c_out: int, use_bn: bool, separable: bool) -> list[nn.Module]:
    """Conv 3×3 + norm. A separable conv is depthwise 3×3 → norm → act → pointwise 1×1 (the act is added by the caller)."""
    if separable and c_in > 3:
        return [nn.Conv2d(c_in, c_in, 3, padding=1, groups=c_in, bias=not use_bn), _norm(c_in, use_bn), None,
                nn.Conv2d(c_in, c_out, 1, bias=not use_bn), _norm(c_out, use_bn)]
    # BatchNorm right after the conv already has a shift, so the conv bias would be redundant
    return [nn.Conv2d(c_in, c_out, 3, padding=1, bias=not use_bn), _norm(c_out, use_bn)]


def _layers(specs: list[nn.Module | None], activation: str) -> list[nn.Module]:
    return [_act(activation) if module is None else module for module in specs]


class ConvBNAct(nn.Sequential):
    def __init__(self, c_in: int, c_out: int, use_bn: bool = True, activation: str = "relu"):
        super().__init__(*_layers(_conv3x3(c_in, c_out, use_bn, False) + [None], activation))


class ResidualBlock(nn.Module):
    """body = conv → norm → act → conv → norm; output = act(body(x) + skip(x))."""

    def __init__(self, c_in: int, c_out: int, use_bn: bool = True, activation: str = "relu", separable: bool = False):
        super().__init__()
        specs = _conv3x3(c_in, c_out, use_bn, separable) + [None] + _conv3x3(c_out, c_out, use_bn, separable)
        self.body = nn.Sequential(*_layers(specs, activation))
        self.skip = nn.Identity() if c_in == c_out else nn.Sequential(
            nn.Conv2d(c_in, c_out, 1, bias=not use_bn), _norm(c_out, use_bn))
        self.act = _act(activation)

    def forward(self, x):
        return self.act(self.body(x) + self.skip(x))


class DepthwiseSeparable(ResidualBlock):
    """Residual block whose 3×3 convs (except on the 3-channel input) are depthwise 3×3 + pointwise 1×1."""

    def __init__(self, c_in: int, c_out: int, use_bn: bool = True, activation: str = "relu"):
        super().__init__(c_in, c_out, use_bn, activation, separable=True)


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


class ResidualCNN(_StagedCNN):
    """M3: DeepCNN with a skip connection around each stage's two convs."""

    def __init__(self, num_classes: int, use_bn: bool = True, activation: str = "relu"):
        super().__init__(num_classes, ResidualBlock, use_bn, activation)


class LightCNN(_StagedCNN):
    """M4: ResidualCNN with depthwise separable 3×3 convs."""

    def __init__(self, num_classes: int, use_bn: bool = True, activation: str = "relu"):
        super().__init__(num_classes, DepthwiseSeparable, use_bn, activation)


def receptive_field(model: nn.Module) -> int:
    """Receptive field (pixels) of the last feature map, along the main path: r += (k - 1)·j, j *= stride."""
    r, j = 1, 1
    for name, module in model.named_modules():
        if "skip" in name.split(".") or not isinstance(module, (nn.Conv2d, nn.MaxPool2d)):
            continue
        k = module.kernel_size[0] if isinstance(module.kernel_size, tuple) else module.kernel_size
        s = module.stride[0] if isinstance(module.stride, tuple) else module.stride
        r += (k - 1) * j
        j *= s
    return r
