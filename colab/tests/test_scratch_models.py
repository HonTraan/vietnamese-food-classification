from pathlib import Path

import pytest
import torch
from torch import nn

from colab import models_zoo

SCRATCH = ["cnn_deep"]


def _source() -> str:
    from colab import scratch_models
    return Path(scratch_models.__file__).read_text(encoding="utf-8")


@pytest.mark.parametrize("arch,params", [("cnn_deep", 4_729_598)])
def test_param_count(arch, params):
    assert models_zoo.count_params(models_zoo.build(arch, 30, pretrained=False)) == params


@pytest.mark.parametrize("arch", SCRATCH)
def test_output_and_feature_shape(arch):
    model = models_zoo.build(arch, 30, pretrained=False).eval()
    x = torch.randn(2, 3, 224, 224)
    with torch.inference_mode():
        assert model(x).shape == (2, 30)
        assert model.features(x).shape == (2, 512, 14, 14)


@pytest.mark.parametrize("arch,rf", [("cnn", 38), ("cnn_deep", 140)])
def test_receptive_field(arch, rf):
    from colab.scratch_models import receptive_field
    assert receptive_field(models_zoo.build(arch, 30, pretrained=False)) == rf


def test_no_bn_uses_bias_and_no_batchnorm():
    model = models_zoo.build("cnn_deep", 30, pretrained=False, use_bn=False)
    assert not any(isinstance(m, nn.BatchNorm2d) for m in model.modules())
    convs = [m for m in model.modules() if isinstance(m, nn.Conv2d)]
    assert convs and all(m.bias is not None for m in convs)


def test_bn_convs_have_no_bias():
    model = models_zoo.build("cnn_deep", 30, pretrained=False)
    assert all(m.bias is None for m in model.modules() if isinstance(m, nn.Conv2d))


def test_gelu_replaces_relu():
    model = models_zoo.build("cnn_deep", 30, pretrained=False, activation="gelu")
    kinds = {type(m) for m in model.modules()}
    assert nn.GELU in kinds and nn.ReLU not in kinds


def test_bad_activation_raises():
    with pytest.raises(ValueError):
        models_zoo.build("cnn_deep", 30, pretrained=False, activation="tanh")


def test_flags_rejected_for_cnn_and_pretrained():
    with pytest.raises(ValueError):
        models_zoo.build("cnn", 30, pretrained=False, use_bn=False)
    with pytest.raises(ValueError):
        models_zoo.build("resnet50", 30, pretrained=False, activation="gelu")


def test_scratch_rejects_pretrained():
    with pytest.raises(ValueError):
        models_zoo.build("cnn_deep", 30, pretrained=True)
    with pytest.raises(ValueError):
        models_zoo.build("cnn_deep", 30, pretrained=False, freeze_backbone=True)


@pytest.mark.parametrize("arch", ["cnn_res", "cnn_light"])
def test_dropped_models_are_gone(arch):
    from colab import scratch_models
    assert arch not in models_zoo.ARCHS and arch not in models_zoo.SCRATCH_ARCHS
    assert not hasattr(scratch_models, "ResidualCNN") and not hasattr(scratch_models, "LightCNN")


def test_no_torchvision_import():
    assert "torchvision" not in _source()


def test_names_avoid_paper_models():
    source = _source().lower()
    assert "resnet" not in source and "mobilenet" not in source
