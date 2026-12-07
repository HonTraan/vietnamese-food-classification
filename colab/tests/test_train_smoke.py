import csv
import json
from dataclasses import replace

import numpy as np
import pytest
from PIL import Image

from colab import train_arch
from colab.experiments import EXPERIMENTS


@pytest.fixture
def tiny_data(tmp_path):
    root = tmp_path / "repo"
    manifest = {"classes": ["A", "B"], "train": [], "validation": [], "test": []}
    rng = np.random.default_rng(0)
    for name in manifest["classes"]:
        folder = root / "data" / "raw" / name
        folder.mkdir(parents=True)
        for index in range(6):
            Image.fromarray(rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)).save(folder / f"{index}.jpg")
            split = ("train", "train", "validation", "validation", "test", "test")[index]
            manifest[split].append(f"data/raw/{name}/{index}.jpg")
    return root, manifest, tmp_path / "runs"


def _epochs(run_dir):
    with (run_dir / "history.csv").open() as file:
        return [int(row["epoch"]) for row in csv.DictReader(file)]


def test_train_cnn_creates_artifacts(tiny_data):
    root, manifest, runs = tiny_data
    cfg = replace(EXPERIMENTS["E1"], epochs=1, batch_size=2)
    run_dir = train_arch.train(cfg, runs, manifest, root, device="cpu")
    assert run_dir == runs / "E1_cnn"
    for name in ("DONE", "best.pt", "config.json", "metrics.json", "test_predictions.csv",
                 "learning_curves.png", "confusion_matrix.png"):
        assert (run_dir / name).is_file(), name
    assert not (run_dir / "checkpoint_last.pt").exists()
    metrics = json.loads((run_dir / "metrics.json").read_text())
    for key in ("test_accuracy", "macro_f1", "top3_accuracy", "params", "train_seconds",
                "best_val_accuracy", "cpu_ms_per_image"):
        assert key in metrics, key
    assert _epochs(run_dir) == [1]


def test_resume_continues_from_last_epoch(tiny_data, monkeypatch):
    root, manifest, runs = tiny_data
    cfg = replace(EXPERIMENTS["E1"], epochs=2, batch_size=2)

    def interrupt(epoch):
        if epoch == 1:
            raise KeyboardInterrupt

    monkeypatch.setattr(train_arch, "_after_epoch", interrupt)
    with pytest.raises(KeyboardInterrupt):
        train_arch.train(cfg, runs, manifest, root, device="cpu", max_batches=1)
    run_dir = runs / cfg.run_id
    assert (run_dir / "checkpoint_last.pt").is_file()
    assert not (run_dir / "DONE").exists()

    monkeypatch.setattr(train_arch, "_after_epoch", lambda epoch: None)
    train_arch.train(cfg, runs, manifest, root, device="cpu", max_batches=1)
    assert _epochs(run_dir) == [1, 2]
    assert (run_dir / "DONE").is_file()


def test_skip_when_done(tiny_data):
    root, manifest, runs = tiny_data
    cfg = replace(EXPERIMENTS["E1"], epochs=1, batch_size=2)
    run_dir = train_arch.train(cfg, runs, manifest, root, device="cpu", max_batches=1)
    before = (run_dir / "metrics.json").stat().st_mtime_ns
    train_arch.train(cfg, runs, manifest, root, device="cpu", max_batches=1)
    assert (run_dir / "metrics.json").stat().st_mtime_ns == before


def test_manifest_dataset_labels(tiny_data):
    root, manifest, _ = tiny_data
    from src.dataset import eval_transform
    dataset = train_arch.ManifestDataset(manifest["test"], manifest["classes"], root, eval_transform())
    labels = [dataset[i][1] for i in range(len(dataset))]
    assert labels == [0, 0, 1, 1]


def test_calibrate_run_writes_temperature(tiny_data):
    import torch
    from colab import analyze
    root, manifest, runs = tiny_data
    run_dir = train_arch.train(replace(EXPERIMENTS["E1"], epochs=1, batch_size=2), runs, manifest, root, device="cpu")
    report = analyze.calibrate_run(run_dir, manifest, root, "cpu")
    assert report["fitted_on"] == "validation" and report["temperature"] >= 0.05
    checkpoint = torch.load(run_dir / "best.pt", weights_only=True)
    assert {"model_state", "classes", "arch", "temperature"} <= set(checkpoint)
    assert analyze.misclassified_gallery(run_dir, root).is_file()


def test_config_and_metrics_record_device(tiny_data):
    root, manifest, runs = tiny_data
    cfg = replace(EXPERIMENTS["E1"], epochs=1, batch_size=2)
    run_dir = train_arch.train(cfg, runs, manifest, root, device="cpu")
    assert json.loads((run_dir / "config.json").read_text())["device"] == "cpu"
    assert json.loads((run_dir / "metrics.json").read_text())["device"] == "cpu"


def test_benchmark_returns_estimates(tiny_data):
    root, manifest, runs = tiny_data
    cfg = replace(EXPERIMENTS["E1"], batch_size=2)
    result = train_arch.benchmark(cfg, manifest, root, device="cpu", batches=4)
    assert result["device"] == "cpu"
    for key in ("seconds_per_batch", "est_epoch_minutes", "est_run_hours"):
        assert result[key] > 0, key
    assert not runs.exists()


def test_resume_refuses_other_device(tiny_data, monkeypatch):
    root, manifest, runs = tiny_data
    cfg = replace(EXPERIMENTS["E1"], epochs=2, batch_size=2)

    def interrupt(epoch):
        raise KeyboardInterrupt

    monkeypatch.setattr(train_arch, "_after_epoch", interrupt)
    with pytest.raises(KeyboardInterrupt):
        train_arch.train(cfg, runs, manifest, root, device="cpu", max_batches=1)
    config_path = runs / cfg.run_id / "config.json"
    config_path.write_text(json.dumps({**json.loads(config_path.read_text()), "device": "Tesla T4"}))
    monkeypatch.setattr(train_arch, "_after_epoch", lambda epoch: None)
    with pytest.raises(SystemExit, match="Tesla T4"):
        train_arch.train(cfg, runs, manifest, root, device="cpu", max_batches=1)
    assert not (runs / cfg.run_id / "DONE").exists()


def test_config_records_code_version_without_version_file(tiny_data):
    root, manifest, runs = tiny_data
    cfg = replace(EXPERIMENTS["E1"], epochs=1, batch_size=2)
    run_dir = train_arch.train(cfg, runs, manifest, root, device="cpu", max_batches=1)
    version = json.loads((run_dir / "config.json").read_text())["version"]
    assert version and "content_hash=" in version


def test_train_scratch_sgd_smoke(tiny_data):
    from colab.experiments import SCRATCH
    root, manifest, runs = tiny_data
    cfg = replace(SCRATCH["M2"], epochs=1, batch_size=2, optimizer="sgd", lr=0.0125)
    run_dir = train_arch.train(cfg, runs, manifest, root, device="cpu", max_batches=1)
    assert json.loads((run_dir / "config.json").read_text())["optimizer"] == "sgd"
    assert (run_dir / "DONE").is_file()


def test_optimizer_choice():
    import torch
    from colab.experiments import SCRATCH
    params = [torch.nn.Parameter(torch.zeros(1))]
    sgd = train_arch._optimizer(replace(SCRATCH["M2"], optimizer="sgd", lr=0.0125), params)
    assert isinstance(sgd, torch.optim.SGD) and sgd.defaults["momentum"] == 0.9 and sgd.defaults["weight_decay"] == 1e-4
    assert isinstance(train_arch._optimizer(SCRATCH["M2"], params), torch.optim.AdamW)
    with pytest.raises(ValueError):
        train_arch._optimizer(replace(SCRATCH["M2"], optimizer="rmsprop"), params)


def test_scratch_uses_plateau_scheduler(tiny_data):
    import torch
    from colab.experiments import SCRATCH
    root, manifest, runs = tiny_data
    run_dir = train_arch.train(replace(SCRATCH["M2"], epochs=1, batch_size=2), runs, manifest, root, device="cpu",
                               max_batches=1)
    assert (run_dir / "DONE").is_file()
    assert train_arch._scheduler(SCRATCH["M2"], torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=0.1)) \
        .__class__.__name__ == "ReduceLROnPlateau"


def test_flagged_checkpoint_rebuilds(tiny_data):
    import torch
    from colab import models_zoo
    from colab.experiments import SCRATCH
    root, manifest, runs = tiny_data
    cfg = replace(SCRATCH["M2"], run_id="M2_nobn", use_bn=False, epochs=1, batch_size=2)
    run_dir = train_arch.train(cfg, runs, manifest, root, device="cpu", max_batches=1)
    checkpoint = torch.load(run_dir / "best.pt", weights_only=True)
    models_zoo.build_for_checkpoint(checkpoint, 2).load_state_dict(checkpoint["model_state"])


def test_model_rejects_ablation_flags_for_pretrained_arch():
    from colab.experiments import RunConfig
    with pytest.raises(ValueError):
        train_arch._model(RunConfig(run_id="x", arch="resnet50", pretrained=False, use_bn=False), 30)
