"""Registry of the experiments (E* architectures, C1 local control, T* tuning, S* extra seeds,
M* self-built CNN ladder, A* ablations on the best M2–M4)."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Literal


@dataclass(frozen=True)
class RunConfig:
    run_id: str
    arch: str
    pretrained: bool = True
    freeze_backbone: bool = False
    augment: bool = True
    lr: float = 3e-4
    label_smoothing: float = 0.0
    epochs: int = 12
    batch_size: int = 32
    patience: int = 4
    seed: int = 42
    optimizer: str = "adamw"
    use_bn: bool = True
    activation: str = "relu"

    def to_dict(self) -> dict:
        return asdict(self)


def _exp(key: str, arch: str, **overrides) -> RunConfig:
    return RunConfig(run_id=f"{key}_{arch}", arch=arch, **overrides)


EXPERIMENTS: dict[str, RunConfig] = {
    "E1": _exp("E1", "cnn", pretrained=False, lr=1e-3, label_smoothing=0.05, epochs=15),
    "E2": _exp("E2", "resnet50"),
    "E3": _exp("E3", "mobilenet_v3_large"),
    "E4": _exp("E4", "efficientnet_b0"),
    "E5": _exp("E5", "convnext_tiny"),
}

PRIORITY = ["E1", "E4", "E2", "E3", "C1", "T1", "T3", "T2", "T4a", "T4b", "T5", "E5"]

# One recipe for the whole ladder, so two neighbouring models differ only in architecture.
SCRATCH_RECIPE = dict(pretrained=False, lr=1e-3, label_smoothing=0.05, epochs=30, patience=6)
SCRATCH: dict[str, RunConfig] = {
    "M1": _exp("M1", "cnn", **SCRATCH_RECIPE),
    "M2": _exp("M2", "cnn_deep", **SCRATCH_RECIPE),
    "M3": _exp("M3", "cnn_res", **SCRATCH_RECIPE),
    "M4": _exp("M4", "cnn_light", **SCRATCH_RECIPE),
}
# M1 plateaued under the shared 30-epoch budget; M1L re-runs it with a 60-epoch budget (early stopping still on)
# to show where it actually stops improving.
EXTENDED: dict[str, RunConfig] = {"M1L": replace(SCRATCH["M1"], run_id="M1L_cnn_e60", epochs=60)}
SCRATCH_ORDER = ["M1", "M1L", "M2", "M3", "M4", "A1", "A2", "A3"]


def tuning(base: RunConfig) -> dict[str, RunConfig]:
    arch = base.arch
    return {
        "T1": replace(base, run_id=f"T1_{arch}_frozen", freeze_backbone=True),
        "T2": replace(base, run_id=f"T2_{arch}_scratch", pretrained=False),
        "T3": replace(base, run_id=f"T3_{arch}_noaug", augment=False),
        "T4a": replace(base, run_id=f"T4a_{arch}_lr1e-3", lr=1e-3),
        "T4b": replace(base, run_id=f"T4b_{arch}_lr1e-4", lr=1e-4),
        "T5": replace(base, run_id=f"T5_{arch}_ls0.1", label_smoothing=0.1),
    }


def ablations(base: RunConfig) -> dict[str, RunConfig]:
    """One factor each on the best of M2–M4. SGD lr: linear scaling of 0.1 at batch 256 down to batch 32."""
    arch = base.arch
    return {
        "A1": replace(base, run_id=f"A1_{arch}_nobn", use_bn=False),
        "A2": replace(base, run_id=f"A2_{arch}_sgd", optimizer="sgd", lr=0.1 * base.batch_size / 256),
        "A3": replace(base, run_id=f"A3_{arch}_gelu", activation="gelu"),
    }


def control(base: RunConfig) -> dict[str, RunConfig]:
    """Base recipe re-run on the Mac (mps, fp32): T* run there are compared against it, not the T4 base."""
    return {"C1": replace(base, run_id=f"C1_{base.arch}_m4")}


def seed_runs(base: RunConfig, seeds: tuple[int, ...] = (123, 2024)) -> dict[str, RunConfig]:
    return {f"S{seed}": replace(base, run_id=f"S{seed}_{base.arch}", seed=seed) for seed in seeds}


def run_state(run_dir: Path) -> Literal["new", "resume", "done"]:
    run_dir = Path(run_dir)
    if (run_dir / "DONE").is_file():
        return "done"
    if (run_dir / "checkpoint_last.pt").is_file():
        return "resume"
    return "new"
