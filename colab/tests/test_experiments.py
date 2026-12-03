from colab import experiments
from colab.experiments import EXPERIMENTS, control, run_state, seed_runs, tuning


def test_experiment_ids():
    assert list(EXPERIMENTS) == ["E1", "E2", "E3", "E4", "E5"]
    assert EXPERIMENTS["E1"].run_id == "E1_cnn"
    assert EXPERIMENTS["E4"].run_id == "E4_efficientnet_b0"
    cnn = EXPERIMENTS["E1"]
    assert (cnn.pretrained, cnn.lr, cnn.label_smoothing, cnn.epochs) == (False, 1e-3, 0.05, 15)
    assert EXPERIMENTS["E2"].lr == 3e-4 and EXPERIMENTS["E2"].epochs == 12


def test_tuning_differs_in_one_field():
    base = EXPERIMENTS["E4"]
    variants = tuning(base)
    expected = {
        "T1": ("freeze_backbone", True, "T1_efficientnet_b0_frozen"),
        "T2": ("pretrained", False, "T2_efficientnet_b0_scratch"),
        "T3": ("augment", False, "T3_efficientnet_b0_noaug"),
        "T4a": ("lr", 1e-3, "T4a_efficientnet_b0_lr1e-3"),
        "T4b": ("lr", 1e-4, "T4b_efficientnet_b0_lr1e-4"),
        "T5": ("label_smoothing", 0.1, "T5_efficientnet_b0_ls0.1"),
    }
    assert list(variants) == list(expected)
    base_fields = {k: v for k, v in base.to_dict().items() if k != "run_id"}
    for key, (field, value, run_id) in expected.items():
        fields = {k: v for k, v in variants[key].to_dict().items() if k != "run_id"}
        changed = {k for k in fields if fields[k] != base_fields[k]}
        assert changed == {field}, key
        assert fields[field] == value
        assert variants[key].run_id == run_id


def test_seed_runs():
    runs = seed_runs(EXPERIMENTS["E4"])
    assert list(runs) == ["S123", "S2024"]
    assert runs["S123"].seed == 123 and runs["S123"].run_id == "S123_efficientnet_b0"


def test_run_state(tmp_path):
    assert run_state(tmp_path / "missing") == "new"
    tmp_path.joinpath("checkpoint_last.pt").write_bytes(b"x")
    assert run_state(tmp_path) == "resume"
    tmp_path.joinpath("DONE").write_text("")
    assert run_state(tmp_path) == "done"


def test_priority_covers_registry():
    assert experiments.PRIORITY[:2] == ["E1", "E4"]
    assert set(experiments.PRIORITY) == set(EXPERIMENTS) | {"C1", "T1", "T2", "T3", "T4a", "T4b", "T5"}
    assert experiments.PRIORITY.index("C1") < experiments.PRIORITY.index("T1")


def test_control_differs_only_in_run_id():
    base = EXPERIMENTS["E2"]
    runs = control(base)
    assert list(runs) == ["C1"]
    assert runs["C1"].run_id == "C1_resnet50_m4"
    strip = lambda cfg: {k: v for k, v in cfg.to_dict().items() if k != "run_id"}
    assert strip(runs["C1"]) == strip(base)


def test_scratch_registry():
    from colab.experiments import SCRATCH
    assert list(SCRATCH) == ["M1", "M2", "M3", "M4"]
    assert [cfg.run_id for cfg in SCRATCH.values()] == ["M1_cnn", "M2_cnn_deep", "M3_cnn_res", "M4_cnn_light"]
    for cfg in SCRATCH.values():
        assert (cfg.pretrained, cfg.lr, cfg.label_smoothing, cfg.epochs, cfg.patience, cfg.optimizer) == \
            (False, 1e-3, 0.05, 30, 6, "adamw")
        assert (cfg.batch_size, cfg.augment, cfg.seed, cfg.use_bn, cfg.activation) == (32, True, 42, True, "relu")


def test_scratch_runs_differ_only_in_arch():
    from colab.experiments import SCRATCH
    strip = lambda cfg: {k: v for k, v in cfg.to_dict().items() if k not in ("run_id", "arch")}
    first = strip(SCRATCH["M1"])
    assert all(strip(cfg) == first for cfg in SCRATCH.values())


def test_ablations_differ_in_one_factor():
    from colab.experiments import SCRATCH, ablations
    base = SCRATCH["M3"]
    runs = ablations(base)
    expected = {"A1": ({"use_bn"}, "A1_cnn_res_nobn"), "A2": ({"optimizer", "lr"}, "A2_cnn_res_sgd"),
                "A3": ({"activation"}, "A3_cnn_res_gelu")}
    assert list(runs) == list(expected)
    base_fields = {k: v for k, v in base.to_dict().items() if k != "run_id"}
    for key, (fields, run_id) in expected.items():
        changed = {k for k, v in runs[key].to_dict().items() if k != "run_id" and v != base_fields[k]}
        assert changed == fields, key
        assert runs[key].run_id == run_id
    assert (runs["A1"].use_bn, runs["A2"].optimizer, runs["A2"].lr, runs["A3"].activation) == (False, "sgd", 0.0125, "gelu")


def test_old_config_loads():
    old = {k: v for k, v in EXPERIMENTS["E2"].to_dict().items() if k not in ("optimizer", "use_bn", "activation")}
    cfg = experiments.RunConfig(**old)
    assert (cfg.optimizer, cfg.use_bn, cfg.activation) == ("adamw", True, "relu")


def test_scratch_order():
    assert experiments.SCRATCH_ORDER == ["M1", "M1L", "M2", "M3", "M4", "A1", "A2", "A3"]


def test_m1_long_differs_only_in_epochs():
    from colab.experiments import EXTENDED, SCRATCH
    long = EXTENDED["M1L"]
    assert long.run_id == "M1L_cnn_e60" and long.epochs == 60
    strip = lambda cfg: {k: v for k, v in cfg.to_dict().items() if k not in ("run_id", "epochs")}
    assert strip(long) == strip(SCRATCH["M1"])
