"""Unit test for pipeline/config.py's load_config/_deep_merge scenario
merging: writes a small synthetic YAML with a top-level default section and
a nested `scenarios` block, and checks that selecting a scenario deep-merges
overrides onto the defaults (overridden keys replace, absent keys are kept,
nested dicts merge rather than fully replace)."""
from __future__ import annotations

import yaml

from pipeline.config import load_config

# Minimal top-level keys load_config requires to be present after merging
# (pipeline.config.REQUIRED_TOP): seed, experiment_name, data, encoder,
# model, train, eval.
BASE_CONFIG = {
    "seed": 42,
    "experiment_name": "base_experiment",
    "data": {"path": "/data/base", "batch_size": 8, "nested": {"a": 1, "b": 2}},
    "encoder": {"name": "esm2"},
    "model": {"hidden_dim": 128},
    "train": {"output_dir": "/tmp/out", "lr": 0.001},
    "eval": {"top_k": 10},
    "scenarios": {
        "test_scenario": {
            "experiment_name": "overridden_experiment",
            "data": {"batch_size": 32, "nested": {"b": 99}},
        }
    },
}


def test_load_config_merges_scenario_overrides(tmp_path):
    config_path = tmp_path / "phase1.yaml"
    with config_path.open("w") as f:
        yaml.safe_dump(BASE_CONFIG, f)

    cfg = load_config(config_path, scenario="test_scenario")

    # Top-level scalar overridden by the scenario.
    assert cfg["experiment_name"] == "overridden_experiment"
    # Nested dict: overridden key replaces, sibling key absent from the
    # override is kept from the base, and a key nested two levels deep
    # that the override doesn't mention is also kept.
    assert cfg["data"]["batch_size"] == 32
    assert cfg["data"]["path"] == "/data/base"
    assert cfg["data"]["nested"] == {"a": 1, "b": 99}
    # Sections untouched by the scenario pass through unchanged.
    assert cfg["encoder"] == {"name": "esm2"}
    assert cfg["model"] == {"hidden_dim": 128}
    assert cfg["train"] == {"output_dir": "/tmp/out", "lr": 0.001}
    assert cfg["eval"] == {"top_k": 10}
    # The scenarios key itself is dropped from the merged result.
    assert "scenarios" not in cfg


def test_load_config_old_style_file_ignores_scenario(tmp_path):
    old_style = {k: v for k, v in BASE_CONFIG.items() if k != "scenarios"}
    config_path = tmp_path / "base.yaml"
    with config_path.open("w") as f:
        yaml.safe_dump(old_style, f)

    # No `scenarios` key present: a scenario argument is ignored, not an error.
    cfg = load_config(config_path, scenario="test_scenario")
    assert cfg["experiment_name"] == "base_experiment"
    assert cfg["data"]["batch_size"] == 8


def test_load_config_missing_scenario_name_raises(tmp_path):
    config_path = tmp_path / "phase1.yaml"
    with config_path.open("w") as f:
        yaml.safe_dump(BASE_CONFIG, f)

    try:
        load_config(config_path, scenario="does_not_exist")
        assert False, "expected a ValueError for an unknown scenario name"
    except ValueError:
        pass
