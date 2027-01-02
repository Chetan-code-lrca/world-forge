from argparse import Namespace

import pytest

from scripts.evaluate_action_ablation import (
    make_timestep_buckets,
    resolve_diffusion_config,
    validate_diffusion_config,
)


VALID_CONFIG = {
    "noise_steps": 1000,
    "beta_start": 1e-4,
    "beta_end": 2e-2,
    "prediction_type": "epsilon",
}


def make_overrides(**kwargs):
    values = {
        "noise_steps": None,
        "beta_start": None,
        "beta_end": None,
        "prediction_type": None,
    }
    values.update(kwargs)
    return Namespace(**values)


def test_validate_diffusion_config_accepts_valid_config():
    result = validate_diffusion_config(VALID_CONFIG)

    assert result == VALID_CONFIG


@pytest.mark.parametrize(
    "config",
    [
        {},
        {**VALID_CONFIG, "noise_steps": 1},
        {**VALID_CONFIG, "noise_steps": True},
        {**VALID_CONFIG, "beta_start": 0.0},
        {**VALID_CONFIG, "beta_end": 1.0},
        {**VALID_CONFIG, "beta_start": 0.03},
        {**VALID_CONFIG, "prediction_type": "x0"},
    ],
)
def test_validate_diffusion_config_rejects_invalid_config(config):
    with pytest.raises(ValueError):
        validate_diffusion_config(config)


def test_stored_checkpoint_config_is_used():
    checkpoint = {"diffusion_config": VALID_CONFIG}

    config, legacy = resolve_diffusion_config(
        checkpoint,
        make_overrides(),
    )

    assert config == VALID_CONFIG
    assert legacy is False


def test_matching_cli_override_is_allowed():
    checkpoint = {"diffusion_config": VALID_CONFIG}

    config, legacy = resolve_diffusion_config(
        checkpoint,
        make_overrides(noise_steps=1000),
    )

    assert config == VALID_CONFIG
    assert legacy is False


def test_conflicting_cli_override_is_rejected():
    checkpoint = {"diffusion_config": VALID_CONFIG}

    with pytest.raises(ValueError, match="conflict"):
        resolve_diffusion_config(
            checkpoint,
            make_overrides(noise_steps=500),
        )


def test_legacy_checkpoint_requires_all_four_overrides():
    checkpoint = {"model": {}}

    with pytest.raises(ValueError, match="all four"):
        resolve_diffusion_config(
            checkpoint,
            make_overrides(noise_steps=1000),
        )


def test_legacy_checkpoint_accepts_all_explicit_overrides():
    checkpoint = {"model": {}}

    config, legacy = resolve_diffusion_config(
        checkpoint,
        make_overrides(**VALID_CONFIG),
    )

    assert config == VALID_CONFIG
    assert legacy is True


@pytest.mark.parametrize(
    ("noise_steps", "expected"),
    [
        (2, {"mid": (0, 0), "high": (1, 1)}),
        (3, {"low": (0, 0), "mid": (1, 1), "high": (2, 2)}),
        (8, {"low": (0, 1), "mid": (2, 4), "high": (5, 7)}),
        (1000, {"low": (0, 332), "mid": (333, 665), "high": (666, 999)}),
    ],
)
def test_make_timestep_buckets(noise_steps, expected):
    assert make_timestep_buckets(noise_steps) == expected


def test_make_timestep_buckets_rejects_invalid_steps():
    with pytest.raises(ValueError, match=">= 2"):
        make_timestep_buckets(1)
