from __future__ import annotations

import pytest
import torch

from worldforge.dit import ActionConditionedDiT
from worldforge.inference import sample_next_latent
from worldforge.latent_normalization import LatentNormalizer
from worldforge.training import ActionNormalizer


@pytest.fixture
def inference_inputs():
    model = ActionConditionedDiT(
        latent_channels=2,
        action_dim=3,
        history_length=2,
        patch_size=2,
        dimension=16,
        depth=1,
        heads=4,
    ).eval()
    latent_normalizer = LatentNormalizer([0.0, 0.0], [1.0, 1.0])
    action_normalizer = ActionNormalizer([0.0, 0.0], [1.0, 1.0])
    history = torch.randn(1, 2, 2, 4, 4)
    history_actions = torch.randn(1, 1, 3)
    target_action = torch.randn(1, 3)
    return model, latent_normalizer, action_normalizer, history, history_actions, target_action


def _sample(inputs, **kwargs):
    model, latent_norm, action_norm, history, history_actions, target_action = inputs
    return sample_next_latent(
        model,
        latent_norm,
        action_norm,
        history,
        history_actions,
        target_action,
        noise_steps=8,
        sampling_steps=4,
        **kwargs,
    )


def test_ddim_sampler_returns_finite_latent_with_expected_shape(inference_inputs):
    output = _sample(inference_inputs, generator=torch.Generator().manual_seed(9))
    assert output.shape == (1, 2, 4, 4)
    assert torch.isfinite(output).all()


def test_ddim_sampler_is_deterministic_for_fixed_initial_noise(inference_inputs):
    initial_noise = torch.randn(1, 2, 4, 4, generator=torch.Generator().manual_seed(4))
    first = _sample(inference_inputs, initial_noise=initial_noise)
    second = _sample(inference_inputs, initial_noise=initial_noise)
    assert torch.equal(first, second)


def test_ddim_sampler_rejects_non_finite_inputs(inference_inputs):
    model, latent_norm, action_norm, history, history_actions, target_action = inference_inputs
    history[0, 0, 0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        sample_next_latent(
            model, latent_norm, action_norm, history, history_actions, target_action,
            noise_steps=8, sampling_steps=4,
        )


@pytest.mark.parametrize("field", ["history_actions", "target_action"])
def test_ddim_sampler_rejects_non_finite_actions(inference_inputs, field):
    model, latent_norm, action_norm, history, history_actions, target_action = inference_inputs
    actions = history_actions if field == "history_actions" else target_action
    actions.reshape(-1)[0] = float("inf")
    with pytest.raises(ValueError, match="finite"):
        sample_next_latent(
            model, latent_norm, action_norm, history, history_actions, target_action,
            noise_steps=8, sampling_steps=4,
        )


def test_ddim_sampler_rejects_non_finite_initial_noise(inference_inputs):
    initial_noise = torch.zeros(1, 2, 4, 4)
    initial_noise[0, 0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="initial_noise.*finite"):
        _sample(inference_inputs, initial_noise=initial_noise)


def test_ddim_sampler_rejects_initial_noise_shape_mismatch(inference_inputs):
    with pytest.raises(ValueError, match="initial_noise must have shape"):
        _sample(inference_inputs, initial_noise=torch.zeros(1, 2, 3, 4))


def test_ddim_sampler_rejects_history_action_shape_mismatch(inference_inputs):
    model, latent_norm, action_norm, history, _, target_action = inference_inputs
    with pytest.raises(ValueError, match="history_actions shape"):
        sample_next_latent(
            model, latent_norm, action_norm, history, torch.zeros(1, 2, 3), target_action,
            noise_steps=8, sampling_steps=4,
        )


@pytest.mark.parametrize(
    ("noise_steps", "sampling_steps"),
    [(1, 1), (8, 0), (8, 9)],
)
def test_ddim_sampler_rejects_invalid_step_counts(inference_inputs, noise_steps, sampling_steps):
    model, latent_norm, action_norm, history, history_actions, target_action = inference_inputs
    with pytest.raises(ValueError):
        sample_next_latent(
            model, latent_norm, action_norm, history, history_actions, target_action,
            noise_steps=noise_steps, sampling_steps=sampling_steps,
        )
