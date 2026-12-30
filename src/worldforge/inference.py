"""Checkpoint loading and DDIM inference for WorldForge."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from worldforge.dit import ActionConditionedDiT
from worldforge.latent_normalization import LatentNormalizer
from worldforge.training import ActionNormalizer


def load_world_model(
    checkpoint_path: str | Path,
    device: str | torch.device | None = None,
) -> tuple[
    ActionConditionedDiT,
    LatentNormalizer,
    ActionNormalizer,
    dict[str, Any],
]:
    """Load a trained DiT checkpoint and its normalization statistics."""
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(path)

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True,
    )

    required = {
        "model",
        "model_config",
        "action_normalizer",
        "latent_normalizer",
    }
    missing = required - checkpoint.keys()
    if missing:
        raise ValueError(f"Checkpoint is missing keys: {sorted(missing)}")

    config = checkpoint["model_config"]
    model = ActionConditionedDiT(**config)
    model.load_state_dict(checkpoint["model"], strict=True)

    target_device = torch.device(
        device if device is not None
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    model.to(target_device)
    model.eval()

    latent_normalizer = LatentNormalizer.from_state_dict(
        checkpoint["latent_normalizer"]
    )
    action_normalizer = ActionNormalizer.from_state_dict(
        checkpoint["action_normalizer"]
    )

    return model, latent_normalizer, action_normalizer, checkpoint


@torch.inference_mode()
def sample_next_latent(
    model: ActionConditionedDiT,
    latent_normalizer: LatentNormalizer,
    action_normalizer: ActionNormalizer,
    history_latents: torch.Tensor,
    history_actions: torch.Tensor,
    target_action: torch.Tensor,
    *,
    noise_steps: int = 1000,
    sampling_steps: int = 50,
    initial_noise: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
    prediction_type: str = "epsilon",
) -> torch.Tensor:
    """Generate one next latent frame using deterministic DDIM.

    Inputs are raw, unnormalized tensors:
      history_latents: [B, history_length, C, H, W]
      history_actions: [B, history_length - 1, action_dim]
      target_action: [B, action_dim]

    Returns a denormalized latent tensor [B, C, H, W].
    """
    if prediction_type not in {"epsilon", "v"}:
        raise ValueError("prediction_type must be 'epsilon' or 'v'")
    if noise_steps < 2:
        raise ValueError("noise_steps must be >= 2")
    if not 1 <= sampling_steps <= noise_steps:
        raise ValueError("sampling_steps must be in [1, noise_steps]")

    if history_latents.ndim != 5:
        raise ValueError("history_latents must have shape [B,T,C,H,W]")
    if not torch.is_floating_point(history_latents):
        raise ValueError("history_latents must be floating-point")
    if not torch.is_floating_point(history_actions):
        raise ValueError("history_actions must be floating-point")
    if not torch.is_floating_point(target_action):
        raise ValueError("target_action must be floating-point")
    if not torch.isfinite(history_latents).all():
        raise ValueError("history_latents must contain only finite values")
    if not torch.isfinite(history_actions).all():
        raise ValueError("history_actions must contain only finite values")
    if not torch.isfinite(target_action).all():
        raise ValueError("target_action must contain only finite values")

    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype

    history_latents = history_latents.to(device=device, dtype=dtype)
    history_actions = history_actions.to(device=device, dtype=dtype)
    target_action = target_action.to(device=device, dtype=dtype)

    batch, history_length, channels, height, width = history_latents.shape

    if history_length != model.history_length:
        raise ValueError("History length does not match model configuration")
    if channels != model.latent_channels:
        raise ValueError("Latent channels do not match model configuration")
    if history_actions.shape != (
        batch, history_length - 1, model.action_dim
    ):
        raise ValueError("Invalid history_actions shape")
    if target_action.shape != (batch, model.action_dim):
        raise ValueError("Invalid target_action shape")
    if height % model.patch_size or width % model.patch_size:
        raise ValueError("Latent dimensions must be divisible by patch_size")

    normalized_history = latent_normalizer.normalize(history_latents)
    normalized_history_actions = action_normalizer.normalize(history_actions)
    normalized_target_action = action_normalizer.normalize(target_action)

    latent_shape = (batch, channels, height, width)
    if initial_noise is None:
        sample = torch.randn(
            latent_shape,
            device=device,
            dtype=dtype,
            generator=generator,
        )
    else:
        if tuple(initial_noise.shape) != latent_shape:
            raise ValueError(
                f"initial_noise must have shape {latent_shape}"
            )
        if not torch.is_floating_point(initial_noise):
            raise ValueError("initial_noise must be floating-point")
        if not torch.isfinite(initial_noise).all():
            raise ValueError("initial_noise must contain only finite values")
        sample = initial_noise.to(device=device, dtype=dtype)

    betas = torch.linspace(
        1e-4, 2e-2, noise_steps, device=device, dtype=torch.float32
    )
    alpha_bars = torch.cumprod(1.0 - betas, dim=0)

    timesteps = torch.linspace(
        noise_steps - 1,
        0,
        sampling_steps,
        device=device,
    ).round().long()

    for index, timestep in enumerate(timesteps):
        timestep_batch = torch.full(
            (batch,),
            timestep.item() / (noise_steps - 1),
            device=device,
            dtype=torch.float32,
        )

        model_prediction = model(
            sample,
            timestep_batch,
            normalized_history,
            normalized_history_actions,
            normalized_target_action,
        )

        alpha = alpha_bars[timestep].to(dtype=sample.dtype)
        if prediction_type == "epsilon":
            predicted_noise = model_prediction
        else:
            predicted_noise = (
                alpha.sqrt() * model_prediction
                + (1.0 - alpha).sqrt() * sample
            )

        predicted_clean = (
            sample - (1.0 - alpha).sqrt() * predicted_noise
        ) / alpha.sqrt()

        if index + 1 == len(timesteps):
            alpha_previous = torch.ones(
                (), device=device, dtype=sample.dtype
            )
        else:
            previous_timestep = timesteps[index + 1]
            alpha_previous = alpha_bars[previous_timestep].to(
                dtype=sample.dtype
            )

        # Deterministic DDIM update (eta=0).
        sample = (
            alpha_previous.sqrt() * predicted_clean
            + (1.0 - alpha_previous).clamp_min(0).sqrt()
            * predicted_noise
        )

    return latent_normalizer.denormalize(sample)
