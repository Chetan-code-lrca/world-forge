#!/usr/bin/env python3
"""Controlled overfit diagnostic for the action-conditioned DiT."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from worldforge.dit import ActionConditionedDiT
from worldforge.latent_normalization import LatentNormalizer
from worldforge.training import (
    ActionNormalizer,
    create_split_datasets,
    diffusion_loss,
    diffusion_model_timestep,
    load_split_episode_ids,
)

NOISE_STEPS = 1000
DIAGNOSTIC_INTERVAL = 250
DIAGNOSTIC_SEED = 20261224

BUCKETS = {
    "low": (0, 333),
    "mid": (334, 666),
    "high": (667, 999),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dimension", type=int, default=128)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--time-scale", type=float, default=1.0)
    parser.add_argument("--patch-size", type=int, default=5)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=200)
    return parser.parse_args()


def prepare_batch(
    raw: dict[str, torch.Tensor],
    device: torch.device,
    latent_normalizer: LatentNormalizer,
    action_normalizer: ActionNormalizer,
) -> dict[str, torch.Tensor]:
    batch = {
        key: value.to(device=device, dtype=torch.float32)
        for key, value in raw.items()
    }
    batch["history_latents"] = latent_normalizer.normalize(
        batch["history_latents"]
    )
    batch["target_latent"] = latent_normalizer.normalize(
        batch["target_latent"]
    )
    batch["history_actions"] = action_normalizer.normalize(
        batch["history_actions"]
    )
    batch["target_action"] = action_normalizer.normalize(
        batch["target_action"]
    )
    return batch


def build_diagnostic_batch(
    loader: DataLoader,
    device: torch.device,
    latent_normalizer: LatentNormalizer,
    action_normalizer: ActionNormalizer,
) -> dict[str, torch.Tensor]:
    """Create one fixed, normalized batch from the same 64 training samples."""
    batches = [
        prepare_batch(raw, device, latent_normalizer, action_normalizer)
        for raw in loader
    ]
    return {
        key: torch.cat([batch[key] for batch in batches], dim=0)
        for key in batches[0]
    }


def build_fixed_diagnostic_noise(
    batch: dict[str, torch.Tensor],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Create fixed, balanced timestep buckets and fixed Gaussian noise."""
    count = batch["target_latent"].shape[0]
    if count != 64:
        raise ValueError(f"Expected 64 diagnostic samples, got {count}")

    # 64 deterministic timesteps spanning the complete diffusion schedule.
    timesteps = torch.linspace(
        0, NOISE_STEPS - 1, count, device=device
    ).round().long()

    generator = torch.Generator(device=device)
    generator.manual_seed(DIAGNOSTIC_SEED)

    noise = torch.randn(
        batch["target_latent"].shape,
        device=device,
        dtype=batch["target_latent"].dtype,
        generator=generator,
    )
    return timesteps, noise


@torch.no_grad()
def print_noise_bucket_diagnostics(
    model: ActionConditionedDiT,
    batch: dict[str, torch.Tensor],
    timesteps: torch.Tensor,
    noise: torch.Tensor,
    step: int,
) -> dict[str, dict[str, float]]:
    """Evaluate fixed samples, timesteps and noise at a training checkpoint."""
    was_training = model.training
    model.eval()

    target = batch["target_latent"]
    betas = torch.linspace(
        1e-4, 0.02, NOISE_STEPS, device=target.device
    )
    alpha_bars = torch.cumprod(1.0 - betas, dim=0)
    alpha = alpha_bars[timesteps].view(-1, 1, 1, 1)

    noisy_target = (
        alpha.sqrt() * target
        + (1.0 - alpha).sqrt() * noise
    )

    # This is exactly the same normalization helper used by diffusion_loss.
    model_timesteps = diffusion_model_timestep(timesteps, NOISE_STEPS)

    prediction = model(
        noisy_target,
        model_timesteps,
        batch["history_latents"],
        batch["history_actions"],
        batch["target_action"],
    )

    model_losses = (
        prediction.float() - noise.float()
    ).square().flatten(1).mean(1)

    identity_losses = (
        noisy_target.float() - noise.float()
    ).square().flatten(1).mean(1)

    zero_losses = noise.float().square().flatten(1).mean(1)

    results: dict[str, dict[str, float]] = {}

    print(f"\nNOISE-BUCKET DIAGNOSTICS — step {step}")
    print(
        f"{'Bucket':<8} {'N':>3} {'Model':>12} "
        f"{'Identity x_t':>15} {'Zero':>12}"
    )

    for name, (lower, upper) in BUCKETS.items():
        mask = (timesteps >= lower) & (timesteps <= upper)
        count = int(mask.sum().item())

        if count == 0:
            raise RuntimeError(f"No diagnostic samples in {name} bucket")

        values = {
            "model": float(model_losses[mask].mean().item()),
            "identity": float(identity_losses[mask].mean().item()),
            "zero": float(zero_losses[mask].mean().item()),
        }
        results[name] = values

        print(
            f"{name:<8} {count:>3} "
            f"{values['model']:>12.6f} "
            f"{values['identity']:>15.6f} "
            f"{values['zero']:>12.6f}"
        )

    if was_training:
        model.train()

    return results


def main() -> None:
    args = parse_args()

    if not 1 <= args.max_steps <= 5000:
        raise ValueError("--max-steps must be between 1 and 5000")

    if not np.isfinite(args.time_scale) or args.time_scale <= 0:
        raise ValueError("--time-scale must be finite and positive")

    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    train_data, _ = create_split_datasets(
        "data/processed/vpt/manifest.json",
        "data/processed/vpt/splits.json",
        "data/processed/vpt/latents",
        history_length=4,
    )

    if len(train_data) < 64:
        raise RuntimeError("Training dataset contains fewer than 64 samples")

    loader = DataLoader(
        Subset(train_data, list(range(64))),
        batch_size=1,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )

    stats_path = Path("data/processed/vpt/latent_stats.json")
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    train_ids = set(
        load_split_episode_ids("data/processed/vpt/splits.json", "train")
    )

    if (
        stats.get("split") != "train"
        or set(stats.get("episode_ids", [])) != train_ids
    ):
        raise RuntimeError("Latent statistics do not match the training split")

    latent_normalizer = LatentNormalizer.from_state_dict(stats)
    action_normalizer = ActionNormalizer.fit(train_data)

    sample = train_data[0]
    channels = sample["target_latent"].shape[0]
    action_dim = sample["target_action"].numel()

    if latent_normalizer.mean.numel() != channels:
        raise RuntimeError("Latent statistics channel count mismatch")

    model = ActionConditionedDiT(
        latent_channels=channels,
        action_dim=action_dim,
        history_length=4,
        patch_size=args.patch_size,
        dimension=args.dimension,
        depth=args.depth,
        heads=args.heads,
        time_scale=args.time_scale,
    ).to(device)

    diagnostic_batch = build_diagnostic_batch(
        loader, device, latent_normalizer, action_normalizer
    )
    diagnostic_timesteps, diagnostic_noise = build_fixed_diagnostic_noise(
        diagnostic_batch, device
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    model.train()

    print("Fixed samples: 64")
    print("Batch size: 1")
    print("Learning rate: 1e-4")
    print(f"Architecture: {model.get_config()}")
    print(f"Noise steps: {NOISE_STEPS}")
    print(f"Maximum optimizer steps: {args.max_steps}")
    print(f"Diagnostic interval: {DIAGNOSTIC_INTERVAL}")
    print("Starting controlled overfit diagnostic...")

    print_noise_bucket_diagnostics(
        model,
        diagnostic_batch,
        diagnostic_timesteps,
        diagnostic_noise,
        step=0,
    )

    losses: list[float] = []
    step = 0
    epoch = 0

    while step < args.max_steps:
        epoch += 1
        epoch_start = time.perf_counter()

        for raw in loader:
            if step >= args.max_steps:
                break

            batch = prepare_batch(
                raw, device, latent_normalizer, action_normalizer
            )

            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=device.type == "cuda",
            ):
                loss = diffusion_loss(
                    model, batch, noise_steps=NOISE_STEPS
                )

            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"Non-finite loss at step {step + 1}: {loss.item()}"
                )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            value = float(loss.detach())
            losses.append(value)
            step += 1

            if step == 1 or step % 10 == 0:
                recent = float(np.mean(losses[-10:]))
                print(
                    f"step={step:04d} loss={value:.6f} "
                    f"recent_10_step_mean={recent:.6f}",
                    flush=True,
                )

            if step % DIAGNOSTIC_INTERVAL == 0:
                print_noise_bucket_diagnostics(
                    model,
                    diagnostic_batch,
                    diagnostic_timesteps,
                    diagnostic_noise,
                    step=step,
                )

        if device.type == "cuda":
            torch.cuda.synchronize()

        elapsed = time.perf_counter() - epoch_start
        print(
            f"epoch={epoch} steps_completed={step} "
            f"elapsed_seconds={elapsed:.2f}",
            flush=True,
        )

    first_mean = float(np.mean(losses[:10]))
    last_mean = float(np.mean(losses[-10:]))

    print("\nOVERFIT DIAGNOSTIC SUMMARY")
    print(f"First 10-step mean: {first_mean:.6f}")
    print(f"Last 10-step mean:  {last_mean:.6f}")
    print(f"Final loss:         {losses[-1]:.6f}")
    print(f"Minimum loss:       {min(losses):.6f}")
    print(f"Steps completed:    {step}")


if __name__ == "__main__":
    main()
