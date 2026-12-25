#!/usr/bin/env python3
"""Diagnostic: overfit the action-conditioned DiT on 64 fixed VPT samples."""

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
    load_split_episode_ids,
)


NOISE_STEPS = 1000
BUCKETS = {
    "low": (0, 333),
    "mid": (334, 666),
    "high": (667, 999),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dimension", type=int, default=128)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--patch-size", type=int, default=5)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=200)
    return parser.parse_args()


def print_noise_bucket_diagnostics(
    model: ActionConditionedDiT,
    loader: DataLoader,
    latent_normalizer: LatentNormalizer,
    action_normalizer: ActionNormalizer,
    device: torch.device,
) -> None:
    """Measure epsilon loss by timestep bucket and the x_t identity baseline."""
    model.eval()
    alpha_bars = torch.cumprod(
        1.0 - torch.linspace(1e-4, 0.02, NOISE_STEPS, device=device),
        dim=0,
    )

    totals = {
        name: {"model": 0.0, "identity": 0.0, "count": 0}
        for name in BUCKETS
    }

    generator = torch.Generator(device=device)
    generator.manual_seed(20261224)

    with torch.no_grad():
        for raw in loader:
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

            target = batch["target_latent"]
            count = target.shape[0]
            timesteps = torch.randint(
                0, NOISE_STEPS, (count,), device=device, generator=generator
            )
            noise = torch.randn(
                target.shape, device=device, dtype=target.dtype,
                generator=generator,
            )

            alpha = alpha_bars[timesteps].view(count, 1, 1, 1)
            noisy_target = alpha.sqrt() * target + (1.0 - alpha).sqrt() * noise

            prediction = model(
                noisy_target,
                timesteps,
                batch["history_latents"],
                batch["history_actions"],
                batch["target_action"],
            )

            model_losses = (prediction.float() - noise.float()).square().flatten(1).mean(1)
            identity_losses = (
                noisy_target.float() - noise.float()
            ).square().flatten(1).mean(1)

            for name, (lower, upper) in BUCKETS.items():
                mask = (timesteps >= lower) & (timesteps <= upper)
                n = int(mask.sum().item())
                if n:
                    totals[name]["model"] += float(model_losses[mask].sum().item())
                    totals[name]["identity"] += float(identity_losses[mask].sum().item())
                    totals[name]["count"] += n

    print("\nNOISE-BUCKET DIAGNOSTICS (epsilon prediction)")
    for name, values in totals.items():
        count = values["count"]
        if not count:
            print(f"{name}: no samples")
            continue
        print(f"{name}: model_loss={values['model'] / count:.6f} (n={count})")
        if name == "high":
            print(
                "high: identity_x_t_loss="
                f"{values['identity'] / count:.6f} (n={count})"
            )

    model.train()


def main() -> None:
    args = parse_args()

    if args.max_steps < 1:
        raise ValueError("--max-steps must be positive")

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
    if stats.get("split") != "train" or set(stats.get("episode_ids", [])) != train_ids:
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
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    model.train()

    print("Fixed samples: 64")
    print("Batch size: 1")
    print("Learning rate: 1e-4")
    print(f"Architecture: {model.get_config()}")
    print(f"Noise steps: {NOISE_STEPS}")
    print(f"Maximum optimizer steps: {args.max_steps}")
    print("Starting overfit diagnostic...")

    losses: list[float] = []
    step = 0
    epoch = 0

    while step < args.max_steps:
        epoch += 1
        epoch_start = time.perf_counter()

        for raw in loader:
            if step >= args.max_steps:
                break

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

            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=device.type == "cuda",
            ):
                loss = diffusion_loss(model, batch, noise_steps=NOISE_STEPS)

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
                    f"step={step:03d} loss={value:.6f} "
                    f"recent_10_step_mean={recent:.6f}",
                    flush=True,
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

    print_noise_bucket_diagnostics(
        model,
        loader,
        latent_normalizer,
        action_normalizer,
        device,
    )

    if last_mean < 1.0 and last_mean < first_mean:
        print("RESULT: PASS — loss is below 1.0 and decreasing.")
    else:
        print("RESULT: FAIL — stop and diagnose before real training.")


if __name__ == "__main__":
    main()
