#!/usr/bin/env python3
"""Teacher-forced, paired action ablation using WorldForge training loss."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from worldforge.dit import ActionConditionedDiT
from worldforge.latent_normalization import LatentNormalizer
from worldforge.training import (
    ActionNormalizer,
    create_split_datasets,
    diffusion_loss,
)


MANIFEST = Path("data/processed/vpt/manifest.json")
SPLITS = Path("data/processed/vpt/splits.json")
LATENT_ROOT = Path("data/processed/vpt/latents")
CHECKPOINT_PATH = Path("outputs/dit-a6-training/best.pt")

YAW_ACTION_INDEX = 1
BASE_SEED = 20261224
STRONG_TURN_QUANTILE = 0.75

CONDITIONS = ("true", "zero", "shuffled", "yaw_flipped")
DIFFUSION_KEYS = ("noise_steps", "beta_start", "beta_end", "prediction_type")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--noise-steps", type=int, default=None)
    parser.add_argument("--beta-start", type=float, default=None)
    parser.add_argument("--beta-end", type=float, default=None)
    parser.add_argument(
        "--prediction-type",
        choices=("epsilon", "v"),
        default=None,
    )
    return parser


def validate_diffusion_config(config: dict[str, Any]) -> dict[str, Any]:
    missing = [key for key in DIFFUSION_KEYS if key not in config]
    if missing:
        raise ValueError(
            "Incomplete diffusion configuration; missing: "
            + ", ".join(missing)
        )

    noise_steps = config["noise_steps"]
    beta_start = config["beta_start"]
    beta_end = config["beta_end"]
    prediction_type = config["prediction_type"]

    if isinstance(noise_steps, bool) or not isinstance(noise_steps, int):
        raise ValueError("noise_steps must be an integer")
    if noise_steps < 2:
        raise ValueError("noise_steps must be >= 2")
    if not isinstance(beta_start, (int, float)) or isinstance(beta_start, bool):
        raise ValueError("beta_start must be numeric")
    if not isinstance(beta_end, (int, float)) or isinstance(beta_end, bool):
        raise ValueError("beta_end must be numeric")
    if not 0.0 < beta_start < beta_end < 1.0:
        raise ValueError("Require 0 < beta_start < beta_end < 1")
    if prediction_type not in ("epsilon", "v"):
        raise ValueError("prediction_type must be 'epsilon' or 'v'")

    return {
        "noise_steps": noise_steps,
        "beta_start": float(beta_start),
        "beta_end": float(beta_end),
        "prediction_type": prediction_type,
    }


def resolve_diffusion_config(
    checkpoint: dict[str, Any],
    overrides: argparse.Namespace,
) -> tuple[dict[str, Any], bool]:
    """Resolve settings; legacy checkpoints require all four explicit values."""
    supplied = {
        "noise_steps": overrides.noise_steps,
        "beta_start": overrides.beta_start,
        "beta_end": overrides.beta_end,
        "prediction_type": overrides.prediction_type,
    }

    stored = checkpoint.get("diffusion_config")
    if stored is None:
        missing = [key for key, value in supplied.items() if value is None]
        if missing:
            raise ValueError(
                "Legacy checkpoint has no diffusion_config. Supply all four "
                "explicit options: --noise-steps, --beta-start, --beta-end, "
                "--prediction-type. Missing: " + ", ".join(missing)
            )
        return validate_diffusion_config(supplied), True

    resolved = validate_diffusion_config(stored)
    conflicts = [
        key
        for key, value in supplied.items()
        if value is not None and value != resolved[key]
    ]
    if conflicts:
        raise ValueError(
            "CLI overrides conflict with checkpoint diffusion_config: "
            + ", ".join(conflicts)
        )
    return resolved, False


def make_timestep_buckets(
    noise_steps: int,
) -> dict[str, tuple[int, int]]:
    """Split valid timestep indices into three balanced inclusive ranges."""
    if noise_steps < 2:
        raise ValueError("noise_steps must be >= 2")

    boundaries = [
        (index * noise_steps) // 3
        for index in range(4)
    ]
    names = ("low", "mid", "high")
    buckets: dict[str, tuple[int, int]] = {}

    for index, name in enumerate(names):
        lower = boundaries[index]
        upper_exclusive = boundaries[index + 1]
        if lower < upper_exclusive:
            buckets[name] = (lower, upper_exclusive - 1)

    return buckets


def set_seed(seed: int) -> None:
    """Reset CPU and CUDA RNGs so diffusion_loss draws identical noise."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_timestep_for_seed(
    seed: int,
    device: torch.device,
    noise_steps: int,
) -> int:
    """Peek at the timestep diffusion_loss will draw, then reset the RNG."""
    set_seed(seed)
    timestep = torch.randint(0, noise_steps, (1,), device=device)
    return int(timestep.item())


def collect_validation_loader_outputs(
    loader: DataLoader,
) -> dict[str, torch.Tensor]:
    """Collect action and latent tensors only from DataLoader outputs."""
    keys = (
        "history_latents",
        "history_actions",
        "target_latent",
        "target_action",
    )
    collected: dict[str, list[torch.Tensor]] = {key: [] for key in keys}

    for batch in loader:
        for key in keys:
            collected[key].append(batch[key].cpu())

    if not collected["target_action"]:
        raise RuntimeError("Validation DataLoader produced no samples")

    return {
        key: torch.cat(values, dim=0)
        for key, values in collected.items()
    }


def make_derangement(size: int, seed: int) -> torch.Tensor:
    """Return a permutation with no sample donating actions to itself."""
    if size < 2:
        raise ValueError("At least two validation samples are required")

    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    identity = torch.arange(size)

    for _ in range(10_000):
        permutation = torch.randperm(size, generator=generator)
        if not torch.equal(permutation, identity) and not (
            permutation == identity
        ).any():
            return permutation

    raise RuntimeError("Could not construct a no-self-match permutation")


def normalize_actions(
    history_actions: torch.Tensor,
    target_action: torch.Tensor,
    normalizer: ActionNormalizer,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    history = history_actions.to(device=device, dtype=torch.float32)
    target = target_action.to(device=device, dtype=torch.float32)
    return normalizer.normalize(history), normalizer.normalize(target)


def evaluate_one_sample(
    model: ActionConditionedDiT,
    latent_normalizer: LatentNormalizer,
    raw_sample: dict[str, torch.Tensor],
    condition_actions: dict[str, tuple[torch.Tensor, torch.Tensor]],
    sample_seed: int,
    device: torch.device,
    diffusion_config: dict[str, Any],
) -> tuple[int, dict[str, float]]:
    """Evaluate all conditions with identical training-function noise/timestep."""
    history_latents = raw_sample["history_latents"].unsqueeze(0).to(
        device=device,
        dtype=torch.float32,
    )
    target_latent = raw_sample["target_latent"].unsqueeze(0).to(
        device=device,
        dtype=torch.float32,
    )

    # Match _run_epoch validation preprocessing: normalize latents, but do
    # not add history noise. History augmentation is training-only.
    history_latents = latent_normalizer.normalize(history_latents)
    target_latent = latent_normalizer.normalize(target_latent)

    timestep = get_timestep_for_seed(
        sample_seed,
        device,
        diffusion_config["noise_steps"],
    )
    losses: dict[str, float] = {}

    for condition in CONDITIONS:
        history_actions, target_action = condition_actions[condition]

        batch = {
            "history_latents": history_latents,
            "target_latent": target_latent,
            "history_actions": history_actions,
            "target_action": target_action,
        }

        # Resetting RNG makes timestep and noise identical for each condition.
        set_seed(sample_seed)

        with torch.no_grad():
            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=device.type == "cuda",
            ):
                loss = diffusion_loss(
                    model,
                    batch,
                    noise_steps=diffusion_config["noise_steps"],
                    beta_start=diffusion_config["beta_start"],
                    beta_end=diffusion_config["beta_end"],
                    prediction_type=diffusion_config["prediction_type"],
                )

        value = float(loss.float().item())
        if not math.isfinite(value):
            raise FloatingPointError(
                f"Non-finite loss: sample seed={sample_seed}, "
                f"condition={condition}"
            )
        losses[condition] = value

    return timestep, losses


def standard_error(values: np.ndarray) -> float:
    if values.size < 2:
        return float("nan")
    return float(values.std(ddof=1) / np.sqrt(values.size))


def print_results(
    timesteps: np.ndarray,
    losses: dict[str, np.ndarray],
    strong_turn_mask: np.ndarray,
    buckets: dict[str, tuple[int, int]],
) -> None:
    scopes = {
        "all_validation": np.ones(len(timesteps), dtype=bool),
        "strong_turn_only": strong_turn_mask,
    }

    print("\nPAIRED ACTION ABLATION")
    print(
        "Loss = training diffusion_loss; paired difference = "
        "condition loss minus true-action loss."
    )
    print(
        f"{'scope':<19} {'bucket':<6} {'condition':<12} "
        f"{'n':>6} {'mean_loss':>12} {'paired_diff':>13} "
        f"{'paired_SE':>12}"
    )
    print("-" * 88)

    for scope_name, scope_mask in scopes.items():
        for bucket_name, (lower, upper) in buckets.items():
            mask = (
                scope_mask
                & (timesteps >= lower)
                & (timesteps <= upper)
            )
            count = int(mask.sum())

            if count == 0:
                print(
                    f"{scope_name:<19} {bucket_name:<6} "
                    f"{'NO SAMPLES':<12} {0:>6}"
                )
                continue

            true_losses = losses["true"][mask]

            for condition in CONDITIONS:
                condition_losses = losses[condition][mask]
                paired = condition_losses - true_losses

                if condition == "true":
                    difference = 0.0
                    error = 0.0
                else:
                    difference = float(paired.mean())
                    error = standard_error(paired)

                print(
                    f"{scope_name:<19} {bucket_name:<6} "
                    f"{condition:<12} {count:>6} "
                    f"{condition_losses.mean():>12.6f} "
                    f"{difference:>13.6f} {error:>12.6f}"
                )


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)

    for path in (MANIFEST, SPLITS, LATENT_ROOT, CHECKPOINT_PATH):
        if not path.exists():
            raise FileNotFoundError(path)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=True,
    )
    diffusion_config, legacy_override = resolve_diffusion_config(
        checkpoint,
        args,
    )
    buckets = make_timestep_buckets(diffusion_config["noise_steps"])

    print("CHECKPOINT")
    print(f"Path: {CHECKPOINT_PATH}")
    print(f"Best epoch: {checkpoint.get('epoch', 'not recorded')}")
    print(f"Training loss: {checkpoint.get('train_loss', 'not recorded')}")
    print(
        "Validation loss: "
        f"{checkpoint.get('validation_loss', 'not recorded')}"
    )
    print(f"Model config: {checkpoint['model_config']}")
    print(f"Recorded history noise std: {checkpoint.get('history_noise_std')}")
    print(f"Resolved diffusion config: {diffusion_config}")
    if legacy_override:
        print(
            "WARNING: UNVERIFIED LEGACY OVERRIDE. The checkpoint does not "
            "record its original diffusion configuration."
        )

    print(
        f"Yaw action index: {YAW_ACTION_INDEX} "
        "(action[1] = camera yaw per action schema)"
    )

    model_config = checkpoint["model_config"]
    model = ActionConditionedDiT(**model_config)
    model.load_state_dict(checkpoint["model"], strict=True)

    action_normalizer = ActionNormalizer.from_state_dict(
        checkpoint["action_normalizer"]
    )
    latent_normalizer = LatentNormalizer.from_state_dict(
        checkpoint["latent_normalizer"]
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    train_data, validation_data = create_split_datasets(
        MANIFEST,
        SPLITS,
        LATENT_ROOT,
        history_length=model_config["history_length"],
        exclude_gui=True,
    )

    print("\nDATASETS")
    print(f"Training samples: {len(train_data):,}")
    print(f"Validation samples: {len(validation_data):,}")
    print(f"Evaluation device: {device}")

    validation_loader = DataLoader(
        validation_data,
        batch_size=1,
        shuffle=False,
        num_workers=0,
    )

    raw = collect_validation_loader_outputs(validation_loader)
    sample_count = raw["target_action"].shape[0]

    if sample_count != len(validation_data):
        raise RuntimeError(
            f"Loader returned {sample_count} samples, "
            f"dataset reports {len(validation_data)}"
        )

    action_dim = raw["target_action"].shape[-1]
    if action_dim != model_config["action_dim"]:
        raise ValueError(
            f"Action dimension mismatch: loader={action_dim}, "
            f"checkpoint={model_config['action_dim']}"
        )
    if not 0 <= YAW_ACTION_INDEX < action_dim:
        raise ValueError("YAW_ACTION_INDEX is outside the action vector")

    raw_target_yaw = raw["target_action"][:, YAW_ACTION_INDEX].abs()
    nonzero_yaw = raw_target_yaw[raw_target_yaw > 0]

    if nonzero_yaw.numel() == 0:
        raise RuntimeError(
            "No non-zero target yaw values; cannot define strong turns"
        )

    strong_threshold = float(
        torch.quantile(
            nonzero_yaw.float(),
            STRONG_TURN_QUANTILE,
        ).item()
    )
    strong_turn_mask = (
        (raw_target_yaw >= strong_threshold)
        & (raw_target_yaw > 0)
    ).numpy()

    print("\nSTRONG-TURN DEFINITION")
    print(
        f"Threshold: abs(raw target yaw) >= {strong_threshold:.8f} "
        "(75th percentile of non-zero validation target yaw)"
    )
    print(
        f"Strong-turn samples: {int(strong_turn_mask.sum()):,} "
        f"/ {sample_count:,}"
    )

    donor_indices = make_derangement(sample_count, BASE_SEED + 1)

    flipped_history_raw = raw["history_actions"].clone()
    flipped_target_raw = raw["target_action"].clone()
    flipped_history_raw[..., YAW_ACTION_INDEX] *= -1.0
    flipped_target_raw[..., YAW_ACTION_INDEX] *= -1.0

    true_history, true_target = normalize_actions(
        raw["history_actions"],
        raw["target_action"],
        action_normalizer,
        device,
    )
    shuffled_history, shuffled_target = normalize_actions(
        raw["history_actions"][donor_indices],
        raw["target_action"][donor_indices],
        action_normalizer,
        device,
    )
    flipped_history, flipped_target = normalize_actions(
        flipped_history_raw,
        flipped_target_raw,
        action_normalizer,
        device,
    )

    zero_history = torch.zeros_like(true_history)
    zero_target = torch.zeros_like(true_target)

    timestep_results = np.empty(sample_count, dtype=np.int64)
    loss_results = {
        condition: np.empty(sample_count, dtype=np.float64)
        for condition in CONDITIONS
    }

    print("\nRUNNING EVALUATION")
    print(
        f"Samples: {sample_count:,}; conditions: {len(CONDITIONS)}; "
        f"model forwards: {sample_count * len(CONDITIONS):,}"
    )
    print("No optimizer, sampler, retraining, or result-file writes.")

    for index in range(sample_count):
        raw_sample = {
            key: raw[key][index]
            for key in ("history_latents", "target_latent")
        }

        condition_actions = {
            "true": (
                true_history[index : index + 1],
                true_target[index : index + 1],
            ),
            "zero": (
                zero_history[index : index + 1],
                zero_target[index : index + 1],
            ),
            "shuffled": (
                shuffled_history[index : index + 1],
                shuffled_target[index : index + 1],
            ),
            "yaw_flipped": (
                flipped_history[index : index + 1],
                flipped_target[index : index + 1],
            ),
        }

        timestep, sample_losses = evaluate_one_sample(
            model=model,
            latent_normalizer=latent_normalizer,
            raw_sample=raw_sample,
            condition_actions=condition_actions,
            sample_seed=BASE_SEED + 10_000 + index,
            device=device,
            diffusion_config=diffusion_config,
        )

        timestep_results[index] = timestep
        for condition in CONDITIONS:
            loss_results[condition][index] = sample_losses[condition]

        if (index + 1) % 100 == 0 or index + 1 == sample_count:
            print(f"Processed {index + 1:,}/{sample_count:,}")

    print_results(
        timestep_results,
        loss_results,
        strong_turn_mask,
        buckets,
    )

    print("\nUNVERIFIED / LIMITATIONS")
    if legacy_override:
        print("- Diffusion settings were supplied manually, not verified from A6.")
    print(
        "- Action dimensions 0 and 1 are mouse deltas; dimension 0 is pitch "
        "and dimension 1 is yaw per the action schema."
    )
    print(
        "- This is teacher-forced one-step evaluation, not autoregressive "
        "rollout or a test of long-horizon consistency."
    )
    print(
        "- The evaluation uses the training diffusion_loss and model forward, "
        "but its per-sample calls are slower than the training batched loop."
    )
    print("- No checkpoint or evaluation-result files were written.")


if __name__ == "__main__":
    main()
