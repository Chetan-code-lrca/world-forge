#!/usr/bin/env python3
"""Teacher-forced, paired action ablation using WorldForge training loss."""

from __future__ import annotations

import math
from pathlib import Path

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

# The checkpoint does not store this value. 1000 is the train_dit.py default.
NOISE_STEPS = 1000

# The repository normalizes action dimensions 0 and 1 as mouse deltas.
# Dimension 1 is camera yaw (docs/action-schema.md).
YAW_ACTION_INDEX = 1

BASE_SEED = 20261224
STRONG_TURN_QUANTILE = 0.75

CONDITIONS = ("true", "zero", "shuffled", "yaw_flipped")
BUCKETS = {
    "low": (0, 333),
    "mid": (334, 666),
    "high": (667, 999),
}


def set_seed(seed: int) -> None:
    """Reset CPU and CUDA RNGs so diffusion_loss draws identical noise."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_timestep_for_seed(seed: int, device: torch.device) -> int:
    """Peek at the timestep diffusion_loss will draw, then reset the RNG."""
    set_seed(seed)
    timestep = torch.randint(
        0,
        NOISE_STEPS,
        (1,),
        device=device,
    )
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
    action_normalizer: ActionNormalizer,
    raw_sample: dict[str, torch.Tensor],
    condition_actions: dict[str, tuple[torch.Tensor, torch.Tensor]],
    sample_seed: int,
    device: torch.device,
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

    timestep = get_timestep_for_seed(sample_seed, device)
    losses: dict[str, float] = {}

    for condition in CONDITIONS:
        history_actions, target_action = condition_actions[condition]

        batch = {
            "history_latents": history_latents,
            "target_latent": target_latent,
            "history_actions": history_actions,
            "target_action": target_action,
        }

        # diffusion_loss itself draws timestep and noise. Resetting the RNG
        # before each condition makes both draws identical for this sample.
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
                    noise_steps=NOISE_STEPS,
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
        for bucket_name, (lower, upper) in BUCKETS.items():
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


def main() -> None:
    for path in (MANIFEST, SPLITS, LATENT_ROOT, CHECKPOINT_PATH):
        if not path.exists():
            raise FileNotFoundError(path)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=True,
    )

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
    print(
        f"Noise steps used here: {NOISE_STEPS} "
        "(train_dit.py default; original run value is not stored in checkpoint)"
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

    # Use the repository's own split constructor, not manual episode lists.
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

    # Donor actions are collected exclusively from loader outputs.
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

    # Define strong turns using the upper quartile of non-zero absolute
    # raw target mouse-yaw values in the validation loader.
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
        f"(75th percentile of non-zero validation target yaw)"
    )
    print(
        f"Strong-turn samples: {int(strong_turn_mask.sum()):,} "
        f"/ {sample_count:,}"
    )

    # Derange sample indices so every shuffled donor is another sample.
    donor_indices = make_derangement(sample_count, BASE_SEED + 1)

    # Prepare raw yaw-flipped actions BEFORE applying ActionNormalizer.
    flipped_history_raw = raw["history_actions"].clone()
    flipped_target_raw = raw["target_action"].clone()
    flipped_history_raw[..., YAW_ACTION_INDEX] *= -1.0
    flipped_target_raw[..., YAW_ACTION_INDEX] *= -1.0

    # Normalize the true, shuffled, and yaw-flipped actions with the
    # checkpoint's exact training ActionNormalizer.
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

    # "zero" means zero in normalized action space.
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
            for key in (
                "history_latents",
                "target_latent",
            )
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
            action_normalizer=action_normalizer,
            raw_sample=raw_sample,
            condition_actions=condition_actions,
            sample_seed=BASE_SEED + 10_000 + index,
            device=device,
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
    )

    print("\nUNVERIFIED / LIMITATIONS")
    print(
        "- The checkpoint does not record the original noise_steps; "
        "this run uses the CLI default of 1000."
    )
    print(
        "- The repository identifies action dimensions 0 and 1 as mouse "
        "deltas dimension 0 is pitch and dimension 1 is yaw per the action schema."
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
