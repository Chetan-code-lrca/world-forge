#!/usr/bin/env python3
"""Create reproducible, leakage-free episode-level VPT splits."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any


DEFAULT_MANIFEST = Path("data/processed/vpt/manifest.json")
DEFAULT_OUTPUT = Path("data/processed/vpt/splits.json")


def create_splits(
    episodes: list[dict[str, Any]],
    seed: int = 42,
    train_ratio: float = 0.8,
    validation_ratio: float = 0.1,
) -> dict[str, Any]:
    if not episodes:
        raise ValueError("Manifest contains no episodes")

    if not 0 < train_ratio < 1:
        raise ValueError("train_ratio must be between 0 and 1")

    if not 0 < validation_ratio < 1:
        raise ValueError("validation_ratio must be between 0 and 1")

    if train_ratio + validation_ratio >= 1:
        raise ValueError("Train and validation ratios must sum to less than 1")

    ids = [episode.get("id") for episode in episodes]

    if any(not isinstance(item, str) or not item for item in ids):
        raise ValueError("Every episode must have a non-empty composite ID")

    if len(ids) != len(set(ids)):
        raise ValueError("Manifest contains duplicate episode IDs")

    shuffled = list(episodes)
    random.Random(seed).shuffle(shuffled)

    total = len(shuffled)
    train_count = round(total * train_ratio)
    validation_count = round(total * validation_ratio)

    if total >= 3:
        train_count = max(1, train_count)
        validation_count = max(1, validation_count)

    test_count = total - train_count - validation_count

    if test_count < 1:
        raise ValueError("Split ratios must leave at least one test episode")

    assignments = {
        "train": shuffled[:train_count],
        "validation": shuffled[train_count:train_count + validation_count],
        "test": shuffled[train_count + validation_count:],
    }

    split_ids = {
        name: [episode["id"] for episode in assigned]
        for name, assigned in assignments.items()
    }

    flattened = [
        episode_id
        for assigned in split_ids.values()
        for episode_id in assigned
    ]

    if len(flattened) != len(set(flattened)):
        raise RuntimeError("Episode leakage detected between splits")

    if set(flattened) != set(ids):
        raise RuntimeError("Split assignments do not cover the manifest")

    return {
        "seed": seed,
        "strategy": "deterministic random episode-level split",
        "total_episodes": total,
        "counts": {
            name: len(assigned)
            for name, assigned in split_ids.items()
        },
        "splits": {
            name: [
                {
                    "id": episode["id"],
                    "group": episode["group"],
                    "chunk": episode["chunk"],
                    "episode": episode["episode"],
                }
                for episode in assigned
            ]
            for name, assigned in assignments.items()
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--validation-ratio", type=float, default=0.1)
    args = parser.parse_args()

    if not args.manifest.is_file():
        raise FileNotFoundError(args.manifest)

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or not isinstance(
        manifest.get("episodes"), list
    ):
        raise ValueError("Manifest must contain an episodes list")

    result = create_splits(
        manifest["episodes"],
        seed=args.seed,
        train_ratio=args.train_ratio,
        validation_ratio=args.validation_ratio,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")

    print(f"Splits saved: {args.output}")
    print(f"Total episodes: {result['total_episodes']}")
    print(f"Counts: {result['counts']}")
    print("Leakage check: PASS")


if __name__ == "__main__":
    main()
