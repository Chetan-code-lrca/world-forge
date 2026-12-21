# Week 2 — VPT Data Scale-up Plan

## Objective

Expand the existing VPT training dataset for action-conditioned DiT training
while preserving episode-level separation and reproducibility.

## Verified starting point

- 22 VPT episodes are listed in the dataset manifest.
- The selected VAE is Wan2.1-T2V-1.3B.
- Two episodes currently have encoded latent metadata.
- Saved latents use raw Gaussian means with 16 channels and spatial dimensions
  45x80.
- The episode split is deterministic (seed 42): 18 train, 2 validation, 2 test.

These facts do not establish that the dataset is yet sufficient for model
training or evaluation.

## Work status

| Work item | Status |
|---|---|
| Repository metadata inventory and episode selection | Complete |
| Resumable download and manifest tooling | Implemented |
| Initial two-episode VAE baseline | Complete |
| VAE encoding benchmark (time/VRAM/storage) | Pending measured report |
| Deterministic episode-level split generator | Implemented and tested |
| Episode-level split integrity checks | Passed for 22 listed episodes |
| Encode all selected training/validation episodes | Pending |
| Action-conditioned DiT architecture | Implemented and unit-tested |
| Epsilon-prediction training loop and CLI | Implemented; local run pending |
| DDIM inference and autoregressive rollout | Pending |
| React/WebRTC integration and latency audit | Pending |

## Split and integrity rules

- Keep every episode entirely within one split.
- Never move an episode to another split merely because its latent is missing.
- The training entry point uses only episodes with latent metadata in their
  assigned train or validation split.
- The test split is not used during training or validation.
- Raw datasets and generated latent tensors/checkpoints stay out of Git.

## Approval and capacity gates

Before bulk encoding:
1. Review the exact episode list and repository file sizes.
2. Measure encoding wall-clock time and peak GPU memory.
3. Measure source video and latent storage per episode.
4. Estimate total runtime/storage and compare with available capacity.

## Training readiness

The training baseline is available via `scripts/train_dit.py` and documented
in [DiT training](dit-training.md). A real training run still requires at
least one encoded episode in both train and validation splits. With only two
latent episodes present, check their split membership before running.

No trained checkpoint, DDIM sampler, few-step inference result, or world-model
quality claim is currently established.

## Scope boundaries

The primary dataset remains VPT Minecraft Contractor data. Do not mix other
datasets or incompatible action spaces into this training pipeline. Pickup
and obstacle-avoidance behavior remain unverified stretch goals.
