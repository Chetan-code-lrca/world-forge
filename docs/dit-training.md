# Action-Conditioned DiT Training

The trainer implements epsilon prediction for the existing `ActionConditionedDiT`.
It samples diffusion timesteps, adds Gaussian noise to the target latent using
a linear variance-preserving beta schedule, and minimizes MSE between predicted
and actual noise.

## Dataset selection

The trainer reads the episode-level manifest and `splits.json`. It never
reassigns episodes and never uses test episodes for training or validation.
Only episodes with existing latent metadata are loaded; unencoded episodes
remain in their original split and are skipped until encoded.

Both train and validation splits must contain at least one encoded episode.
With the current two latent episodes, verify that one belongs to train and one
to validation. If either split is missing an encoded episode, encode an episode
from that split; do not move an episode between splits.

## Action normalization

The trainer fits an `ActionNormalizer` using valid aggregated action
transitions from the training dataset only. It standardizes the two mouse
delta dimensions (indices 0 and 1) using the training mean and population
standard deviation. Keyboard/action dimensions (indices 2 onward) are left
unchanged.

The same fitted statistics are applied to historical and target actions in
both training and validation. Validation and test data are not used to fit the
normalizer. If a mouse dimension has zero variance in the training data, its
standard deviation is replaced with 1 to avoid division by zero.

The selected normalizer statistics are stored in `best.pt` under
`action_normalizer`. Inference code must restore these exact statistics from
the checkpoint and apply them to incoming actions; it must not fit a new
normalizer on inference data.

## Run

From the repository root with the project environment activated:

```bash
python scripts/train_dit.py --epochs 5 --batch-size 1 --workers 0
```

For a one-epoch bounded smoke run:

```bash
python scripts/train_dit.py --epochs 1 --batch-size 1 --max-train-batches 1
```

The compact default DiT is intended as an initial baseline for constrained
GPUs. Monitor GPU memory. Outputs are written to `outputs/dit/best.pt` and
`outputs/dit/history.json`; checkpoints must not be committed.

## Limitations

- Uses raw saved Gaussian-mean latents; no additional latent normalization.
- Implements training only. DDIM sampling, autoregressive rollout and
  consistency distillation are not implemented here.
- A smoke run verifies code execution, not model quality.
- Validation loss samples fresh noise and timesteps, so it is stochastic
  between evaluations. Do not interpret small epoch-to-epoch changes as
  definitive improvements; deterministic validation remains future work.
