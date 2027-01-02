# WorldForge — Internship Project Report

**Project:** WorldForge: Action-Conditioned Generative World Model  
**Contributor:** Chetan Inaganti  
**Organization:** Infotact Solutions — Generative AI Internship  
**Reporting date:** 2 January 2027  
**Project repository:** https://github.com/Chetan-code-lrca/world-forge

## Abstract

WorldForge explores an action-conditioned generative world model that predicts future visual observations from recent observations and control inputs. The implemented pipeline uses a pretrained Wan2.1 video VAE to encode video frames into spatial latents and a compact Diffusion Transformer (DiT) to predict a future latent conditioned on latent history and a 22-dimensional action representation.

The project established a selected VPT Minecraft Contractor data pipeline, latent indexing and normalization, a temporal sequence dataset, a configurable DiT training pipeline, checkpointed training metadata, deterministic single-step DDIM inference, and paired action-ablation evaluation. A new eight-epoch checkpoint (`dit-b1`) completed training with a best recorded validation loss of 0.105218.

The main behavioral limitation is that the teacher-forced action-ablation diagnostic did not demonstrate a convincing and consistent response to yaw-flipped actions. The required visible left-versus-right camera response and 30+ frame object-consistency checks have not been demonstrated. Therefore, the work should be presented as a tested data/model/inference foundation with an inconclusive controllability result, not as a completed interactive world simulator.

## 1. Problem and objective

A conventional video predictor estimates future frames from past frames. An action-conditioned world model additionally conditions predictions on the action taken by an agent. The intended use is an environment in which an agent can issue controls and observe imagined future states.

WorldForge's intended pipeline is:

1. Encode observed video frames into a compact latent representation.
2. Combine recent latent history with temporally aligned actions.
3. Predict a future latent using an action-conditioned diffusion model.
4. Decode the predicted latent to an image.
5. Repeat autoregressively and expose the system through an agent interface.

The internship review emphasized two behavioral checks: a left/right turn should cause the corresponding camera movement, and objects should remain reasonably consistent over 30 or more autoregressive frames.

## 2. Dataset and preprocessing

The primary dataset selected for this work is the OpenAI VPT Minecraft Contractor data, containing first-person gameplay observations paired with keyboard/mouse action annotations.

The selected working subset contains 22 composite episode IDs, partitioned at episode level:

| Split | Episodes |
|---|---:|
| Train | 18 |
| Validation | 2 |
| Test | 2 |
| Total | 22 |

The inspected sequence dataset contains 17,267 training samples and 2,432 validation samples. The split is fixed and test episodes are not used for training or validation.

Video frames are encoded using the pretrained `Wan-AI/Wan2.1-T2V-1.3B-Diffusers` VAE. The saved latent representation uses 16 channels with spatial dimensions 45×80. The training pipeline uses a history of four latent frames. Per-channel latent statistics and mouse-delta action normalization are fitted from the train split only and persisted in the checkpoint or local generated statistics.

The action representation is 22-dimensional. Camera pitch and yaw are represented in dimensions 0 and 1 respectively. The temporal convention pairs an action transition with the next latent target. Camera deltas are aggregated over the latent transition while binary controls are averaged according to the converter.

Raw dataset files, encoded latents, normalization-statistics files, and training outputs are kept local and excluded from Git.

## 3. Model and training design

The trainable model is an action-conditioned Diffusion Transformer. It receives:
- A sequence of historical latent frames.
- Historical actions associated with the context.
- The action for the target transition.
- A noisy target latent.
- A diffusion timestep.

The network predicts the Gaussian noise added to the target latent (epsilon prediction). The training objective is mean squared error between predicted and actual noise. The model checkpoint stores architecture configuration and normalization state needed for inference.

The selected `dit-b1` configuration is:

| Parameter | Value |
|---|---:|
| Latent channels | 16 |
| Action dimensions | 22 |
| History length | 4 |
| Patch size | 5 |
| Hidden/model dimension | 512 |
| Transformer depth | 4 |
| Attention heads | 8 |
| Time scale | 1000 |
| Diffusion steps | 1000 |
| Prediction type | epsilon |
| Learning rate | 1e-4 |
| Batch size | 2 |
| Epochs | 8 |
| History latent noise std | 0.01 |
| Random seed | 42 |

The eight-epoch training record is:

| Epoch | Training loss | Validation loss |
|---:|---:|---:|
| 1 | 0.179509 | 0.123138 |
| 2 | 0.127551 | 0.127224 |
| 3 | 0.120416 | 0.119908 |
| 4 | 0.122062 | 0.112306 |
| 5 | 0.118015 | 0.108374 |
| 6 | 0.114881 | 0.114580 |
| 7 | 0.117780 | 0.114709 |
| 8 | 0.116025 | 0.105218 |

The best validation loss was 0.105218 at epoch 8. This demonstrates completion of the configured training run and optimization of the recorded objective. It does not independently prove that generated images are realistic or actions are obeyed.

## 4. Inference and evaluation foundation

The repository includes deterministic, single-step DDIM latent sampling with checkpoint loading and input validation. Unit tests cover output shape, determinism for fixed initial noise, malformed shapes, non-finite inputs, and invalid step counts.

Paired action-ablation evaluation compares true actions with zeroed, shuffled, and yaw-flipped conditions under paired noise/timestep conditions. The `dit-b1` evaluation processed 2,432 validation samples and four conditions (9,728 model forwards). A strong-turn subset of 400 samples was selected using the 75th percentile of non-zero absolute target yaw (threshold 14.70000076).

For strong-turn samples, yaw-flipped minus true-action paired differences were:

| Noise bucket | Difference | Standard error | Difference / SE |
|---|---:|---:|---:|
| Low | +0.000242 | 0.000143 | 1.69 |
| Mid | +0.000013 | 0.000021 | 0.62 |
| High | +0.000004 | 0.000019 | 0.21 |

The effects are small and not consistent across noise buckets. The result does not demonstrate reliable action conditioning under this teacher-forced objective. It also does not prove that the model completely ignores actions.

## 5. Results against review requirements

| Requirement | Status | Evidence |
|---|---|---|
| VAE latent pipeline | Implemented | Selected episode encoding, latent indexing, normalization |
| Action-conditioned DiT | Implemented | Configurable architecture and training objective |
| Train a model on real data | Completed | Eight-epoch `dit-b1` checkpoint and history |
| DDIM inference | Implemented/tested | Single-step sampler and validation tests |
| Left vs right camera response | Not demonstrated | No qualifying visual result |
| 30+ frame object consistency | Not demonstrated | No completed autoregressive test |
| Ground-truth vs imagined comparison | Not completed | No generated rollout paired with reference |
| FPS and latency | Not measured | No final generation benchmark |
| Gym-style API | Not completed | Not part of current verified implementation |
| React/WebRTC playground | Not completed | Not part of current verified implementation |
| Final report/review material | Prepared in this documentation branch | This report and review pack |

## 6. Limitations

The principal limitation is behavioral controllability. A model can optimize the diffusion-noise prediction objective without learning a strong causal relationship between actions and predicted future states. The current ablation suggests weak sensitivity under the evaluated diagnostic.

The current evidence also does not validate long-horizon autoregressive behavior. Repeatedly feeding predictions back as history can accumulate errors and cause object drift, scene changes, or unstable outputs. A single-step sampler test cannot establish 30-frame consistency.

No generated-output image/video metric (PSNR, SSIM, LPIPS, FVD), FPS benchmark, or latency benchmark is claimed. Such metrics require a generated-output evaluation path and a documented measurement setup.

## 7. Future work, prioritized

1. Implement a controlled left/right visual comparison with fixed initial latent/noise and documented camera-motion measurement.
2. Implement a 30-step autoregressive rollout, save the generated sequence locally, and compare against the corresponding ground-truth sequence.
3. Add a reproducible generated-output evaluator, including frame metrics only where the pairing assumptions are valid.
4. Measure generation FPS, per-frame latency, and GPU memory with the exact hardware, sampler configuration, and timing procedure recorded.
5. Add a minimal Gym-style API around the validated model interface.
6. Add React/WebRTC only after a stable generation loop and action API are available.
7. Consider consistency distillation only after the baseline has meaningful visual/action behavior and can be evaluated reproducibly.

## 8. Conclusion

WorldForge has a working selected-data-to-latent pipeline, a configurable action-conditioned DiT training path, a trained real-data checkpoint, single-step DDIM inference, and automated paired action-ablation evaluation. These are substantive engineering foundations.

However, the current evaluation does not demonstrate reliable action conditioning, and the key behavioral acceptance checks—visible left/right camera response and 30+ frame object consistency—remain unverified. The project should be reviewed transparently as a foundational implementation with a documented negative/inconclusive controllability result and clearly scoped next steps.

## Reproducibility note

The full data, latent tensors, normalization files, checkpoints, and logs are local artifacts and are intentionally not stored in the repository. The evaluation record in [`docs/evaluation.md`](evaluation.md) preserves the recorded scalar metrics. Reproducing the experiment requires the same selected dataset manifest/splits, local latent/statistics files, checkpoint, software environment, and evaluator revision.
