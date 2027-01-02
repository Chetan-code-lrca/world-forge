# Evaluation Record — WorldForge

**Evaluation date:** 2027-01-02  
**Checkpoint:** `outputs/dit-b1/best.pt` (local artifact; not committed)  
**Dataset:** selected OpenAI VPT Minecraft Contractor subset  
**Evaluation type:** teacher-forced, paired action ablation on validation transitions

## 1. Scope and reproducibility context

This record documents the local `dit-b1` training run and the read-only action-ablation evaluation reported on 2027-01-02. The checkpoint, latent data, normalization statistics, and raw data remain local and must not be committed.

The selected dataset contains 22 episodes: 18 train, 2 validation, and 2 test. The inspected sequence datasets contain 17,267 training samples and 2,432 validation samples. The test split was not used for training or validation.

The model configuration recorded in the checkpoint was:

| Parameter | Value |
|---|---:|
| Latent channels | 16 |
| Action dimension | 22 |
| History length | 4 |
| Patch size | 5 |
| Model dimension | 512 |
| Transformer depth | 4 |
| Attention heads | 8 |
| Time scale | 1000 |
| Diffusion noise steps | 1000 |
| Prediction type | epsilon |
| Beta start | 0.0001 |
| Beta end | 0.02 |
| History noise standard deviation | 0.01 |

The selected camera-yaw action coordinate is dimension 1. Dimension 0 is camera pitch. The action vector has 22 dimensions.

## 2. Training result

The full `dit-b1` run completed eight epochs on the selected real-data train/validation splits.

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

Best validation loss: **0.105218** at epoch 8.  
Checkpoint path: `outputs/dit-b1/best.pt`.  
Training/validation sample counts: 17,267 / 2,432.

This establishes that the configured optimization run completed and produced a checkpoint with a lower recorded validation loss than its first epoch. It does not establish visual generation quality or action controllability.

## 3. Paired action-ablation evaluation

The evaluator ran on all 2,432 validation samples, with four action conditions: true, zeroed, shuffled, and yaw-flipped. The same paired noise/timestep conditions were used for comparisons. It evaluated 9,728 model forwards in total.

The strong-turn subset was defined using the 75th percentile of non-zero absolute target yaw: threshold **14.70000076**. It contained 400 validation samples.

### All validation samples

| Noise bucket | Condition | N | Mean loss | Paired difference vs true | Paired SE |
|---|---|---:|---:|---:|---:|
| Low | True | 804 | 0.297615 | 0 | 0 |
| Low | Zero | 804 | 0.297827 | +0.000211 | 0.000079 |
| Low | Shuffled | 804 | 0.298473 | +0.000858 | 0.000097 |
| Low | Yaw-flipped | 804 | 0.297650 | +0.000035 | 0.000025 |
| Mid | True | 829 | 0.023050 | 0 | 0 |
| Mid | Zero | 829 | 0.023234 | +0.000183 | 0.000016 |
| Mid | Shuffled | 829 | 0.023390 | +0.000340 | 0.000029 |
| Mid | Yaw-flipped | 829 | 0.023051 | +0.000001 | 0.000006 |
| High | True | 799 | 0.003838 | 0 | 0 |
| High | Zero | 799 | 0.003842 | +0.000004 | 0.000005 |
| High | Shuffled | 799 | 0.003866 | +0.000028 | 0.000007 |
| High | Yaw-flipped | 799 | 0.003836 | -0.000002 | 0.000004 |

### Strong-turn subset only

| Noise bucket | Condition | N | Mean loss | Paired difference vs true | Paired SE |
|---|---|---:|---:|---:|---:|
| Low | True | 130 | 0.315208 | 0 | 0 |
| Low | Zero | 130 | 0.315066 | -0.000143 | 0.000109 |
| Low | Shuffled | 130 | 0.315695 | +0.000486 | 0.000134 |
| Low | Yaw-flipped | 130 | 0.315450 | +0.000242 | 0.000143 |
| Mid | True | 139 | 0.026699 | 0 | 0 |
| Mid | Zero | 139 | 0.026882 | +0.000183 | 0.000040 |
| Mid | Shuffled | 139 | 0.026927 | +0.000228 | 0.000055 |
| Mid | Yaw-flipped | 139 | 0.026712 | +0.000013 | 0.000021 |
| High | True | 131 | 0.003999 | 0 | 0 |
| High | Zero | 131 | 0.003947 | -0.000051 | 0.000015 |
| High | Shuffled | 131 | 0.003977 | -0.000022 | 0.000020 |
| High | Yaw-flipped | 131 | 0.004003 | +0.000004 | 0.000019 |

### Strong-turn yaw-flipped comparison

| Noise bucket | Difference (yaw-flipped minus true) | Standard error | Difference / SE |
|---|---:|---:|---:|
| Low | +0.000242 | 0.000143 | 1.69 |
| Mid | +0.000013 | 0.000021 | 0.62 |
| High | +0.000004 | 0.000019 | 0.21 |

## 4. Interpretation

The yaw-flipped condition produces only a small loss increase in the low-noise strong-turn bucket (1.69 standard errors) and much smaller differences in the mid and high buckets (0.62 and 0.21 standard errors). The direction and magnitude do not establish a convincing, consistent response across noise buckets.

Zeroed and shuffled actions also produce small loss changes in parts of the evaluation. Those changes are not sufficient to establish that the model reliably uses action inputs to control generated camera motion.

**Conclusion:** the experiment does not demonstrate reliable action conditioning under this teacher-forced diagnostic. It does **not** prove that the model completely ignores actions. It shows that reliable action conditioning has not been demonstrated.

This is a negative/ inconclusive behavioral result, not evidence of a successful controllability test. The loss comparisons are diagnostic and should not be presented as a formal hypothesis test or as a visual camera-control result.

## 5. What this evaluation does and does not test

It tests:
- One-step, teacher-forced denoising loss on validation transitions.
- Paired comparisons of true, zero, shuffled, and yaw-flipped action inputs.
- Sensitivity of the training diffusion objective under the evaluated conditions.

It does not test:
- Generated RGB frame quality.
- A visible left-versus-right camera shift.
- Autoregressive rollout.
- Object identity or scene consistency over 30+ generated frames.
- FPS, per-frame latency, or interactive responsiveness.
- Gym-style environment/API behavior.
- React/WebRTC interaction.

The evaluation is not a substitute for a visual rollout test. The most important behavioral review requirements remain unverified.

## 6. Limitations and next experiments

1. Keep the negative action-ablation result as recorded; do not tune or select numbers to imply successful controllability.
2. A left/right visual test can be attempted as a separate experiment, but it must be reported independently and cannot override this teacher-forced diagnostic.
3. A 30-step autoregressive rollout and ground-truth comparison should only be reported if implemented and actually run.
4. Report FPS and latency only after measuring a real generation path with documented hardware, batch size, sampler steps, and timing method.
5. If time or implementation risk prevents a complete interactive playground, describe React/WebRTC as future work rather than claiming it is complete.
6. Consistency distillation is not a priority until the evaluation and reproducibility artifacts are complete.

## 7. Artifact and data policy

The checkpoint, raw VPT data, encoded latents, normalization statistics, logs, and generated videos remain outside Git. This document records scalar metrics and configuration only. Re-run results should include the exact checkpoint identifier, evaluator revision, dataset split, and command used.
