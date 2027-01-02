# Mid-Review and Final Viva Pack

**Project:** WorldForge — Action-Conditioned Generative World Model  
**Contributor:** Chetan Inaganti  
**As of:** 2 January 2027

## 1. Suggested 3-minute project explanation

> WorldForge is an experimental action-conditioned generative world model. The goal is to predict what an environment will look like next, not only from previous observations but also from the action an agent takes.
>
> Our data pipeline uses first-person Minecraft gameplay from the OpenAI VPT Contractor dataset. We encode video frames with a pretrained Wan2.1 VAE, which maps frames into compact spatial latents. We use a 22-dimensional keyboard and mouse action representation and construct temporal training samples from four previous latent frames and their actions, together with the action associated with the target transition.
>
> The trainable component is a Diffusion Transformer. During training, noise is added to the target latent and the model learns to predict that noise, conditioned on the latent history and actions. We trained the selected 512-dimensional, four-layer model for eight epochs on the selected real-data split. The best recorded validation loss was 0.105218.
>
> We also implemented deterministic single-step DDIM inference and a paired action-ablation evaluator. The ablation compares true actions against zeroed, shuffled, and yaw-flipped actions. On the strong-turn subset, yaw-flipped versus true-action differences were 1.69 standard errors in the low-noise bucket, 0.62 in the mid bucket, and 0.21 in the high bucket. This is not convincing evidence of consistent action conditioning.
>
> So I want to be precise about the result: we have implemented and trained the data/model/inference foundation, but we have not demonstrated the required visible left-versus-right camera response or 30-plus-frame object consistency. The next technical milestones are a controlled visual action test, autoregressive rollout evaluation, and then an agent API and interactive interface. I am presenting the limitations rather than claiming a complete simulator.

## 2. Suggested 10-slide outline

### Slide 1 — Title and objective
- WorldForge: Action-Conditioned Generative World Model
- Goal: predict future observations from latent history and actions
- Contributor and internship

### Slide 2 — Why action-conditioned world models?
- Video prediction alone does not model an agent's intended control.
- An action-conditioned model should predict the consequence of a control input.
- Intended interaction: action → imagined observation → next action.

### Slide 3 — Dataset and data pipeline
- OpenAI VPT Minecraft Contractor data
- 22 selected episodes: 18 train / 2 validation / 2 test
- 17,267 train and 2,432 validation sequence samples
- 22-dimensional keyboard/mouse action vector
- Wan2.1 VAE latents: 16 × 45 × 80

### Slide 4 — Model architecture
- Four-frame latent history
- Historical and target action embeddings
- Noisy target latent + timestep
- Configurable action-conditioned DiT predicts epsilon
- VAE decoder is the intended path back to image space

### Slide 5 — Training configuration and result
- Dimension 512, depth 4, heads 8, patch size 5
- 1,000 diffusion steps, epsilon prediction
- 8 epochs, batch size 2, learning rate 1e-4
- Best validation loss 0.105218 at epoch 8
- Training loss is not a visual-quality metric

### Slide 6 — Inference and test coverage
- Single-step deterministic DDIM latent sampling implemented
- Input validation and deterministic sampler tests
- Paired validation action-ablation evaluator
- Distinguish teacher-forced evaluation from autoregressive rollout

### Slide 7 — Action-ablation result
- Four conditions: true / zero / shuffled / yaw-flipped
- 2,432 validation samples; 400 strong-turn samples
- Strong-turn yaw-flip differences: 1.69 SE / 0.62 SE / 0.21 SE
- Interpretation: weak/inconsistent sensitivity; controllability not demonstrated

### Slide 8 — Review requirements and honest status
- Implemented: data pipeline, VAE latents, DiT training, checkpointing, DDIM
- Not demonstrated: left/right visual response, 30+ frame consistency
- Not completed: ground-truth comparison, FPS/latency, Gym API, React/WebRTC

### Slide 9 — Limitations and next steps
- Validate action alignment and visual camera response
- 30-step autoregressive rollout
- Ground-truth comparison and generation metrics
- Runtime benchmark
- Minimal Gym wrapper, then interactive UI if time permits

### Slide 10 — Conclusion
- Reproducible engineering foundation completed
- Negative/inconclusive action-conditioning result documented
- No unsupported claim of a completed simulator
- Invite technical questions

## 3. Likely viva questions and concise answers

**Q1. What is a world model?**  
A learned model that predicts future environment states from current observations and, in an action-conditioned setting, the actions taken by an agent.

**Q2. Why condition on actions?**  
Without actions, predictions may represent plausible continuation but cannot reliably represent the consequence of a chosen control. Conditioning is needed for planning and interactive simulation.

**Q3. Why use a VAE?**  
A VAE compresses high-dimensional image/video observations into a lower-dimensional latent representation. Predicting latents is generally more computationally manageable than predicting every pixel directly.

**Q4. What does the DiT predict?**  
It predicts the noise added to a target latent at a sampled diffusion timestep. The diffusion sampler uses these predictions to recover a latent sample.

**Q5. Why use diffusion?**  
Diffusion provides an iterative generative modeling framework. It can represent complex, multimodal output distributions, though it requires multiple denoising steps unless accelerated.

**Q6. What is epsilon prediction?**  
The model is trained to estimate the Gaussian noise added to the clean target latent. The training loss is mean squared error between predicted and actual noise.

**Q7. What is DDIM?**  
Denoising Diffusion Implicit Models provide a sampling procedure that can use a selected sequence of diffusion timesteps and deterministic updates when stochasticity is disabled. In this repository, single-step latent prediction sampling is implemented; this does not mean the full autoregressive simulator is complete.

**Q8. What is teacher forcing?**  
The model receives ground-truth historical context for each evaluation sample rather than feeding its own previous predictions back into the next input. It evaluates one-step prediction under correct history, not long-horizon stability.

**Q9. What is autoregressive rollout?**  
Generate the next latent, append it to the context, and use that predicted latent as part of the next input. Repeating this process allows multi-step generation but can accumulate errors.

**Q10. What is action ablation?**  
An evaluation that changes or removes the action input while keeping other paired conditions fixed, then checks whether the model's prediction objective changes. It helps measure action sensitivity but does not by itself prove correct visual behavior.

**Q11. What did the latest ablation show?**  
On strong-turn validation samples, yaw-flipped minus true-action differences were 0.000242 ± 0.000143 for low noise, 0.000013 ± 0.000021 for mid noise, and 0.000004 ± 0.000019 for high noise. That is weak and inconsistent, so reliable action conditioning is not demonstrated.

**Q12. Does that prove the model ignores actions?**  
No. It shows weak sensitivity under this diagnostic and that reliable action conditioning has not been demonstrated. It is not proof of zero action usage in every setting.

**Q13. Why is validation loss not enough?**  
The loss measures noise-prediction performance under the training objective. It does not directly measure image realism, camera movement correctness, object persistence, or long-horizon stability.

**Q14. How is data leakage avoided?**  
Episodes are split at episode level into train, validation, and test sets. Normalization statistics are fitted only on the training split. The test split is not used for training or validation.

**Q15. Why normalize latents and actions?**  
Normalization controls scale differences and can improve optimization stability. Statistics must be fitted on training data only to avoid leaking validation/test distribution information.

**Q16. What is the biggest limitation right now?**  
Reliable action-conditioned behavior has not been demonstrated. The current evaluation is teacher-forced and no 30+ frame autoregressive consistency result is available.

**Q17. Why did you not implement React/WebRTC?**  
The stable generation loop and behavioral evaluation are prerequisites. Building a real-time interface before validating generation and action response would risk demonstrating an interface around an unverified model. It remains a future milestone.

**Q18. What would you do next with more time?**  
First validate action-to-target temporal alignment and run a controlled left/right visual experiment. Then implement a 30-step autoregressive rollout with a ground-truth comparison, measure runtime, and only then integrate a Gym-style API and UI.

**Q19. What is the difference between model training and inference?**  
Training updates model parameters using examples and a loss function. Inference uses fixed trained parameters to predict or generate outputs without optimizer updates.

**Q20. What does the checkpoint contain?**  
The checkpoint stores model weights and configuration along with relevant normalization and training metadata. Inference must restore the exact checkpoint configuration and normalization state.

## 4. 60-second summary for a team lead

> I completed the selected VPT data-to-latent pipeline, 22-dimensional action representation, configurable DiT training, the eight-epoch `dit-b1` real-data run, and single-step DDIM inference with validation tests. I then ran the paired action-ablation evaluator against the new checkpoint. Its yaw-flip differences were weak and inconsistent across noise buckets, so I cannot claim reliable action controllability. I documented the result and the limitations. Left/right visual behavior, 30-step rollout consistency, ground-truth comparison, runtime metrics, Gym API, and React/WebRTC remain incomplete. I recommend prioritizing the visual test and rollout only if they can be done reproducibly, then presenting the remaining interface work as future scope.

## 5. Demo plan (3–4 minutes)

Use only artifacts that have actually been generated and verified locally.

1. **Repository tour (30–45 sec):** show the VAE/data pipeline, DiT model/trainer, inference module, and tests.
2. **Training evidence (30 sec):** show the `dit-b1` training history and checkpoint metadata. Do not upload the checkpoint to Git.
3. **Inference/test (45–60 sec):** run existing single-step DDIM unit tests or an existing inference example. Do not claim this is a long rollout.
4. **Evaluation (60 sec):** open `docs/evaluation.md` and explain the true/zero/shuffled/yaw-flipped comparison and its conclusion.
5. **Limitations/next work (30 sec):** state that left/right visual response and 30+ frame consistency are not yet demonstrated.

Do not stage a generated video or screenshot as a successful behavior demonstration unless it has actually been produced and checked. A clear negative result with reproducible code is preferable to a fabricated demo.

## 6. Questions to ask the reviewer/team lead

- Is the current teacher-forced evaluation objective the right first diagnostic, or should action sensitivity also be measured directly in predicted latent space?
- Can the team confirm whether a React/WebRTC shell already exists and is owned by another team member?
- Which acceptance requirement is mandatory for the final internship review if time only permits one additional experiment: left/right visual response or 30-step rollout?
- Can the team provide a validated reference clip/action segment for paired visual evaluation?

## 7. Claims to avoid

Do not say:
- “The model follows left and right correctly.”
- “Object consistency passes for 30+ frames.”
- “The interactive simulator is complete.”
- “The generated world is realistic.”
- “The model ignores actions completely.”
- “The model has real-time FPS/latency” without measurements.

Say instead:
- “The data/model/inference foundation is implemented and trained.”
- “The action-ablation diagnostic shows weak and inconsistent sensitivity.”
- “Reliable action conditioning has not yet been demonstrated.”
- “The visual and long-horizon acceptance tests remain unverified.”
