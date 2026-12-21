
# WorldForge 🌍

### Action-Conditioned Generative World Model

WorldForge is an experimental generative world model that learns to predict future visual observations from previous observations and actions.

The project aims to create interactive virtual environments where an agent can take actions and observe predicted future states, enabling research into action-conditioned video generation, environment consistency, and AI-driven simulation.

---

## Project Overview

Traditional simulators rely on predefined physics engines, environment rules, and rendering pipelines.

WorldForge explores an alternative approach: learning how an environment evolves directly from visual observations and action sequences.

Given previous frames and an action, the model predicts the next visual state of the environment.

**Core learning objective:**

Previous observations + Actions → Predicted next observation

The primary development dataset is OpenAI VPT Minecraft Contractor Data, which provides first-person gameplay videos alongside keyboard and mouse action annotations.

The current implementation focuses on dataset engineering, action preprocessing, latent representation learning, and preparation for action-conditioned future-frame generation.

---

## System Architecture

```text
              VPT Minecraft Dataset
                       |
             +---------+---------+
             |                   |
         Video Frames       Action Labels
             |                   |
             v                   v
        Frame Decoder       Action Converter
             |                   |
             v                   v
          Wan VAE          Action Features
             |                   |
             v                   |
        Latent Frames             |
             |                   |
             +---------+---------+
                       |
                       v
              Temporal Sequences
                       |
                       v
          Diffusion Transformer (DiT)
                       |
                       v
             Predicted Future Latent
                       |
                       v
                  VAE Decoder
                       |
                       v
              Predicted Video Frame
```

### Main Components

| Component | Responsibility |
|---|---|
| VPT Dataset Pipeline | Loads video observations and action annotations |
| Action Converter | Converts keyboard and mouse inputs into structured action vectors |
| Alignment Pipeline | Checks temporal correspondence between actions and frames |
| Wan VAE | Encodes video frames into compressed latent representations |
| Latent Dataset | Builds temporal sequences for generative model training |
| Diffusion Transformer | Planned action-conditioned future-latent prediction model |
| Interactive Playground | Planned visualization and real-time interaction interface |

---

## Current Technology Stack

| Category | Technologies |
|---|---|
| Language | Python |
| Deep Learning | PyTorch |
| Generative Modeling | Diffusers |
| Visual Encoding | Wan2.1-T2V-1.3B VAE |
| Computer Vision | OpenCV, Pillow |
| Data Processing | NumPy, PyArrow |
| Dataset Management | Hugging Face Hub |
| Configuration | YAML |
| Testing | Pytest |
| Version Control | Git and GitHub |

### Primary Dataset

**OpenAI VPT Minecraft Contractor Data**

Repository: [yunncheng/gamewam-minecraft](https://huggingface.co/datasets/yunncheng/gamewam-minecraft)

Original project: [OpenAI Video Pre-Training](https://github.com/openai/Video-Pre-Training)

Dataset characteristics:

- First-person Minecraft gameplay.
- Video observations and keyboard/mouse action annotations.
- Approximately 20 Hz recording.
- Movement and camera-control actions.
- Temporal sequences suitable for action-conditioned learning.

The VPT Contractor subset is the primary dataset. Other datasets are not mixed into the primary training pipeline.

---

## Action Representation

WorldForge converts keyboard and mouse inputs into a structured 22-dimensional action representation.

| Index | Action |
|---:|---|
| 0 | Mouse pitch |
| 1 | Mouse yaw |
| 2 | Move forward |
| 3 | Move backward |
| 4 | Strafe left |
| 5 | Strafe right |
| 6 | Jump |
| 7 | Sneak |
| 8 | Sprint |
| 9 | Attack |
| 10 | Use |
| 11 | Drop |
| 12 | Inventory |
| 13–21 | Hotbar slots |

The representation separates camera movement from character movement.

For example, strafing left and turning the camera left are different actions.

The temporal prediction convention is:

`frame[i] + action[i] → frame[i+1]`

Refer to [Action Schema](docs/action-schema.md) for implementation details.

---

## Latent Representation

WorldForge currently uses the Wan2.1-T2V-1.3B VAE.

Verified configuration:

| Property | Value |
|---|---|
| VAE | Wan2.1-T2V-1.3B |
| Latent channels | 16 |
| Source resolution | 640 × 360 |
| Latent spatial resolution | 80 × 45 |
| Spatial compression | 8× |
| Saved representation | Raw Gaussian means |

The saved latent representation uses raw Gaussian means without applying the pipeline's latent normalization.

Latent tensor shape:

`[16, 45, 80]`

The latent sequence pipeline prepares temporal samples for downstream generative model training.

See [VAE Reconstruction Evaluation](docs/vae-reconstruction.md).

---

## Repository Structure

```text
world-forge/
│
├── docs/
│   ├── action-schema.md
│   ├── alignment-proof.md
│   ├── dataset-requirements.md
│   ├── dataset-selection.md
│   ├── latent-dataset-handoff.md
│   ├── vae-reconstruction.md
│   └── week-2-scale-up-plan.md
│
├── scripts/
│   ├── analyze_vpt.py
│   ├── audit_vpt_episodes.py
│   ├── build_vpt_manifest.py
│   ├── check_turn_direction.py
│   ├── check_vae_reconstruction.py
│   ├── map_hf_repo.py
│   ├── profile_datasets.py
│   └── validate_vpt_alignment.py
│
├── src/
│   └── worldforge/
│       ├── action_alignment.py
│       ├── action_converter.py
│       ├── alignment.py
│       ├── dataset.py
│       ├── flow_check.py
│       ├── latent_dataset.py
│       ├── latent_index.py
│       └── vae.py
│
├── tests/
│   ├── test_action_alignment.py
│   ├── test_action_converter.py
│   ├── test_alignment.py
│   ├── test_dataset.py
│   ├── test_flow_check.py
│   ├── test_latent_dataset.py
│   ├── test_vae.py
│   └── test_vae_reconstruction.py
│
├── config.yaml
├── requirements.txt
├── pytest.ini
└── README.md
```

---

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/Chetan-code-lrca/world-forge.git
cd world-forge
```

### 2. Create a virtual environment

Python 3.13 is the current development environment.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

**Note:** PyTorch installation must be compatible with your operating system and CUDA environment. Use the appropriate PyTorch distribution for your hardware.

### 4. Verify the installation

```bash
python --version
python -m pip check
```

### 5. Run tests

```bash
python -m pytest -q
```

---

## Dataset Pipeline

The current development pipeline supports:

1. VPT episode inspection.
2. Video and action annotation processing.
3. Action conversion into structured vectors.
4. Episode manifest generation.
5. Temporal alignment validation.
6. Wan VAE encoding.
7. Latent indexing and sequence loading.
8. VAE reconstruction evaluation.

Available scripts include:

| Script | Purpose |
|---|---|
| `map_hf_repo.py` | Inspect dataset repository metadata |
| `audit_vpt_episodes.py` | Audit VPT episode data |
| `build_vpt_manifest.py` | Build episode manifests |
| `validate_vpt_alignment.py` | Validate action/video alignment |
| `analyze_vpt.py` | Analyze action and dataset distributions |
| `check_turn_direction.py` | Inspect camera-turn direction |
| `check_vae_reconstruction.py` | Evaluate VAE reconstruction |
| `profile_datasets.py` | Profile dataset processing |

Scripts should be run from the repository root with the project virtual environment activated.

---

## Development Progress

### Completed
- [x] VPT dataset acquisition, action conversion, manifest, and temporal alignment tests.
- [x] Wan2.1 VAE integration, streaming latent encoder, and reconstruction evaluation.
- [x] Episode-level split generator with deterministic seed and leakage checks.
- [x] Compact action-conditioned DiT architecture and latent sequence dataset.
- [x] Initial epsilon-prediction training utilities, train/validation split filtering, CLI, and tests.

### In Progress
- [ ] Benchmark VAE encoding time, peak GPU memory, and storage per episode.
- [ ] Encode sufficient episodes in both train and validation splits.
- [ ] Run and evaluate real DiT training; inspect loss curves and checkpoint behavior.
- [ ] Implement DDIM inference and action-conditioned autoregressive rollout.
- [ ] Validate left/right camera controllability and 30+ frame consistency.
- [ ] Integrate the React/WebRTC playground and measure DataChannel latency.

The training implementation is an initial baseline. It has not yet been run
against the local latent dataset, and no model quality claim is made.



### Completed

- [x] Initial VPT dataset acquisition and inspection.
- [x] Keyboard/mouse action conversion.
- [x] Dataset manifest generation and validation.
- [x] Temporal sequence dataset implementation.
- [x] Wan2.1 VAE integration.
- [x] Latent encoding pipeline.
- [x] Latent dataset loading.
- [x] VAE reconstruction evaluation.
- [x] Initial latent dataset handoff documentation.
- [x] Week 2 dataset scale-up planning.

### In Progress

- [ ] Expand the VPT dataset beyond the initial two episodes.
- [ ] Verify folder-aware parquet-to-video pairing.
- [ ] Benchmark encoding time and GPU memory.
- [ ] Estimate dataset storage requirements.
- [ ] Generate reproducible episode-level train/validation/test splits.
- [ ] Improve action coverage and dataset quality.

### Planned

- [ ] Implement the compact action-conditioned Diffusion Transformer.
- [ ] Train future-latent prediction.
- [ ] Evaluate DDIM or consistency-based few-step sampling.
- [ ] Test long-horizon autoregressive generation.
- [ ] Build a Gym-style interaction interface.
- [ ] Develop the React and WebRTC playground.
- [ ] Add ground-truth versus imagined-world visualization.
- [ ] Measure generation FPS and inference latency.

Features in the In Progress and Planned sections should not be interpreted as completed or production-ready.

---

## Evaluation Goals

The project is targeting the following key demonstrations:

### 1. Action-conditioned camera movement

Compare opposite camera-turn actions.

- TURN_LEFT should produce the corresponding leftward camera rotation.
- TURN_RIGHT should produce the corresponding rightward camera rotation.

### 2. Long-horizon consistency

Generate more than 30 autoregressive frames and evaluate:

- Object identity consistency.
- Object location stability.
- Scene structure preservation.
- Temporal coherence.
- Accumulated prediction errors.

### 3. Interactive generation

The planned playground should provide:

- Real-time keyboard controls.
- Ground-truth and imagined-world comparison.
- FPS monitoring.
- Inference-latency monitoring.

---

## Team Development Workflow

Work should be developed through individual branches.

Current working branch:

```bash
git switch chetan
```

Before starting work:

```bash
git pull --ff-only origin chetan
```

After completing a focused change:

```bash
git add <specific-files>
git commit -m "type: describe the change"
git push origin chetan
```

Use pull requests for integration into the main branch.

Do not commit:

- Raw video datasets.
- Generated latent tensors.
- Model checkpoints.
- Virtual environments.
- API keys or credentials.
- Large temporary evaluation outputs.

See `.gitignore` for repository exclusions.

---

## Documentation

| Document | Description |
|---|---|
| [Dataset Selection](docs/dataset-selection.md) | Dataset selection and rationale |
| [Dataset Requirements](docs/dataset-requirements.md) | Required action and observation data |
| [Action Schema](docs/action-schema.md) | Structured action representation |
| [Alignment Proof](docs/alignment-proof.md) | Temporal alignment investigation |
| [VAE Reconstruction](docs/vae-reconstruction.md) | Reconstruction evaluation |
| [Latent Dataset Handoff](docs/latent-dataset-handoff.md) | Latent interface for downstream training |
| [Week 2 Scale-up Plan](docs/week-2-scale-up-plan.md) | Dataset expansion and split planning |

---

## Project Status

WorldForge is an active research and engineering project.

The current focus is building a reliable action-labelled temporal dataset and latent representation pipeline before moving into Diffusion Transformer training and interactive world generation.

**Primary objective:** Build a world model that can learn how visual environments evolve in response to user actions.
