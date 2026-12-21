from __future__ import annotations
import json
import pytest
import torch
from worldforge.dit import ActionConditionedDiT
from worldforge.training import diffusion_loss, load_split_episode_ids


def test_load_split_episode_ids(tmp_path):
    path = tmp_path / "splits.json"
    path.write_text(json.dumps({"splits": {
        "train": [{"id": "train-a"}],
        "validation": [{"id": "val-a"}],
        "test": [{"id": "test-a"}],
    }}))
    assert load_split_episode_ids(path, "train") == ["train-a"]
    assert load_split_episode_ids(path, "validation") == ["val-a"]


def test_load_split_rejects_unknown_split(tmp_path):
    path = tmp_path / "splits.json"
    path.write_text(json.dumps({"splits": {}}))
    with pytest.raises(ValueError, match="split_name"):
        load_split_episode_ids(path, "dev")


def test_load_split_rejects_duplicates(tmp_path):
    path = tmp_path / "splits.json"
    path.write_text(json.dumps({"splits": {"train": [
        {"id": "a"}, {"id": "a"}]}}))
    with pytest.raises(ValueError, match="duplicate"):
        load_split_episode_ids(path, "train")


def test_diffusion_loss_backpropagates():
    torch.manual_seed(3)
    model = ActionConditionedDiT(
        latent_channels=2, action_dim=3, history_length=2,
        patch_size=2, dimension=16, depth=1, heads=4)
    batch = {
        "history_latents": torch.randn(2, 2, 2, 4, 4),
        "history_actions": torch.randn(2, 1, 3),
        "target_latent": torch.randn(2, 2, 4, 4),
        "target_action": torch.randn(2, 3),
    }
    loss = diffusion_loss(model, batch, noise_steps=8)
    assert torch.isfinite(loss)
    loss.backward()
    assert any(parameter.grad is not None for parameter in model.parameters())
