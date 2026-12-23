from __future__ import annotations
import json
import pytest
import torch
from worldforge.dit import ActionConditionedDiT
from worldforge.training import diffusion_loss, load_split_episode_ids
from scripts.create_vpt_splits import create_splits, validate_disjoint_splits

def _episodes():
    groups = ["10xx"] * 6 + ["6xx"] * 2 + ["7xx"] * 2 + ["8xx"] * 4 + ["9xx"] * 4 + ["6xx", "7xx", "8xx", "9xx"]
    rows = []
    for index, group in enumerate(groups):
        name = f"episode_{index:06d}"
        rows.append({"id": f"{group}__chunk-000__{name}", "group": group,
                     "chunk": "chunk-000", "episode": name, "frame_count": 100 + index})
    rows[0]["id"] = "10xx__chunk-000__episode_000001"
    rows[0]["episode"] = "episode_000001"
    rows[1]["id"] = "10xx__chunk-000__episode_000000"
    rows[1]["episode"] = "episode_000000"
    return rows

def test_create_vpt_splits_are_deterministic_and_respect_fixed_assignments():
    rows = _episodes()
    first = create_splits(rows, seed=18)
    assert first == create_splits(rows, seed=18)
    assert first["counts"] == {"train": 18, "validation": 2, "test": 2}
    assert "10xx__chunk-000__episode_000001" in {x["id"] for x in first["splits"]["train"]}
    assert "10xx__chunk-000__episode_000000" in {x["id"] for x in first["splits"]["validation"]}

def test_split_validator_rejects_cross_split_overlap():
    row = {"id": "10xx__chunk-000__episode_000001", "group": "10xx",
           "chunk": "chunk-000", "episode": "episode_000001"}
    with pytest.raises(ValueError, match="Episode leakage"):
        validate_disjoint_splits({"train": [row], "validation": [row], "test": []})

def test_load_split_episode_ids(tmp_path):
    path = tmp_path / "splits.json"
    path.write_text(json.dumps({"splits": {"train": [{"id": "train-a"}],
        "validation": [{"id": "val-a"}], "test": [{"id": "test-a"}]}}))
    assert load_split_episode_ids(path, "train") == ["train-a"]
    assert load_split_episode_ids(path, "validation") == ["val-a"]

def test_load_split_rejects_unknown_split(tmp_path):
    path = tmp_path / "splits.json"
    path.write_text(json.dumps({"splits": {}}))
    with pytest.raises(ValueError, match="split_name"):
        load_split_episode_ids(path, "dev")

def test_load_split_rejects_duplicates(tmp_path):
    path = tmp_path / "splits.json"
    path.write_text(json.dumps({"splits": {"train": [{"id": "a"}, {"id": "a"}]}}))
    with pytest.raises(ValueError, match="duplicate"):
        load_split_episode_ids(path, "train")

def test_diffusion_loss_backpropagates():
    torch.manual_seed(3)
    model = ActionConditionedDiT(latent_channels=2, action_dim=3, history_length=2,
        patch_size=2, dimension=16, depth=1, heads=4)
    batch = {"history_latents": torch.randn(2, 2, 2, 4, 4),
        "history_actions": torch.randn(2, 1, 3), "target_latent": torch.randn(2, 2, 4, 4),
        "target_action": torch.randn(2, 3)}
    loss = diffusion_loss(model, batch, noise_steps=8)
    assert torch.isfinite(loss)
    loss.backward()
    assert any(p.grad is not None for p in model.parameters())


def test_action_normalizer_standardizes_mouse_and_preserves_keyboard():
    from worldforge.training import ActionNormalizer

    actions = torch.tensor([
        [1.0, 10.0, 1.0, 0.0],
        [3.0, 20.0, 0.0, 1.0],
        [5.0, 30.0, 1.0, 1.0],
    ])
    normalizer = ActionNormalizer(
        mouse_mean=actions[:, :2].mean(dim=0),
        mouse_std=actions[:, :2].std(dim=0, unbiased=False),
    )

    result = normalizer.normalize(actions)

    assert torch.allclose(result[:, :2].mean(dim=0), torch.zeros(2))
    assert torch.allclose(
        result[:, :2].std(dim=0, unbiased=False), torch.ones(2)
    )
    assert torch.equal(result[:, 2:], actions[:, 2:])


def test_action_normalizer_handles_zero_variance():
    from worldforge.training import ActionNormalizer

    normalizer = ActionNormalizer([5.0, 10.0], [1.0, 2.0])
    actions = torch.tensor([
        [5.0, 10.0, 1.0],
        [5.0, 10.0, 0.0],
    ])

    result = normalizer.normalize(actions)

    assert torch.equal(result[:, :2], torch.zeros(2, 2))
    assert torch.equal(result[:, 2:], actions[:, 2:])


def test_action_normalizer_state_round_trip():
    from worldforge.training import ActionNormalizer

    original = ActionNormalizer([2.0, -3.0], [4.0, 5.0])
    restored = ActionNormalizer.from_state_dict(original.state_dict())
    actions = torch.tensor([[6.0, 2.0, 1.0]])

    assert torch.equal(
        original.normalize(actions),
        restored.normalize(actions),
    )


def test_action_normalizer_fit_uses_only_valid_transitions():
    from worldforge.training import ActionNormalizer

    class FakeDataset:
        episodes = [
            {
                "actions": torch.tensor([
                    [1.0, 10.0, 1.0],
                    [3.0, 20.0, 0.0],
                    [1000.0, 1000.0, 1.0],
                ]),
                "valid": [True, True, False],
            },
            {
                "actions": torch.tensor([
                    [5.0, 30.0, 1.0],
                    [7.0, 40.0, 0.0],
                ]),
                "valid": [True, True],
            },
        ]

    normalizer = ActionNormalizer.fit(FakeDataset())

    expected = torch.tensor([4.0, 25.0])
    assert torch.allclose(normalizer.mouse_mean, expected)


def test_run_epoch_normalizes_history_and_target_actions(monkeypatch):
    from worldforge.training import ActionNormalizer, _run_epoch

    captured = {}

    class FakeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(1.0))

    def fake_diffusion_loss(model, batch, noise_steps):
        captured["history_actions"] = batch["history_actions"].clone()
        captured["target_action"] = batch["target_action"].clone()
        return model.weight.square()

    monkeypatch.setattr(
        "worldforge.training.diffusion_loss",
        fake_diffusion_loss,
    )

    batch = {
        "history_latents": torch.zeros(1, 2, 1, 2, 2),
        "history_actions": torch.tensor([[[2.0, 10.0, 1.0],
                                          [4.0, 20.0, 0.0]]]),
        "target_latent": torch.zeros(1, 1, 2, 2),
        "target_action": torch.tensor([[6.0, 30.0, 1.0]]),
    }

    normalizer = ActionNormalizer([2.0, 10.0], [2.0, 10.0])
    model = FakeModel()

    loss = _run_epoch(
        model=model,
        loader=[batch],
        optimizer=None,
        device=torch.device("cpu"),
        noise_steps=8,
        grad_clip=1.0,
        action_normalizer=normalizer,
    )

    assert loss == pytest.approx(1.0)
    assert torch.allclose(
        captured["history_actions"],
        torch.tensor([[[0.0, 0.0, 1.0],
                       [1.0, 1.0, 0.0]]]),
    )
    assert torch.allclose(
        captured["target_action"],
        torch.tensor([[2.0, 2.0, 1.0]]),
    )
