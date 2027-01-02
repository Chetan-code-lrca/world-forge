import numpy as np
import pytest

from worldforge.action_alignment import aggregate_actions


def test_aggregates_camera_and_binary_actions():
    actions = np.zeros((5, 22), dtype=np.float32)
    actions[:4, 0] = [1, 2, -1, 3]
    actions[:4, 1] = [0.5, -0.5, 1, 2]
    actions[:4, 2] = [1, 1, 0, 0]
    actions[:4, 9] = [1, 0, 1, 0]

    result = aggregate_actions(actions, source_frames=5)

    assert result.shape == (1, 22)
    np.testing.assert_allclose(result[0, 0], 5.0)
    np.testing.assert_allclose(result[0, 1], 3.0)
    np.testing.assert_allclose(result[0, 2], 0.5)
    np.testing.assert_allclose(result[0, 9], 0.5)


def test_uses_only_real_transitions_in_final_partial_group():
    actions = np.zeros((10, 22), dtype=np.float32)
    actions[:9, 0] = 1.0
    actions[:9, 2] = 1.0
    actions[9] = 999.0  # Final Parquet row is not a transition.

    result = aggregate_actions(actions, source_frames=10)

    assert result.shape == (3, 22)
    np.testing.assert_allclose(result[:, 0], [4.0, 4.0, 1.0])
    np.testing.assert_allclose(result[:, 2], [1.0, 1.0, 1.0])


def test_episode_zero_produces_expected_transition_count():
    actions = np.zeros((5793, 22), dtype=np.float32)
    result = aggregate_actions(actions, source_frames=5793)
    assert result.shape == (1448, 22)


def test_episode_one_produces_expected_transition_count():
    actions = np.zeros((5923, 22), dtype=np.float32)
    result = aggregate_actions(actions, source_frames=5923)
    assert result.shape == (1481, 22)


@pytest.mark.parametrize("source_frames", [0, 1, True, 5.5, "5", None])
def test_rejects_invalid_source_frame_count(source_frames):
    actions = np.zeros((10, 22), dtype=np.float32)
    with pytest.raises(ValueError, match="source_frames"):
        aggregate_actions(actions, source_frames=source_frames)


@pytest.mark.parametrize("temporal_group_size", [0, -1, True, 2.5, "4", None])
def test_rejects_invalid_temporal_group_size(temporal_group_size):
    actions = np.zeros((10, 22), dtype=np.float32)
    with pytest.raises(ValueError, match="temporal_group_size"):
        aggregate_actions(
            actions,
            source_frames=10,
            temporal_group_size=temporal_group_size,
        )


@pytest.mark.parametrize("source_frames,group_size", [(2, 1), (5, 4), (10, 4)])
def test_accepts_integer_scalars(source_frames, group_size):
    actions = np.zeros((source_frames, 22), dtype=np.float32)
    result = aggregate_actions(
        actions,
        source_frames=np.int64(source_frames),
        temporal_group_size=np.int64(group_size),
    )
    assert result.shape == (
        int(np.ceil((source_frames - 1) / group_size)),
        22,
    )


def test_rejects_invalid_action_shape():
    with pytest.raises(ValueError):
        aggregate_actions(np.zeros((5, 21)), source_frames=5)


def test_rejects_non_binary_controls():
    actions = np.zeros((5, 22), dtype=np.float32)
    actions[0, 2] = 0.5
    with pytest.raises(ValueError):
        aggregate_actions(actions, source_frames=5)


def test_rejects_non_finite_values():
    actions = np.zeros((5, 22), dtype=np.float32)
    actions[0, 0] = np.nan
    with pytest.raises(ValueError):
        aggregate_actions(actions, source_frames=5)
