"""State joints that never moved in training are fed the training mean."""
from types import SimpleNamespace

import pytest

torch = pytest.importorskip('torch')
mixed_rollout = pytest.importorskip('commands.mixed_rollout')


def normalizer(mean, std):
    return SimpleNamespace(eps=1e-8, _tensor_stats={'observation.state': {
        'mean': torch.tensor(mean), 'std': torch.tensor(std)}})


def run(step, state):
    out = step({'observation': {'observation.state': torch.tensor([state])}})
    return out['observation']['observation.state'][0]


def test_pinned_joints_get_the_training_mean():
    step = mixed_rollout._NormalizedStateClampStep(
        normalizer([-106.5, 31.0, -30.0], [0.0, 0.03, 25.0]),
        limit=3.0, model_path='m', pin_below_std=2.0)
    assert step.pinned.tolist() == [True, True, False]
    out = run(step, [-106.2, 99.4, -40.0])
    assert out[0].item() == pytest.approx(-106.5)
    assert out[1].item() == pytest.approx(31.0)
    assert out[2].item() == pytest.approx(-40.0)      # moving joint untouched


def test_without_pinning_only_clamps():
    step = mixed_rollout._NormalizedStateClampStep(
        normalizer([31.0, -30.0], [0.03, 25.0]), limit=3.0, model_path='m')
    assert not step.pinned.any()
    out = run(step, [99.4, -200.0])
    assert out[0].item() == pytest.approx(31.0 + 3 * 0.03, abs=1e-4)
    assert out[1].item() == pytest.approx(-30.0 - 3 * 25.0)


def test_bad_threshold_is_refused():
    with pytest.raises(ValueError):
        mixed_rollout._NormalizedStateClampStep(
            normalizer([0.0], [1.0]), limit=3.0, model_path='m',
            pin_below_std=float('nan'))
