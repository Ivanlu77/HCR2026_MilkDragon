"""Station launch/preload contracts without model, CUDA or ROS imports."""
import json
from pathlib import Path

import pytest

from arm_station import config as settings


def config(tmp_path):
    root = tmp_path/'export'
    cfg = settings.Config(smolvla_backend='tensorrt', smolvla_trt_root=str(root), preload_models=True)
    for task in ('table', 'bin', 'light', 'box'):
        assets = root/'onnx'/task/'assets'
        assets.mkdir(parents=True)
        (assets/'config.json').write_text(json.dumps({'type': 'smolvla', 'chunk_size': 40}))
        for part in (f'{task}/state_proj.engine', f'{task}/expert_rtc_step.engine',
                     'shared/vision.engine', 'shared/prefill.engine'):
            path = root/'engines/fp32'/part
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        cfg.models['smolvla_'+task] = settings.Policy(path=str(assets))
    cfg.operation_models = {'PICK_TO_TRAY': 'smolvla_table', 'DROP_TRASH': 'smolvla_bin'}
    return cfg


def test_trt_worker_enables_exact_guidance_with_cpu_processors(tmp_path):
    cfg = config(tmp_path)
    cfg.models['smolvla_table'].extra_args = [
        '--device=cuda', '--inference.type=sync', '--inference.rtc.enabled=true']
    command = settings.worker_command(cfg, 'smolvla_table')
    for flag in ('--device=cpu', '--inference.type=rtc', '--inference.rtc.enabled=true',
                 '--inference.rtc.mode=guided', '--inference.rtc.execution_horizon=20',
                 '--inference.queue_threshold=20', '--use_torch_compile=false', '--policy.n_action_steps=40'):
        assert command.count(flag) == 1
    assert '--device=cuda' not in command
    assert settings.inference_env(cfg)['ARM_STATION_SMOLVLA_BACKEND'] == 'tensorrt'


def test_trt_models_share_one_worker_and_missing_engines_are_not_ready(tmp_path):
    cfg = config(tmp_path)
    assert settings.preload_first(cfg) == 'smolvla_table'
    assert settings.preload_order(cfg, 'smolvla_table') == [
        'smolvla_table', 'smolvla_bin', 'smolvla_light', 'smolvla_box']
    (Path(cfg.smolvla_trt_root)/'engines/fp32/bin/expert_rtc_step.engine').unlink()
    assert 'smolvla_bin' not in settings.ready_models(cfg)
    assert [entry['name'] for entry in json.loads(settings.preload_env(cfg, 'smolvla_table')[
        'ARM_STATION_MODELS'])] == ['smolvla_light', 'smolvla_box']


def test_backend_setting_rejects_typo(tmp_path):
    path = tmp_path/'station.yaml'
    path.write_text('smolvla_backend: tensorrtt\n')
    with pytest.raises(ValueError, match='smolvla_backend'):
        settings.load(path)
