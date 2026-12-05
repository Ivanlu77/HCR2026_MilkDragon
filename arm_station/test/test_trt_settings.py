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
        for precision in settings.TRT_PROFILES:
            for part in settings.trt_engine_files(precision, task):
                path = root/'engines'/part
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


def test_trt_precision_profiles_match_the_runtime():
    source = (Path(__file__).parents[1]/'commands/smolvla_trt_runtime.py').read_text()
    start = source.index('PROFILES = {')
    namespace = {}
    exec(source[start:source.index('\n}\n', start)+3], namespace)
    assert namespace['PROFILES'] == settings.TRT_PROFILES


def test_each_trt_precision_has_its_own_worker_and_engines(tmp_path):
    cfg = config(tmp_path)
    cfg.smolvla_trt_precision = 'mixed'
    cfg.models['smolvla_bin_fp32'] = settings.Policy(
        path=cfg.models['smolvla_bin'].path, precision='fp32')
    assert settings.trt_precision(cfg, 'smolvla_bin') == 'mixed'
    assert settings.trt_precision(cfg, 'smolvla_bin_fp32') == 'fp32'
    assert settings.inference_env(cfg, 'smolvla_bin_fp32')['ARM_STATION_SMOLVLA_TRT_PRECISION'] == 'fp32'
    assert settings.inference_env(cfg, 'smolvla_table')['ARM_STATION_SMOLVLA_TRT_PRECISION'] == 'mixed'
    # One profile resident at a time: the other precision reloads.
    assert settings.preload_order(cfg, 'smolvla_table') == [
        'smolvla_table', 'smolvla_bin', 'smolvla_light', 'smolvla_box']
    assert settings.preload_order(cfg, 'smolvla_bin_fp32') == ['smolvla_bin_fp32']
    # A missing FP16 expert hides only the mixed model of that task.
    (Path(cfg.smolvla_trt_root)/'engines/fp16/bin/expert_rtc_step.engine').unlink()
    ready = settings.ready_models(cfg)
    assert 'smolvla_bin' not in ready and ready['smolvla_bin_fp32'] == 'smolvla'


def test_precision_settings_reject_typos(tmp_path):
    path = tmp_path/'station.yaml'
    path.write_text('smolvla_trt_precision: fp16\n')
    with pytest.raises(ValueError, match='smolvla_trt_precision'):
        settings.load(path)
    path.write_text('models:\n  m:\n    path: /x\n    precision: half\n')
    with pytest.raises(ValueError, match='precision'):
        settings.load(path)
