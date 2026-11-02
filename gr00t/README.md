# HCR2026 MilkDragon — GR00T N1.5 VLA

This repository contains the **0.0.6.1 HCR2026 MilkDragon** adaptation of
NVIDIA Isaac GR00T N1.5 for training, evaluating, and deploying a
vision-language-action policy. It keeps GR00T's model structure and adds
project-specific dataset configuration, robot embodiment handling, evaluation
utilities, and an asynchronous Eagle VLM deployment path.

The policy uses camera observations and a language instruction together with
robot state to predict an action sequence. Training and evaluation inputs are
configured in [`data_config.yaml`](data_config.yaml); checkpoint and dataset
paths are supplied to the launch scripts or command line.

## What this version provides

- GR00T N1.5 fine-tuning through [`scripts/gr00t_finetune.py`](scripts/gr00t_finetune.py)
  and [`train.sh`](train.sh).
- Configurable video, state, action, and language modalities, including
  normalization, action horizons, and robot valid-dimension selection.
- LeRobot dataset loading and evaluation with trajectory MSE and plots.
- Optional training/evaluation features available in this codebase, including
  step-weighted loss, action smoothing, asynchronous observation settings,
  and inference-time RTC modes.
- ZeroMQ-based Eagle service and open-loop action evaluation under
  [`async_deploy/`](async_deploy/), including a live service path that does not
  write Eagle features into the dataset.(For open-loop testing)
  (Not yet able to directly connect to the system)

## Repository map

| Path | Purpose |
| --- | --- |
| `gr00t/` | GR00T model, data, transforms, training, and evaluation code |
| `scripts/gr00t_finetune.py` | Fine-tuning entry point |
| `scripts/eval_policy.py` | Standard policy evaluation entry point |
| `data_config.yaml` | Camera, state/action, language, and transform configuration |
| `srcs/robot_body_params.yaml` | Robot body and valid-dimension mappings |
| `async_deploy/Readme.md` | Async service and open-loop evaluation instructions |

## Environment

Use a compatible Python, PyTorch, and CUDA environment. This project README
specifies **Transformers 4.51.3**; use the dependency versions expected by the
checkpoint and the installed Eagle processor. The Dockerfile and
`python_module_list.txt` provide environment references.

Prepare:

1. A GR00T N1.5 checkpoint directory.
2. A LeRobot dataset with the metadata expected by
   [`gr00t/data/dataset.py`](gr00t/data/dataset.py), including `meta/info.json`,
   `meta/modality.json`, `meta/episodes.jsonl`, and `meta/tasks.jsonl`.
3. A `data_config.yaml` whose modality keys, robot type, and transforms match
   the dataset and checkpoint.

The checked-in shell scripts contain example paths under `/workspace`; update
them or pass the corresponding command-line arguments for your environment.

## Train

Configure the dataset and transforms in `data_config.yaml`, then run the
fine-tuning entry point with your checkpoint and dataset paths. The provided
`train.sh` is an example launcher and includes project-specific training
options; review its path and output settings before using it.

```bash
bash train.sh
```

Training outputs are written to the configured output directory. Options such
as learning-rate scheduling, step-weighted loss, and checkpoint save cadence
are set by the launcher and `scripts/gr00t_finetune.py` arguments.

## Evaluate

[`run_eval.sh`](run_eval.sh) is the standard evaluation example. Set its
checkpoint and dataset paths, then run:

```bash
bash run_eval.sh
```

It evaluates the configured trajectory and writes a log and action plot. The
`eval_valid_names` setting in `data_config.yaml` selects the robot dimensions
included in the reported MSE and plot. See `scripts/eval_policy.py` for
additional evaluation options, including RTC-related settings.

## Asynchronous Eagle deployment

The async deployment tools separate Eagle feature extraction from action-head
inference:

- `async_deploy/eagle_zmq_service.py` keeps Eagle loaded and accepts images and
  language instructions over ZeroMQ.
- `async_deploy/process_dataset.py` sends scheduled dataset frames to the
  service and optionally writes per-episode feature labels for reuse.
- `async_deploy/eval_live_service.py` sends dataset observations to the service
  and evaluates the action head using live Eagle responses. It outputs MSE and
  plots without saving latent tensors under `dataset/labels`.
- `async_deploy/eval_policy_cached_latents.py` evaluates previously extracted
  features.

Start/stop commands, network endpoint configuration, and the live evaluator's
one-operating-tick feature delay are documented in
[`async_deploy/Readme.md`](async_deploy/Readme.md).

## Configuration notes

- `data_config.yaml` defines video keys, state/action keys, language keys,
  observation/action indices, transforms, and valid robot dimensions.
- `robot_body_type` and `valid_names` must match entries in
  `srcs/robot_body_params.yaml` when dimension selection is enabled.
- If training uses asynchronous observations, configure the GR00T transform's
  async mode and provide the corresponding video modalities as described in
  the data configuration.
- Evaluation must use normalization, action representation, embodiment, and
  valid-dimension settings compatible with the training checkpoint.

## License

See [`LICENSE`](LICENSE) for the license terms inherited from the upstream
GR00T codebase and the applicable notices.
