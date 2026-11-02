# Async Eagle deployment and evaluation

This directory contains a resident Eagle VLM service, a dataset client, and
action evaluation clients. Run commands below from the `0.0.6.1` project root.

## Components

- `eagle_zmq_service.py` loads the Eagle backbone onto its configured device
  and keeps it resident. It receives original RGB frames and an instruction,
  then performs resize, Eagle prompt construction, image processing,
  tokenization, and inference. Replies contain backbone features and an
  attention mask.
- `process_dataset.py` reads LeRobot v2.1 video and task data, schedules Eagle
  refreshes, sends images and instructions, and writes features, masks, and
  metadata below `dataset/labels`. This is the offline extraction path.
- `eval_live_service.py` sends the same kind of dataset observations to the
  service and feeds each Eagle reply to the action head at the next operating
  tick. It computes action MSE and makes plots without saving feature tensors
  under `dataset/labels`.
- `eval_policy_cached_latents.py` and `eval_action_only.sh` evaluate features
  previously written by `process_dataset.py`; they do not call the live VLM
  service.

## Start and stop the service

Start the default localhost service:

```bash
./async_deploy/start_service.sh
```

It writes its PID to `async_deploy/service.pid` and logs to
`async_deploy/service.log`. Stop it with:

```bash
./async_deploy/stop_service.sh
```

The default listener is `127.0.0.1:5560`, suitable when service and client run
on the same machine/container. For a service on another machine, launch it
with a reachable bind address, for example:

```bash
python async_deploy/eagle_zmq_service.py \
  --checkpoint /workspace/checkpoint/ckpt_1029 \
  --host 0.0.0.0 --port 5560
```

Point the client at the service machine's reachable IP, for example
`ENDPOINT=tcp://192.168.1.50:5560`. `0.0.0.0` is a bind address; clients must
use a reachable host address. If `--api-token` is enabled on the service, pass
the same value as `API_TOKEN` to the evaluator.

## Live open-loop action evaluation

With the service running, execute:

```bash
./async_deploy/eval_live_service.sh
```

The defaults use checkpoint `/workspace/checkpoint/ckpt_1029`, dataset
`/workspace/datasets/Lerobot_1028_12_dim`, episode 10, and a 5 Hz operating
rate. Override settings with environment variables, for example:

```bash
ENDPOINT=tcp://127.0.0.1:5560 START_TRAJ=10 TRAJS=1 STEPS=553 \
OPERATING_FREQUENCY_HZ=5 ./async_deploy/eval_live_service.sh
```

Each Eagle response is consumed at the **next** operating tick. The first
interval is a warm-up interval and is excluded from MSE. At each action tick,
the evaluator scores the part of the action horizon up to the next tick. It
writes logs, an MSE summary, and a plot beside the scripts by default:

- `async_deploy/live_action_eval.log`
- `async_deploy/live_action_eval.json`
- `async_deploy/live_action_eval.png`

The JSON contains per-episode MSE, scored frame range, average Eagle round-trip
time, and average action-head time. The evaluator does not write Eagle features
or masks to the dataset.

## Offline feature extraction and cached action evaluation

Run the dataset processor while the service is running:

```bash
./async_deploy/start_io_test.sh
```

This writes per-episode `backbone_features.npy`,
`backbone_attention_mask.npy`, and `metadata.json` files below the dataset's
`labels` directory. The launcher passes `--overwrite`, so it replaces prior
episode outputs.

Then evaluate the cached features with the action head:

```bash
./async_deploy/eval_action_only.sh
```

This produces `async_deploy/run_action_head.log` and
`async_deploy/ckpt1_run_action_head.png` by default. It requires the cached
episode labels to exist first.

## Common overrides

The launchers accept these environment overrides:

- `BASE_MODEL`: checkpoint directory
- `DATA_PATH`: LeRobot dataset root
- `ENDPOINT`: live service address for `eval_live_service.sh`
- `STEPS`, `TRAJS`, `START_TRAJ`: evaluation range
- `OPERATING_FREQUENCY_HZ`, `VIDEO_DELTA_INDICES`: live refresh schedule and
  temporal image offsets
- `LOG_PATH`, `PLOT_PATH`, `RESULTS_PATH`: output locations
- `API_TOKEN`: client token; configure the identical token when starting the
  service manually
