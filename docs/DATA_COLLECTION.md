# Recording training data: by hand and DAgger

The console's **Data** page (`http://127.0.0.1:8090/#data`) records
LeRobot datasets on the arm Jetson with the two **leader arms plugged
into the laptop**. It has two modes:

* **Record by hand**: the followers copy the leaders. Each episode runs
  from *Start recording* to *Save*, or *Discard*. It replaces
  `commands/record_dual.sh` of the DataCollection branch, on the robot
  itself: the same arms, wrist cameras and head camera the policies run
  with.
* **DAgger**: a model acts. Two clicks per correction:
  * *Take over and record* the moment it is about to go wrong: the
    policy stops, the followers hold, the leaders are driven to where the
    followers are (about 2 s), then recording starts by itself. Correct
    with the leaders.
  * *Save and continue*: the correction is kept as one episode, then the
    policy acts again from where the arms are (its action queue is
    cleared first, so it does not replay what it planned before).

  *Discard (stay paused)* throws the correction away; from the pause,
  *Take over and record* again or *Give back to the policy*. Only the
  corrections are recorded, one episode each, tagged `intervention`.
  This is LeRobot's DAgger strategy (`--strategy.type=dagger`,
  corrections only), driven from the page instead of its keyboard; the
  data worker chains its two steps (`takeover`, `giveback`).

  The model runs exactly as in a task: ACT with 20-action chunks, or
  SmolVLA on the shared TensorRT runtime with guided RTC (needs
  `smolvla_backend: tensorrt` and its engines, docs/SMOLVLA_TENSORRT.md;
  SmolVLA on the torch backend is refused, `DAGGER_NEEDS_TENSORRT`).
  Opening the session unloads the task policy first, so the TensorRT
  engines fit in the GPU memory.

## How it fits together

```
laptop                                         arm Jetson
leader arms (USB) ── leader_bridge ──ZMQ 5571──▶ remote_so_leader ─┐
                    (console switch) ◀──ZMQ 5572── (handover goals) │
console Data page ── /arm_station/data/command ──▶ arm_station ──▶ data_worker
                  ◀── /arm_station/data/status ───                 (LeRobot: followers,
                                                                    cameras, policy, dataset)
```

| Part | Where | What |
| --- | --- | --- |
| `arm_station/commands/leader_bridge.py` | laptop | reads both leaders at 60 Hz, publishes them, applies the Jetson's torque and pose commands |
| `arm_station/commands/leader_link.py` | both | the message format; the Jetson's client |
| `arm_station/commands/remote_leader.py` | Jetson | `remote_so_leader`: LeRobot teleoperator reading the leaders over the cable |
| `arm_station/commands/data_worker.py` | Jetson | the recording process (`--mode=record` / `--mode=dagger`) |
| `arm_station` (`_on_data`) | Jetson | starts it, forwards the commands, stops it on a stop / E-stop |
| `mlkdrg_control/console_data.py`, `console_app/js/data.js` | laptop | the page and its backend |

The dataset has the same features as the recordings the models were
trained on (`mixed_so_follower`: 12 joints, `left_wrist`, `head`,
`right_wrist`, 640x480, 30 fps). DAgger adds `intervention` (bool).
Datasets are written on the Jetson under `data_dir`
(`~/HCR_ws/data/<owner>/<name>`); an existing one is added to. The page
lists them and copies one to the laptop (`data_local_dir`, rsync over
ssh with `arm_ssh_key`).

## Using it

1. Plug both leader arms into the laptop. On the Data page, *Start
   sending*: both ports are found and the read rate is about 60 Hz.
2. Choose the mode, the dataset (`owner/name`) and the task sentence:
   **use the same sentence as the training data** of that task. For
   DAgger choose the model; a DAgger name gets `rollout_` in front.
   Choosing a DAgger model also fills in its task sentence and the
   dataset `owner/dagger_<task>` (e.g. `jay/dagger_bin`, recorded as
   `rollout_dagger_bin`), unless you have typed your own name since.
3. *Open session*. The station unloads the policy (preloaded models
   too), connects the arms and cameras, and for DAgger loads the model
   (about a minute). In record mode the leaders are first moved to where
   the followers are, then let go. Nothing jumps: if the leaders and the
   followers are far apart, the followers ramp over 1.5 s.
4. Record. *Close session* when done: the dataset is finished, the arms
   go back to where they were at opening, torque off. The station then
   preloads its models again.

## Safety

* **Stop** (soft): the station sends `halt`. An unfinished episode or
  correction is discarded and the followers hold. In DAgger the policy is
  paused. Continue on the page when it is safe.
* **E-stop**: the data worker is killed; the servos hold where they are,
  as for a policy run.
* **Leaders silent** for more than `leader_stale_s` (bridge stopped,
  cable out): the followers hold the last pose and the episode or
  correction being recorded is thrown away.
* **Head camera silent** for more than `head_timeout_s` while recording
  or while the policy acts: halted, as for a stop. No repeated picture is
  ever recorded.
* While a session is open, tasks cannot use the arm (`DATA_MODE`).

## Settings

`config/arm_local.yaml` (Jetson): `leader_host` (the laptop's address on
the cable), `leader_state_port` / `leader_command_port`, `leader_stale_s`,
`data_dir`, `data_gripper_torque` (200, as `record_dual.sh` recorded),
`data_episode_s` (an episode this long is saved).

`debug_console` (laptop): `leader_python` (the LeRobot venv; default
`~/HCR2026_MilkDragon/lerobot/.venv/bin/python`), `leader_left_port`,
`leader_right_port`, `leader_id`, `leader_bind` (`127.0.0.1` with
`arm:=local`), `data_local_dir`, `arm_ssh`, `arm_ssh_key`.

## Training with the corrections

Merge the DAgger dataset with the task's original dataset and fine-tune
from the current checkpoint:

```
lerobot-edit-dataset --operation.type merge \
    --operation.repo_ids "['local/recording_dual_so101_box', 'jay/rollout_box']" ...
```

The original datasets have no `intervention` column: if the merge
refuses the different features, drop that column from the DAgger
dataset first, or add it (all false) to the original one. Keep the
calibration the same as when the original data was recorded (the right
gripper's `range_max` changed from 2060 to 2250 on 2026-12-03).
