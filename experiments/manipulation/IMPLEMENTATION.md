<!-- Migrated from the report appendix on 2026-12-11. See ../report_supplement/README.md for provenance. -->

## SA-ACT Implementation and Configuration

The repository implementation of SA-ACT is named act_multi.
These notes describe the independently trained object localisation head and deployment controllers.
The configurations below describe the inspected implementation and saved
artifacts (8 December 2026), not necessarily the settings of every physical
trial.

### Demonstrations and Dataset Preparation
Two SO-101 leader--follower pairs record three synchronised RGB views (head,
left wrist and right wrist), measured state and commanded positions at 30 Hz.
Each arm contributes shoulder pan/lift, elbow flexion, wrist flexion/roll and
gripper position; the left six coordinates precede the right six. LeRobot
stores numeric trajectories, video streams, episode offsets, task mappings
and feature statistics. Native RGB is $640\times480$; the processed videos
and policy inputs use a stretched $224\times224$ square.

**Annotated dataset versions; task indices are checkpoint-specific.**

| Task | Episodes | D5 frames | D6 frames | D5 task index | D6 task index |
| --- | --- | --- | --- | --- | --- |
| T1 Table | 99 | 34,933 | 34,933 | 2 | 3 |
| T2 Box | 184 | 89,754 | 89,754 | 3 | 2 |
| T3 Rubbish | 114 | 38,250 | 38,250 | 0 | 1 |
| T4 Switch | 100 | 31,162 | 27,217 | 1 | 0 |
| Total | 497 | 194,099 | 190,154 | -- | -- |

D5: `annotated_combined_1202_224`; D6: the same name with suffix `_2`. Both use three views at 30 fps.

Event matching and holds.
MobileNetV3-Small reference-image embeddings (576 dimensions, normalised)
propose event frames by cosine similarity within each episode; later approach 
involves bbox predictions from DINOv2 for matching.
A 36-frame (1.2 s) hold is inserted before a selected frame by
repeating its images and state and setting the inserted actions to that
state. The newer builder does not smooth the join. Completion windows are
shifted to the expanded timeline and represent labelled visual events,
not persistent success.

**Saved annotation and trajectory-processing settings.**

| Operation | Configuration |
| --- | --- |
| Hold insertion | 36 frames; 1.2 s |
| Completion window | 50 frames; human labeled when object is placed with gripper opens |
| Stage segmentation | Max. 6 stages; penalty 10; grid 5; min. segment 60 frames |
| Turning-point window | 2 frames before and after each internal boundary |

Motion segmentation and augmentation.
Coordinates are robustly scaled by their episode median and IQR (with a
scale floor). Dynamic programming fits piecewise affine actions by minimising

$$
\sum_{S\in\mathcal S}\sum_{t\in S}
 \|\tilde{\mathbf a}_t-\mathbf b_S-\mathbf c_St\|_2^2
 +\gamma(|\mathcal S|-1).
$$

Internal boundaries define turning-point windows, not semantic subgoals.
Switch repetition adds 3,800 frames over 100 episodes. A subsequent
state-matched splice removes 3,945 frames across 60 episodes, yielding D6.
The splice uses unnormalised state MSE, without interpolation or refitting
stages. All edits preserve aligned numeric and camera rows and rebuild
indices, timestamps, metadata and statistics. Holds and repetitions increase
sampling exposure but do not create new recovery demonstrations.

### Policy Architecture and Training
The shared frozen DINOv2 ViT-S/14 uses internal ImageNet normalisation and
retains spatial patch tokens (no class token): $16\times16\times384$ per
view, or 768 tokens over three views. State and actions use saved mean/std
normalisation. Each task has private image/state projections, positional
embeddings, variational encoder, ACT encoder/decoder and output head.
A saved task identifier routes each sample to exactly one expert; mixed-task
batches are partitioned by task. The decoder predicts an action chunk
$\hat{\mathbf A}_t\in\mathbb R^{100\times12}$.
During training, the variational encoder conditions on the demonstrated
future chunk and current state, sampling $z$; inference instead sets $z=0$.

**Current SA-ACT training launcher and model defaults.**

| Parameter | Value |
| --- | --- |
| Visual backbone | DINOv2 ViT-S/14, frozen |
| Transformer width / heads | 512 / 8 |
| Feedforward width / dropout | 3,200 / 0.1 |
| ACT encoder / decoder layers | 4 / 1 |
| VAE layers / latent width | 4 / 32 |
| Shared ACT layers | 0 |
| Observation / chunk length | 1 / 100 |
| Batch / training steps | 16 / 50,000 |
| Checkpoint interval | 2,500 steps |
| Optimiser | AdamW |
| Learning rate / weight decay | $10^{-5}$ / $10^{-4}$ |
| Precision / augmentation | bf16 / enabled |
| Pan / turning-point weights | 2 / 2 |
| KL / completion weights | 10 / 1 |
| Completion embedding | 128, GELU |
| Dataset / sampling | D6 / task-balanced |

For batch sample $b$, chunk step $h$, and joint $j$, the training objective is

$$
\begin{aligned}
\mathcal L_{\rm act}&=\frac{\sum_{b,h,j}m_{bh}w_jv_{bh}
 |\hat a_{bhj}-a_{bhj}|}{12\sum_{b,h}m_{bh}},\\
\mathcal L&=\mathcal L_{\rm act}+\beta\mathcal L_{\rm KL}
 +\lambda\mathcal L_{\rm comp}.
\end{aligned}
$$

Here $m$ masks padded targets; $w$ weights both shoulder-pan coordinates at
all valid steps and $v$ weights annotated future turning-point frames. The
weights multiply (four at their intersection with the current settings).
The KL term regularises the latent towards a standard normal prior. The
optional completion branch spatially averages each view, concatenates them
and predicts a binary logit using current-frame BCE supervision. It does not
receive the task identifier, robot state or predicted actions.

Saved runs. D5 (act_multi_20261205_08) and
D6 (act_multi_20261206_07) were configured for 50,000 steps;
both saved configurations used uniform frame sampling and no held-out split,
not the current task-balanced default. The latter completed 50,000 steps.
The inspected source inference launcher selects D5 at step 47,500, not D6.
The physical-test checkpoint remains to be confirmed.

### Independent Object Localisation Head
A separately trained convolutional head with $8\times8$ spatial pooling,
an MLP and object-specific outputs reuses frozen right-wrist DINOv2 features.
Reviewed normalised boxes $(c_x,c_y,w,h)$ and presence labels cover vial,
switch and black waste; T1/T2 use the vial category. The head is trained
without instantiating or updating action experts. The detector objective is

$$
\mathcal L_{\rm det}=BCE_{\rm presence}
 +\mathbb{1}_{\rm visible} [5\mathcal L_{1,\rm box}+1-GIoU].
$$

Box-aware scale, translation, reflection and photometric augmentation are
used in detector training. The head stores a backbone/preprocessing
fingerprint and task--object mapping. The saved head references the
1 December run at step 17,500 and the D5 task order. A reordered D6
checkpoint requires a matching object mapping even if its backbone matches.
Predicted boxes never enter the ACT action experts.

### Execution and Outer Control
The task manager selects the expert after base alignment. The inspected
launcher uses synchronous inference at 30 Hz, executes 100 steps per
prediction (3.33 s nominal horizon), and configures a 60 s rollout limit.
This is a launcher setting, not a confirmed test time limit. Task changes
clear queued actions and temporal ensembles. State inputs are clamped to
approximately three saved standard deviations; non-finite commands are
rejected. Predicted positions are denormalised before actuator dispatch.

Visual Alignment and Control Two mutually exclusive optional modes
use right-wrist object localisation. Pause alignment holds other joints and
incrementally corrects right shoulder pan after both state and targets remain
stable for 0.5 s within 0.3 units, then resets the action queue. The continuous
pan guard preserves the nominal trajectory and adds a bounded bias:

$$
\begin{aligned}
e_x&=224(c_x-0.5),\\
\Delta q&=\operatorname{clip}(-sK_pe_x,-d,d),\\
q_{\rm sent}&=q_{\rm ACT}+\Delta q,\qquad
 d=\min(d_{\rm step},v_{\max}/f_d,d_{\rm offset}).
\end{aligned}
$$

The bias is held between detections, not accumulated. Low-confidence or
missing detections release the guard; pause alignment can fault on sustained
loss. This is horizontal correction, not full Cartesian visual servoing.

**Inspected deployment settings (optional modules need explicit activation).**

| Parameter | Value |
| --- | --- |
| Policy rate / executed steps | 30 Hz / 100 |
| Camera capture / calibration ID | $640\times480$ / follower_arm2 |
| Detector rate / confidence | up to 5 Hz / 0.8 |
| Horizontal tolerance | 5 px at width 224 |
| Response sign / gain | $-1$ / $0.375^\circ$/px |
| Step / speed / offset caps | $0.3^\circ$ / $5^\circ$/s / $5^\circ$ |
| Completion confirmation | 3 samples, nominally 5 Hz |
| Completion threshold | 0.8 Python; 0.4 shell$^*$ |
| Endpoint hold / margins | 0.5 s / 3 arm, 5 gripper units |
| Servo PID / read retries | P=16, I=0, D=32 / 2 extra |
 $^*$Source shell assignment has an export-dependent
threshold discrepancy; effective runtime value must be recorded.

Gripper and termination. The customised follower driver
closes incrementally, compares absolute servo load with a position-dependent
expected load plus a threshold, and latches measured gripper position after
repeated contact evidence. An opening request clears the latch. Load is not
a calibrated force measurement. Optional stopping requires a latched visual
completion prediction and sustained measured joint-state membership in
per-task endpoint ranges. These min/max ranges derive from the last frame of
all 497 D5 episodes, expanded by the margins in Table~.
They must match the checkpoint's task mapping. Neither the completion head
nor this stopping rule independently verifies physical success. Arm degrees
and gripper units (0--100) are distinct; calibration must match the physical
robot (the bundled snapshots are for follower_arm1, not arm2).
