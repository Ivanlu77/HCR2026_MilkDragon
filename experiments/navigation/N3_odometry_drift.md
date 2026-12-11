# Experiment N3: odometry drift and localisation error

**Question.** How far off is the robot's own estimate of where it is, after
it has driven a known path? We compare the odometry sources the robot can
use, and then measure what the camera-based map correction adds on top.

**Short answer.**
- **Heading is the dominant source of error.** Omni wheels slip when the
  robot turns, so wheel heading is unusable (72° wrong per lap).
- **The floor mouse with the BNO08x IMU is the best odometry:** about
  7 cm of error per 4.8 m lap (1.6 % of distance). This supports the
  `mouse_bno` default.
- **The odometry still drifts:** 30 cm after 5 laps.
- **The map correction (RTAB-Map) keeps the localised pose within 8 cm
  throughout,** however far the robot drives.

Recorded 2026-12-07 on the MilkDragon base in the lab, with map set `dec2`.

---

## 1. Method

### 1.1 Protocol
We use a return-to-origin test, adapted from UMBmark
(Borenstein & Feng, 1996, the standard benchmark for mobile-robot
odometry).

1. The robot's outline and heading were taped on the floor, on a part of
   the room the camera had mapped well. This is the start pose.
2. The operator drove a **1 m × 1 m square** by keyboard
   (0.15 m/s forward, 0.3 rad/s turns).
3. At the end of each lap the operator lined the robot up on the tape
   again and held it still for about 5 s. **The true motion over every lap
   is therefore zero.** Whatever displacement an estimate reports for that
   lap is its error.
4. There were **5 clockwise (CW) and 5 anticlockwise (CCW) laps.** Before
   the CCW laps the robot was turned 90° on the tape; that lap's true
   heading change (−90°) is subtracted.
5. Nothing was reset between laps. Each lap's error is measured from its
   own start mark, and the error accumulated since the first lap is
   reported separately (section 2.3).

The robot ran the normal navigation stack throughout (`start.sh`,
odometry mode `mouse_bno`, localised in the `dec2` map). Only the raw
sensors were recorded (rosbag, 710 s):

| Topic | Rate | Content |
|---|---|---|
| `/wheel/odom` | 50 Hz | wheel-encoder odometry (`omni_drive`) |
| `/mouse/odom` | 50 Hz | floor optical mouse, body velocity |
| `/bno/imu` | 100 Hz | BNO08x game rotation vector (heading) |
| `/odometry/filtered` | 50 Hz | the live EKF (mouse position + BNO08x heading) |
| `/tf` | | includes RTAB-Map's `map → odom` correction |
| `/info` | 1 Hz | RTAB-Map localisation status |
| `/cmd_vel`, `/oak/imu/data_filtered`, `/wheel_speeds` | | |

### 1.2 The five estimates compared
Every estimate is computed from **the same recording**, so all of them
are judged on identical physical motion: a paired design.

| Estimate | Position from | Heading from | How |
|---|---|---|---|
| Wheels only | wheel encoders | wheel encoders | `/wheel/odom` as published |
| Mouse + wheel heading | floor mouse | wheel encoders | dead-reckoned from the recording |
| Wheels + BNO08x | wheel encoders | BNO08x IMU | dead-reckoned from the recording |
| **Mouse + BNO08x (EKF)** | floor mouse | BNO08x IMU | `/odometry/filtered`, the live EKF (the robot's default) |
| **Map (localised)** | EKF + RTAB-Map's `map → odom` correction | same | the pose Nav2 actually uses |

The odometry is never corrected by the map: the EKF fuses only the mouse
and the IMU. RTAB-Map publishes a separate `map → odom` correction on top
of it. The "odometry" rows therefore show pure drift, and the "map" row
shows what the camera correction adds.

### 1.3 Lap marks and exclusions
Lap ends were found automatically as periods with zero wheel speed, then
checked against the map pose: every accepted lap end lies within a few
centimetres of the tape. Each mark is the mean pose over the last 0.8 s
of the still period.

- **Used: 9 laps** (CW1–5, CCW1–4), each about 4.8 m long (EKF path
  length; the range is 4.1–5.1 m).
- **Excluded: CCW5.** It ended about 30 cm short of the tape according to
  both the map and the odometry, so the robot was not on the reference
  pose.

### 1.4 Metrics and statistics
- **Return error per lap:** the position change (cm) and the heading change
  (°) over the lap, expressed in the robot frame at the start of that lap.
  The truth for both is 0.
- **Error as % of distance:** the return error divided by the lap length.
- **Systematic error:** the mean (centroid) of the CW end points and of the
  CCW end points, as in UMBmark.
- **Accumulated error:** the error from the start of a set, after 1, 2, …
  laps.
- **Statistics:** a Friedman test across the 5 estimates (paired,
  non-parametric, n = 9 laps), then pairwise Wilcoxon signed-rank tests
  with Holm correction.

---

## 2. Results

### 2.1 Error per lap

| Estimate | Position error per lap (cm) | Heading error per lap (°) | % of distance |
|---|---|---|---|
| Wheels only | 92.3 ± 49.6 (median 101) | 72.1 ± 37.1 | 19.5 % |
| Mouse + wheel heading | 96.5 ± 45.7 (median 118) | 72.1 ± 37.1 | 20.4 % |
| Wheels + BNO08x | 23.1 ± 12.7 (median 25) | 4.8 ± 3.2 | 4.9 % |
| **Mouse + BNO08x (EKF)** | **7.2 ± 5.7** (median 6.2) | **4.8 ± 3.2** | **1.6 %** |
| **Map (localised)** | **5.6 ± 3.3** (median 5.1) | 4.4 ± 3.3 | 1.2 % |

*Mean ± SD over 9 laps (5 CW, 4 CCW). Heading error is the mean of
absolute values.*

![Return error per lap](data/N3_odometry/results/N3_umbmark.png)

**Figure N3-1.** Where each estimate thinks the robot ended each lap,
relative to where it really was (the origin), in the robot frame at the
start of the lap. Filled circles are clockwise laps; open triangles are
anticlockwise. (a) All estimates: wheel heading scatters the ends up to
1.4 m away. (b) Zoom on the EKF odometry and the map pose: the map stays within
12 cm on every lap, and the EKF within 22 cm (one outlier lap, CW5; the
others are within 8 cm).

**Statistics.**
- The estimates differ significantly (Friedman χ²(4) = 29.1,
  p = 7.4 × 10⁻⁶).
- Pairwise, after Holm correction, every estimate that uses wheel heading
  is significantly worse than every estimate that uses BNO08x heading
  (all p = 0.039). With 9 laps, p = 0.039 is the smallest value the
  corrected test can reach, so these are as strong as the test allows.
- Wheels + BNO08x is worse than the map pose (Holm p = 0.047).
- Mouse + BNO08x is better than wheels + BNO08x in 6 of the 9 laps
  (median 6.2 against 25 cm). The difference narrowly misses significance
  (p = 0.055 uncorrected, Holm 0.16).
- Per lap, the map pose and the EKF odometry are not significantly
  different (p = 0.89). The map's advantage only appears over several
  laps (section 2.3).

### 2.2 One lap, as each estimate sees it

![One lap](data/N3_odometry/results/N3_trajectory.png)

**Figure N3-2.** Lap CW2. The robot really drove a 1 m square and returned
to the black square.
- **The two wheel-heading estimates (blue, orange)** bend the square into
  a distorted shape, because every 90° turn is mis-measured.
- **Wheels + BNO08x (green)** has the right shape but the wrong size. The
  wheels over-report distance on some sides and under-report it on others,
  because of slip.
- **Mouse + BNO08x (yellow)** closes the square to within a few
  centimetres.
- **The map pose (pink)** is the most accurate overall, but it moves in
  small steps: each time RTAB-Map re-matches the camera view, the pose
  jumps by a few centimetres.

### 2.3 How error builds up

![Accumulated error](data/N3_odometry/results/N3_cumulative.png)

**Figure N3-3.** Error from the start pose after each of the 5 clockwise
laps (about 24 m in total), with no reset in between.

| Laps (CW) | Mouse + BNO08x (EKF) | Wheels + BNO08x | Map (localised) |
|---|---|---|---|
| 1 | 2.9 cm, +7.2° | 2.7 cm, +7.2° | 0.6 cm, +7.0° |
| 2 | 9.3 cm, +3.1° | 38.9 cm, +3.1° | 4.6 cm, −3.2° |
| 3 | 11.2 cm, +11.9° | 41.4 cm, +11.9° | 6.1 cm, +0.7° |
| 4 | 17.2 cm, +15.3° | 70.5 cm, +15.3° | 2.0 cm, +5.7° |
| 5 | **29.9 cm, +21.2°** | 90.2 cm, +21.2° | **3.9 cm, +4.5°** |

The odometry error grows with distance: 30 cm after 24 m for the best
source. The map-corrected error does not grow: it stays between 1 and
8 cm. The CCW set behaves the same way: after 3 laps the EKF is 10.4 cm
and −14.1° off, and the map 3.6 cm and −6.8°.

### 2.4 The BNO08x heading has a turn-direction bias
- In the CW set the BNO08x heading gains about +4.2° per lap; in the CCW
  set it loses about −4.7° per lap.
- The error flips sign with the turn direction, so it is a **scale (gain)
  error** of about 1.2–1.3 % of every rotation, not a constant drift. The
  IMU over-reports each 360° by about 4–5°.
- The UMBmark centroids agree. For the EKF, the CW end points are offset
  by (−5.6, +0.2) cm and the CCW end points by (−0.4, +3.8) cm.

---

## 3. Analysis

1. **Wheel heading is the root of most odometry error.** The two wheel
   heading estimates are 4× and 13× worse than the BNO08x ones, and almost
   indistinguishable from each other. A three-wheel omni base turns by
   making its rollers slide sideways, so the encoders do not measure the
   rotation that actually happened. Position errors are then large and
   hard to predict, because a heading error of θ on a 1 m side throws the
   rest of the lap off by about θ × 1 m.
2. **The IMU fixes heading; the mouse fixes distance.** Replacing the
   wheel heading with the BNO08x cuts the error by about 4×. Measuring
   distance with the floor mouse instead of the wheels cuts it by another
   3× (23 → 7 cm per lap), because the mouse sees the floor directly and
   is not affected by wheel slip. Together they give 1.6 % of distance,
   which is typical for good indoor dead reckoning.
3. **The remaining odometry drift is mostly the IMU's gain error.** About
   4–5° per lap means about 1 cm of sideways error per metre driven. Over
   5 laps this compounds into the 30 cm in Figure N3-3. It flips sign with
   the turn direction, so it is a calibration problem, not noise. Scaling
   the BNO08x yaw rate by about 0.988 should remove most of it.
4. **Localisation keeps the error bounded.** RTAB-Map re-matches the
   camera view against the map and corrects the `map → odom` offset, so
   the localised pose stays within 8 cm however far the robot
   drives. This is the number that matters for navigation: Nav2 plans and
   stops on the map pose, not on the raw odometry.
5. **Why odometry quality still matters.**
   - **When building a new map** there is nothing to correct against, and
     drift goes straight into the map. That is why mapping uses
     `mouse_bno`.
   - **Between corrections.** RTAB-Map corrects only when it recognises the
     view (about 1 Hz), and the pose jumps by up to a few centimetres when
     it does (Figure N3-2). Better odometry makes these jumps smaller.
   - **When the camera sees no features**, for example a blank wall, the
     robot runs on odometry alone.

### Limitations
- **Heading ground truth is the operator's alignment on the tape,**
  probably good to about ±3–5°. The map heading at the lap ends varies by
  about that much even when the position repeats to within 4 cm. Heading
  errors below about 5° are therefore at the limit of what this setup can
  resolve. The position ground truth (about ±1 cm) is much better.
- **Only 9 laps, one session, one floor surface** (lab floor). The mouse
  depends on the surface and on its height above the floor.
- **Three of the five estimates are dead-reckoned offline** from the same
  sensors, not run through the EKF. The EKF row is the live filter.
  Offline integration slightly favours them, because nothing else is
  competing for the CPU.
- **The robot was driven by hand, so laps are not identical.** The paired
  design (every estimate sees the same lap) controls for this in the
  comparison between estimates.

---

## 4. Conclusion

- **Use the BNO08x for heading; never the wheels.** On this omni base, wheel
  heading drifts about 70° per lap, which makes wheel-only odometry unusable
  (19 % of distance).
- **Mouse + BNO08x is the best odometry tested:** 7.2 ± 5.7 cm and
  4.8 ± 3.2° per 4.8 m lap (1.6 % of distance). This justifies it as the
  default, especially for building maps.
- **Localisation in the map bounds the error to under 8 cm** regardless
  of distance driven, while even the best odometry accumulates 30 cm over
  24 m. Navigation accuracy is therefore limited by localisation, not by
  odometry.
- **Next step:** calibrate the BNO08x yaw gain (about −1.2 %). That should
  cut the remaining odometry drift substantially.

---

## 5. Text for the paper

> **Odometry and localisation.** We evaluated five pose estimates with a
> return-to-origin protocol adapted from UMBmark [Borenstein & Feng, 1996]:
> the base was driven around a 1 m square (5 clockwise, 4 anticlockwise
> laps, about 4.8 m each) and realigned on a taped start pose after every
> lap, so that any reported displacement is error. All estimates were
> computed from the same recorded sensor data. Wheel-encoder heading was
> unusable on the omni base (72 ± 37° per lap), giving 92 ± 50 cm return
> error. Replacing it with the BNO08x heading reduced the error to
> 23 ± 13 cm (wheels) and 7.2 ± 5.7 cm (floor mouse; 1.6 % of distance travelled)
> (Friedman χ²(4) = 29.1, p < 0.001; all wheel-heading vs IMU-heading
> pairs p = 0.039, Holm-corrected Wilcoxon). Without map correction the best
> odometry still accumulated 30 cm and 21° over 5 laps (24 m), mainly
> from a turn-direction-dependent IMU gain error of about 1.2 %; the
> RTAB-Map-localised pose remained within 1–8 cm (5.6 ± 3.3 cm per lap)
> throughout. Navigation accuracy is therefore bounded by localisation
> rather than odometry.

Reference: J. Borenstein and L. Feng, "Measurement and correction of
systematic odometry errors in mobile robots," *IEEE Transactions on
Robotics and Automation*, vol. 12, no. 6, pp. 869–880, 1996.

---

## 6. Files and how to reproduce

| File | What |
|---|---|
| `data/N3_odometry/results/N3_umbmark.png/.pdf` | Figure N3-1 |
| `data/N3_odometry/results/N3_trajectory.png/.pdf` | Figure N3-2 |
| `data/N3_odometry/results/N3_cumulative.png/.pdf` | Figure N3-3 |
| `data/N3_odometry/results/N3_summary.md` | all tables and statistics, as generated |
| `data/N3_odometry/results/N3_laps.csv` | every lap × estimate: error x/y, distance, heading, % |
| `data/N3_odometry/square_1837_poses.csv` | full time series (50 Hz) of all five estimates |
| `data/N3_odometry/square_1837/metadata.yaml` | description of the raw recording |
| `code/experiments/navigation/scripts/n3_extract.py` | recording → pose CSV |
| `code/experiments/navigation/scripts/n3_analyze.py` | pose CSV → laps, tables, statistics, Figure N3-1 |
| `code/experiments/navigation/scripts/n3_figures.py` | pose CSV → Figures N3-2 and N3-3 |

The raw recording (`square_1837_0.mcap`, 140 MB) is too large for GitHub
and is kept outside git. Ask the navigation owner for a copy; the pose CSV
contains everything the analysis uses.

```bash
source /opt/ros/jazzy/setup.bash && source ~/HCR_ws/install/setup.bash
cd experiments/navigation/data/N3_odometry
python3 ../../../../code/experiments/navigation/scripts/n3_extract.py square_1837 square_1837_poses.csv   # needs the .mcap
python3 ../../../../code/experiments/navigation/scripts/n3_analyze.py square_1837_poses.csv results
python3 ../../../../code/experiments/navigation/scripts/n3_figures.py square_1837_poses.csv results
```

To record a new session:

```bash
ros2 bag record -o square_<time> /wheel/odom /mouse/odom /bno/imu \
  /oak/imu/data_filtered /odometry/filtered /cmd_vel /tf /tf_static /info /wheel_speeds
```

The lap times in `n3_analyze.py` (`LAPS`) belong to session `square_1837`.
A new session needs its own; `n3_extract.py`'s still periods show where
they are.
