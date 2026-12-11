# Navigation experiments

Experiments on the mobile base: odometry, mapping/localisation and
navigation. Responsible: soapmansantos (navigation, odometry, mapping).

| Experiment | Question | Status | Write-up |
|---|---|---|---|
| **N1: obstacle avoidance and replanning** | Can the robot reach a goal when an obstacle that is not in the map, or a person, is in its way? | Done (2026-12-08) | [N1_obstacle_avoidance.md](N1_obstacle_avoidance.md) |
| **N3: odometry drift and localisation error** | Which odometry source drifts least, and how much does the map correction add? | Done (2026-12-07) | [N3_odometry_drift.md](N3_odometry_drift.md) |

## Layout

```
experiments/navigation/
  README.md                     this file
  N1_obstacle_avoidance.md      N1: method, results (costmap screenshots), analysis, paper text
  N3_odometry_drift.md          N3: method, results, analysis, conclusion, paper text
  data/N1_obstacle_avoidance/
    hcr_nav_experiment_*.png    global costmap without / with a person (Figure N1-1)
  data/N3_odometry/
    results/                    figures (png + pdf), tables, per-lap CSV
    square_1837_poses.csv       50 Hz pose time series of all five estimates
    square_1837/metadata.yaml   description of the raw recording (the .mcap is not in git: 140 MB)

code/experiments/navigation/scripts/
    n3_extract.py               recording -> pose CSV
    n3_analyze.py               pose CSV -> per-lap errors, tables, statistics, Figure N3-1
    n3_figures.py               pose CSV -> Figures N3-2 and N3-3
    nav_trial_logger.py         passive logger for waypoint-navigation trials (one CSV row per MoveTo goal)
    live_heading.py             live terminal readout of IMU yaw and map heading
    read_heading.py             one-off IMU heading reading over serial (stack stopped)
```

All scripts run with the system Python after
`source /opt/ros/jazzy/setup.bash && source ~/HCR_ws/install/setup.bash`
(they need numpy, scipy and matplotlib).

Implementation and executable analysis tools are under [code/](../../code/experiments/navigation/scripts/).
Run reproduction commands from the repository root; data and figures remain here.

## Report supplementary conclusions

See [REPORT_RESULTS.md](REPORT_RESULTS.md) for the former report appendix, with pose-estimator comparisons and supplementary costmap views. The original data and reproduction scripts listed above remain the primary navigation evidence.
