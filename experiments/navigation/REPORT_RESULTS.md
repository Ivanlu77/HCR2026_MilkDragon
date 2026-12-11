<!-- Migrated from the report appendix on 2026-12-11. See ../report_supplement/README.md for provenance. -->

## Supplementary Navigation Results

![Supplementary navigation figure](../report_supplement/figures/fig_n3_odometry.png)

**N3 odometry test. (a) Reconstructed clockwise 1 m square lap. (b) Return error per lap ($n=9$, log scale; bar = median). (c) Cumulative error over five consecutive clockwise laps without reset.**

N3 (Odometry and localisation): Across $n=9$ square laps, the five pose estimators differed significantly (Friedman $\chi^2(4)=29.1$, $p<10^{-4}$; the table and figure below). Wheel-heading estimates drifted by $72^\circ$/lap (19.5% of distance; Holm $p=1$ between wheel-heading variants), whereas BNO08x heading cut error fourfold to 23.1 cm (Holm $p=0.039$). Adding the optical mouse further reduced EKF drift to $7.2\pm5.7$ cm (1.6% of distance; uncorrected $p=0.055$, Holm $p=0.16$ vs.\ wheels + BNO08x), with residual IMU drift ($+4.2^\circ$ CW, $-4.7^\circ$ CCW) indicating a $\approx 1.2%$ yaw scale error. Although single-lap map pose ($5.6\pm3.3$ cm) matched EKF ($p=0.89$), over five consecutive laps (24 m) RTAB-Map bounded error below 8 cm while EKF drifted to 30 cm (the cumulative-error panel).

The costmap figure below illustrates how an unmapped person appears in the live costmap used in the obstacle-avoidance experiment.

**N3: return error per 4.8 m lap ($n=9$; mean $\pm$ SD, median in
brackets).**

| Estimate | Position (cm) | Heading ($^\circ$) | % dist. |
| --- | --- | --- | --- |
| Wheels only | $92.3\pm49.6$ (101) | $72.1\pm37.1$ | 19.5 |
| Mouse + wheel heading | $96.5\pm45.7$ (118) | $72.1\pm37.1$ | 20.4 |
| Wheels + BNO08x | $23.1\pm12.7$ (25) | $4.8\pm3.2$ | 4.9 |
| Mouse + BNO08x (EKF) | $7.2\pm5.7$ (6) | $4.8\pm3.2$ | 1.6 |
| Map (RTAB-Map) | $5.6\pm3.3$ (5) | $4.4\pm3.3$ | 1.2 |

![Supplementary navigation figure](../report_supplement/figures/fig_n1_costmap.png)

**N1: global costmap (a) without and (b) with an unmapped person (circled) added as an inflated obstacle.**
