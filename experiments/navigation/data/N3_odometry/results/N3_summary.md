# N3 odometry drift: square_1837 (9 laps: 5 CW, 4 CCW)

| Source | Position error per lap (cm) | Heading error per lap (deg, |mean|) | % of distance | Systematic CW centroid (cm) | CCW centroid (cm) |
|---|---|---|---|---|---|
| Wheels only | 92.3 ± 49.6 (median 100.7) | 72.1 ± 37.1 | 19.49 | (+53.0, +12.1) | (-16.8, +107.6) |
| Mouse + wheel heading | 96.5 ± 45.7 (median 118.0) | 72.1 ± 37.1 | 20.35 | (+62.3, +1.6) | (-11.0, +105.8) |
| Wheels + BNO08x | 23.1 ± 12.7 (median 25.0) | 4.8 ± 3.2 | 4.88 | (-16.4, +7.5) | (-21.9, -1.7) |
| Mouse + BNO08x (EKF) | 7.2 ± 5.7 (median 6.2) | 4.8 ± 3.2 | 1.59 | (-5.6, +0.2) | (-0.4, +3.8) |
| Map (RTAB-Map localised) | 5.6 ± 3.3 (median 5.1) | 4.4 ± 3.3 | 1.19 | (-0.2, -0.6) | (+0.8, +3.5) |

Friedman test on per-lap position error, k=5 sources, n=9 laps: chi2 = 29.12, p = 7.4e-06.

Pairwise Wilcoxon signed-rank (two-sided), Holm-corrected:

- Wheels only vs Mouse + wheel heading: p = 0.57, Holm p = 1
- Wheels only vs Wheels + BNO08x: p = 0.00391, Holm p = 0.0391
- Wheels only vs Mouse + BNO08x (EKF): p = 0.00391, Holm p = 0.0391
- Wheels only vs Map (RTAB-Map localised): p = 0.00391, Holm p = 0.0391
- Mouse + wheel heading vs Wheels + BNO08x: p = 0.00391, Holm p = 0.0391
- Mouse + wheel heading vs Mouse + BNO08x (EKF): p = 0.00391, Holm p = 0.0391
- Mouse + wheel heading vs Map (RTAB-Map localised): p = 0.00391, Holm p = 0.0391
- Wheels + BNO08x vs Mouse + BNO08x (EKF): p = 0.0547, Holm p = 0.164
- Wheels + BNO08x vs Map (RTAB-Map localised): p = 0.0117, Holm p = 0.0469
- Mouse + BNO08x (EKF) vs Map (RTAB-Map localised): p = 0.889, Holm p = 1

## Cumulative error from the start of each set (no reset between laps)

| Set | Laps | Mouse + BNO08x (EKF) | Wheels + BNO08x | Map (localised) |
|---|---|---|---|---|
| CW | 1 | 2.9 cm, +7.2° | 2.7 cm, +7.2° | 0.6 cm, +7.0° |
| CW | 2 | 9.3 cm, +3.1° | 38.9 cm, +3.1° | 4.6 cm, -3.2° |
| CW | 3 | 11.2 cm, +11.9° | 41.4 cm, +11.9° | 6.1 cm, +0.7° |
| CW | 4 | 17.2 cm, +15.3° | 70.5 cm, +15.3° | 2.0 cm, +5.7° |
| CW | 5 | 29.9 cm, +21.2° | 90.2 cm, +21.2° | 3.9 cm, +4.5° |
| CCW | 1 | 6.9 cm, -7.7° | 25.0 cm, -7.7° | 7.5 cm, -5.7° |
| CCW | 2 | 6.0 cm, -14.1° | 57.6 cm, -14.1° | 4.9 cm, -6.8° |
| CCW | 3 | 10.4 cm, -14.1° | 79.9 cm, -14.1° | 3.6 cm, -6.8° |
