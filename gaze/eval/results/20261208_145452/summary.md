# Gaze trials (3 sessions, 60 trials)

Decision: `gaze_fusion.dwell`, one region held 2.0 s from the cue (as `/gaze/dwell` on the robot). Frame figures from 1.5 s after the cue.

Time to decision: only trials where the person was not yet on the region at the cue. The neutral (looking at the robot) figures are in summary.json: valid only if 'Robot' was followed.

| group | trials | dwell accuracy % [95% CI] | wrong | none | on region at cue % | time to decision median / p90 s | frame acc % | flips / trial | eyes / head / no face % | via robot % |
|---|---|---|---|---|---|---|---|---|---|---|
| all | 60 | 93.3 [84.1, 97.4] | 4 | 0 | 60.0 | 2.92 / 4.07 | 90.8 | 0.2 | 48.1 / 36.9 / 15.0 | 32.8 |
| person p1 | 20 | 95.0 [76.4, 99.1] | 1 | 0 | 60.0 | 2.80 / 3.30 | 95.0 | 0.0 | 53.6 / 41.5 / 4.9 | 49.7 |
| condition natural | 60 | 93.3 [84.1, 97.4] | 4 | 0 | 60.0 | 2.92 / 4.07 | 90.8 | 0.2 | 48.1 / 36.9 / 15.0 | 32.8 |
| region left | 15 | 100.0 [79.6, 100.0] | 0 | 0 | 73.3 | 2.88 / 3.38 | 100.0 | 0.0 | 11.2 / 63.6 / 25.2 | 0.0 |
| region box | 15 | 80.0 [54.8, 93.0] | 3 | 0 | 33.3 | 2.66 / 2.90 | 77.5 | 0.3 | 82.9 / 9.6 / 7.5 | 71.0 |
| region table | 15 | 100.0 [79.6, 100.0] | 0 | 0 | 73.3 | 3.47 / 3.98 | 96.6 | 0.2 | 82.7 / 11.6 / 5.7 | 59.4 |
| region right | 15 | 93.3 [70.2, 98.8] | 1 | 0 | 60.0 | 3.96 / 4.38 | 89.1 | 0.4 | 15.5 / 62.9 / 21.6 | 0.8 |
| person p2 | 20 | 100.0 [83.9, 100.0] | 0 | 0 | 65.0 | 2.97 / 3.99 | 98.4 | 0.1 | 62.6 / 35.9 / 1.5 | 39.1 |
| person p3 | 20 | 85.0 [64.0, 94.8] | 3 | 0 | 55.0 | 3.37 / 4.38 | 79.0 | 0.5 | 28.0 / 33.4 / 38.6 | 9.6 |

Confusion (rows: region named, columns: region decided)

| named \ decided | left | table | box | right | none |
|---|---|---|---|---|---|
| left | 15 | 0 | 0 | 0 | 0 |
| table | 0 | 15 | 0 | 0 | 0 |
| box | 0 | 1 | 12 | 2 | 0 |
| right | 1 | 0 | 0 | 14 | 0 |
