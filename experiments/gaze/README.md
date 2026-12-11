# Gaze experiments
We first tested whether the robot could use gaze to select the region a participant was looking at. We then tested whether adding gaze to speech helped the robot choose the right task when a request did not name its target.
## Cued region selection

Three participants completed 60 trials: 15 for each of four calibrated regions. The system selected a region after a 2 s dwell. We counted a trial as correct if the selected region matched the cue.

| Cued region | Correct / trials |
|---|---:|
| Light switch | 15/15 |
| Table | 15/15 |
| Bin | 14/15 |
| Box | 12/15 |
| **Total** | **56/60 (93.3%)** |

The system made a selection in every trial. When the box was the target, it picked the bin twice and the table once. When participants started out looking away from the cued region, the median time from cue to selection was 2.92 s.

## Speech and gaze for task selection

We compared speech alone, gaze alone and fusion on the same 60 recorded requests. Each of the three sessions had eight requests naming the target, eight in which the participant looked at the target without naming it, and four made while looking at the robot. We evaluated gaze from 0.5 s before speech began to 1.0 s after it ended and scored each decision against the trial's reference label.

| Request condition | Speech only | Gaze only | Fusion |
|---|---:|---:|---:|
| Explicit target | 20/24 | 20/24 | 20/24 |
| Unspecified target | 0/24 | 18/24 | 11/24 |
| Looking at the robot | 9/12 | 4/12 | 7/12 |
| **Total** | **29/60 (48.3%)** | **42/60 (70.0%)** | **38/60 (63.3%)** |
