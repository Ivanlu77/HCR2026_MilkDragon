# Notes on this run (f1-f3, lab, 0.5-1 m)

- **No per-person eye calibration.** record_fusion.py did not calibrate the eyes at the start of each
  session (fixed afterwards: it does by default now), so each person used the calibration left in gaze.py
  by the one before. f3 shows it most: looking at the table read as box in 5/5 trials (head yaw while
  looking at the table 0.5 deg, where f1's was 6.7 deg), and the box twice as the rubbish bin. f2 read the
  table as the light switch in 3 trials. The gaze-alone trials (gaze/eval) did calibrate each person.
- **Speech before the end of the beep is not heard**, as on the robot (it listens from the end of its
  beep + CUE_TAIL). f3 often began during the beep: e.g. f3_be2 is recognised whole from the full clip but
  is empty from where the robot listens.
- The lab was busy (median floor -37 dBFS); some transcripts include people nearby.
- Looking at the table and looking at the robot cannot be told apart from the person spot: the ray to the
  table crossed the robot in 5/5 of f1's table trials (via_robot), so dropping such looks (fused_novr)
  loses the table.
