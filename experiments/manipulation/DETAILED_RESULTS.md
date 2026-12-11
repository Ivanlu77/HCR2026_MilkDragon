<!-- Migrated from the report appendix on 2026-12-11. See ../report_supplement/README.md for provenance. -->

## Manipulation Evaluation and Detailed Results

### Physical Evaluation Protocol
ACT and SmolVLA are comparison policies; SA-ACT is the final system policy.
Each model completed 20 trials per task for T1--T3 and 10 trials for T4, plus 30 table-position and 10 box-position evaluations (110 evaluations per model).
The task outcomes are vial transfer from table to tray (T1), box opening and
vial transfer to tray (T2), rubbish deposited into the bin (T3), and light
switched off (T4). Per-attempt switch timing was present in historical records but is not established for the final 4/10 outcome.
The table-vial grid sweeps $x=11,13,15,17,19$ and
$y=-4,0,4,8,11,14$ cm; the box sweep uses $x=20$ cm and five lateral
positions (provisionally $y=-7,-4,0,4,7$ cm). The robot-relative $x$ axis
points forward from the front deck and $y$ points right relative to the
central camera axis. Each table-grid cell is a binary outcome. The box evaluation reports ten trials across five positions; the supplied figure represents an earlier five-position summary and does not encode all ten trial outcomes. Training-coordinate overlap is unknown.

### Physical Results
Full-task and spatial success counts are available in [results.csv](results.csv). The report retains the table-position heatmap; see [README.md](README.md) for the box-position figure caveat. Across T1--T3, failures numbered 36, 21 and 12 for ACT, SmolVLA and SA-ACT, respectively (60 trials each). For T4, SA-ACT succeeded in 4/10 trials, while ACT and SmolVLA each succeeded in 0/10. No position sweep was performed for the switch. Across the two spatial tests, trial-level totals were 13/40, 15/40 and 26/40, respectively; these pooled counts weight T1 more heavily than T2. SA-ACT succeeded at 8/10
positions at $y=11$ and $14$ cm, compared with none for either baseline.
