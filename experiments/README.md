# Experimental results

This directory contains evaluation evidence for the final report. Existing
navigation results are retained. The other directories are placeholders only,
not completed experiments; `.gitkeep` allows Git to retain empty directories.

| Directory | Results to upload | Status |
|---|---|---|
| [navigation/](navigation/README.md) | Obstacle avoidance, odometry drift and localization | Existing methods, data, figures and analysis results |
| [voice/](voice/) | Wake words, speech recognition, command parsing and response latency | Awaiting results |
| [gaze/](gaze/) | Region selection accuracy, confusion matrices and latency | Awaiting results |
| [identification/](identification/) | Object detection and localization evaluation | Awaiting results |
| [manipulation/](manipulation/) | ACT/SmolVLA task success, inference and intervention results | Awaiting results |
| [system/](system/) | End-to-end tasks, completion times, failure cases | Awaiting results |
| [user_study/](user_study/) | User-study protocol, anonymized measurements and questionnaires | Awaiting results |

## What each owner should add

Add a short `README.md` stating the owner, experiment date, research question,
conditions/baselines, number of participants or trials, measured metrics and
exclusions. Include the original measurement tables (CSV/JSON), summary results,
figures and enough information to reproduce the analysis. Record relevant model
versions, hardware/software configuration and how the results support the paper.

Keep executable analysis scripts under `code/experiments/<module>/` and link them
from the experiment README. Keep data, result tables and supplementary figures
here. Avoid committing identifying participant information or credentials.
If recordings or models are distributed separately, give a durable download
location, access instructions, size and SHA-256; local laptop paths are insufficient.

The root ignore rules exclude runtime recordings such as `.mcap`, `.bag`, `.db3`
and `.db`. Ask for a deliberate per-file exception or an external archive when
such files are submission evidence; do not assume they will be committed.

## Existing navigation evidence

[Navigation](navigation/README.md) contains N1 obstacle avoidance/replanning and
N3 odometry/localization experiments: methods, pose CSV, statistics and PNG/PDF
figures, about 7 MiB in total. These are research results, not unit tests.
The N3 raw MCAP is absent; its metadata and extracted pose CSV are included.
