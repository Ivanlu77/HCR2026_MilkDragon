# Experimental results

This directory contains evaluation evidence for the final report. Navigation, voice, gaze and manipulation results are available. Directories marked as awaiting results use
`.gitkeep` to retain their place in the repository.

| Directory | Results to upload | Status |
|---|---|---|
| [navigation/](navigation/README.md) | Obstacle avoidance, odometry drift and localization | Existing methods, data, figures and analysis results |
| [voice/](voice/README.md) | Wake words, speaker localisation and command interpretation | Protocol, summary CSVs and ethics notes |
| [gaze/](gaze/README.md) | Gaze region selection and speech–gaze task selection | Methods and summary results |
| [identification/](identification/) | Object detection and localization evaluation | Awaiting results |
| [manipulation/](manipulation/README.md) | ACT/SmolVLA/SA-ACT success and implementation details | Confirmed summary counts, protocol and supplementary settings |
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

## Material formerly in the report appendices

[Navigation conclusions](navigation/REPORT_RESULTS.md), [manipulation conclusions and counts](manipulation/README.md), [SA-ACT configuration](manipulation/IMPLEMENTATION.md), and [complete supplementary archive](report_supplement/README.md).
