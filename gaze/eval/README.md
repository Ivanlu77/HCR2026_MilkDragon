# Gaze trials: which region is the person looking at

The operator names a region (read off the screen), the person looks at it, and the robot's own decision rule is scored.
Independent of the voice evaluation (`voice/eval/`).

| File | Purpose |
|---|---|
| `run_trials.py` | One session: cues said by the operator, `/pose` logged per camera frame, `gaze.py` recorder asked to save features |
| `score_trials.py` | Dwell decision (`gaze_fusion.dwell`, 2 s, as `/gaze/dwell`), accuracy with Wilson CI, confusion, timing |
| `eval.sh` | `check`, `start`, `trials`, `status`, `score` |
| `data/<person>_<condition>_<stamp>/` | `session.json`, `trials.jsonl`, `frames.jsonl` (not in git: people's gaze) |
| `results/<stamp>/` | `summary.md/json`, `trials.tsv` (in git) |

## Protocol

- Field as in `gaze/field.json` (light switch at 9 o'clock = `left`, table and box on the 12 o'clock
  table, rubbish bin at 3 o'clock = `right`); robot in the middle, camera facing the person spot (6 o'clock).
- The operator at the computer sees which region comes next and says it to the person, pressing Enter
  at the moment of saying it (that is when timing starts). `--cue voice` has the laptop speak instead.
- At the start: "Look into the camera lens" → eye calibration (`POST /calibrate`).
- Each trial: "Robot" (look at the robot, at least 2 s, as after its beep), then the region's name; the person
  looks at it, turning the head as they naturally would, and holds until the next cue (5 s).
- A trial gone wrong (misheard, looked at the wrong thing): type `r` at the next prompt; it is discarded and
  that region comes again at the end.
- 4 regions × 5 = 20 trials per session, shuffled, never the same region twice in a row; about 3 min.
- Conditions are free text, e.g. `natural` (head and eyes) and `eyes_only` (keep the head still).

## Running

```bash
gaze/eval/eval.sh check
gaze/eval/eval.sh start                # terminal 1; check the face and the region on http://127.0.0.1:8080
gaze/eval/eval.sh trials p1            # terminal 2; the person stands on the spot, the operator presses Enter
gaze/eval/eval.sh trials p2
gaze/eval/eval.sh score
```

With the robot's `gaze_node` running instead: `GAZE_URL=http://127.0.0.1:8091 gaze/eval/eval.sh trials p1 natural --session`.
The features `gaze.py` records for each hold (`gaze/data/<stamp>.jsonl`, labelled with the region) can be
analysed as before: `cd gaze && python analyze.py data/<stamp>.jsonl`.

## Things the scores show by design

- Looking at the robot is reported as `table` or `box` (`via_robot`): the robot stands in front of that table.
  The *neutral* columns measure it, and it makes `table`/`box` trials decide sooner.
- Time to decision includes the person's reaction and turn, plus the 2 s hold.
