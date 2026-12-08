# Voice + gaze together

Does the robot pick the right task more often from words and gaze together than from either alone?
Uses the robot's own code: the live VAD + Parakeet (`voice/voice_command.py`), the keyword rules
(`task_parser.parse`), the region looked at while speaking (`gaze_fusion.decide`, voice_node's window:
0.5 s before to 1.0 s after the speech) and the fusion rule (`gaze_fusion.fuse`).

| File | Purpose |
|---|---|
| `prompts.tsv` | 20 trials: where to look, what to say, the task meant |
| `record_fusion.py` | One session: raw microphone audio + every `gaze.py` frame, on one clock |
| `score_fusion.py` | The arms below, Wilson intervals, McNemar's exact test fused vs voice |
| `eval.sh` | `check`, `record`, `status`, `score` |

## Trials (`prompts.tsv`)

| kind | n | what | which arm should win |
|---|---|---|---|
| explicit | 8 | the words name the task, looking at its region ("Fetch the bottle from the box") | all |
| deictic | 8 | the place only by the look ("Bring me that one", "Switch that off") | gaze, fused |
| at_robot | 4 | said while looking at the robot, as people usually do; gaze reports `table`/`box` there | voice, fused; "that one" should be asked about (truth `UNKNOWN`) |

## Arms

| arm | |
|---|---|
| voice | keyword rules on the transcript |
| gaze | the region looked at while speaking → its task |
| fused | `gaze_fusion.fuse`: the robot's rule. Words win; a fetch without a place takes table/box from the look; left/right looks never decide |
| fused_novr | variant: as fused, but a look that crossed the robot (`via_robot`) is not used |
| fused+ | variant: also lets any look decide when the words are not understood at all |
| `*_ref` | the same from the reference text: what is left without speech-recognition errors |
| `*_llm` | `--llm deepseek` (or gemini, openai): the LLM told the look (`hinted_ask`), as on the robot; not repeatable |

## Running

```bash
gaze/eval/eval.sh start                  # terminal 1
eval/fusion/eval.sh check                # terminal 2: gaze.py running, reSpeaker free
eval/fusion/eval.sh record f1            # ~5 min a person
eval/fusion/eval.sh score
```

Per trial the screen tells the operator where the person should look and what to say. The person looks
there first; the operator presses Enter; after the beep the person speaks, still looking there; the operator
presses Enter when they finish. `r` redoes a trial, `e` records what was said if it differed.
