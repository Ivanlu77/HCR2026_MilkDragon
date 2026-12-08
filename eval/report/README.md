# Voice, gaze and voice + gaze evaluation: report figures

Evaluation by **Jay, Annable and Haiyi**, 8 December 2026.

Three evaluations in the lab, 0.5–1 m from the robot, 3 people each. The figures are drawn by [`make_figures.py`](make_figures.py) from each evaluation's `summary.json`; PNG and SVG are in [`figures/`](figures/), and [`figures/index.html`](figures/index.html) shows them all on one page (open it from a local checkout). Whiskers are 95% intervals.

**Finding: with gaze added, the robot picks the right task 63% of the time instead of 48% (exact McNemar p = 0.022).** The gain comes from "that one" requests: 0% with voice alone, 46% fused (11 trials fixed, 0 broken). Letting gaze also decide when the words are not understood (fused+) reaches 80%.

## 1 Voice + gaze

![Figure 5](figures/fig5_fusion_by_kind.png)

| Trial kind | n | Voice only | Gaze only | Fused | Fused+ |
|---|---:|---:|---:|---:|---:|
| Explicit | 24 | 83 [64, 93] | 83 [64, 93] | 83 [64, 93] | 96 [80, 99] |
| "That one" | 24 | 0 [0, 14] | 75 [55, 88] | 46 [28, 65] | 75 [55, 88] |
| Looking at robot | 12 | 75 [47, 91] | 33 [14, 61] | 58 [32, 81] | 58 [32, 81] |
| **All** | 60 | 48 [36, 61] | 70 [57, 80] | 63 [51, 74] | 80 [68, 88] |

![Figure 6](figures/fig6_fusion_asr_effect.png)

## 2 Voice (Silero VAD + Parakeet)

![Figure 1](figures/fig1_voice_intent_by_category.png)

| Type | n | WER % (ASR only) | Intent % (ASR only) | WER % (VAD+ASR) | Intent % (VAD+ASR) |
|---|---:|---:|---:|---:|---:|
| Fetch: table | 18 | 12.7 | 100 | 13.5 | 94 |
| Fetch: box | 18 | 13.2 | 89 | 20.2 | 83 |
| Light off | 15 | 24.4 | 93 | 19.2 | 93 |
| Trash | 15 | 21.8 | 93 | 19.2 | 73 |
| Unrelated | 18 | 8.0 | 100 | 5.3 | 100 |
| Stop (one word) | 15 | 91.7 | 73 | 104.2 | 53 |
| Confirm (one word) | 15 | 86.7 | 53 | 66.7 | 60 |
| **All** | 129 | 35.6 | 80.6 | 29.6 | 76.0 |

![Figure 2](figures/fig2_voice_end_silence.png)

## 3 Gaze

![Figure 3](figures/fig3_gaze_confusion.png)

![Figure 4](figures/fig4_gaze_accuracy.png)

| | Correct | Decision accuracy % |
|---|---:|---:|
| Light switch (left) | 15/15 | 100.0 [80, 100] |
| Table | 15/15 | 100.0 [80, 100] |
| Box | 12/15 | 80.0 [55, 93] |
| Bin (right) | 14/15 | 93.3 [70, 99] |
| Person p1 | 19/20 | 95.0 [76, 99] |
| Person p2 | 20/20 | 100.0 [84, 100] |
| Person p3 | 17/20 | 85.0 [64, 95] |
| **All** | 56/60 | 93.3 [84, 97] |

## Limitations to state in the report

- The three voice + gaze sessions had no per-person eye calibration; each used the previous person's (the recorder now calibrates by default). All 5 of f3's table looks read as box. Fused accuracy by person: f1 80%, f2 65%, f3 45%.
- The robot listens only after its beep. f3 often started before the beep ended, cutting off the start of the command.
- The lab was busy (median noise floor about −37 dBFS); some transcripts include other people's speech.
- In the gaze-only trials, 60% of people were already looking at the target before the cue, so no reaction time is reported.
- Only 3 people per condition, so the intervals are wide.

## Data

Recordings and per-frame gaze logs are in the repo: `voice/eval/data/`, `gaze/eval/data/`, `eval/fusion/data/`. Results: `voice/eval/results/scripted_20261208_150405`, `gaze/eval/results/20261208_145452`, `eval/fusion/results/20261208_152834`. Speakers and participants are identified only by ids (s1–s3, p1–p3, f1–f3).
