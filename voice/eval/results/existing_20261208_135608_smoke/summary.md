# VAD + ASR evaluation: `existing_20261208_135608_smoke`

- set: `existing`, commit `a099dc4980` (dirty), sherpa-onnx 2.0.3, AMD Ryzen 7 7840HS w/ Radeon 780M Graphics, 2 ASR threads
- references checked by ear: 0/53
- **DRAFT: unverified references included (pre-filled from the robot's own transcript, so WER here is biased towards 0)**

| group | n | WER % [95% CI] | CER % | SER % | sub/del/ins % | intent acc % [95% CI] | keyword recall % | = online % | text on silence % | decode median s | RTF |
|---|---|---|---|---|---|---|---|---|---|---|---|
| oracle | 53 | 8.2 [3.2, 14.1] | 7.5 | 17.0 | 3.7/2.9/1.6 | 96.2 [90.6, 100.0] | 100.0 | 83.0 | 14.3 (7) | 0.136 | 0.075 |
| pipeline@0.8s | 53 | 42.4 [32.1, 53.7] | 38.9 | 79.2 | 11.0/29.8/1.6 | 83.0 [73.6, 92.5] | 68.6 | 20.8 | 28.6 (7) | 0.123 | 0.081 |

| pipeline group | no segment % | >1 segment % | end-of-speech latency median s |
|---|---|---|---|
| pipeline@0.8s | 5.7 | 0.0 | – |

## Oracle errors

| id | reference | transcript | intent ref → hyp |
|---|---|---|---|
| 20261202_142804 | Help me and see the trash. Help me empty the trash. | Help me and see the trash. Help me and see the trash. | THROW_TRASH → THROW_TRASH |
| 20261202_144109 | Like a time limit decreasing as possible. | Like a I'm limited deeply. | UNKNOWN → UNKNOWN |
| 20261204_225656 | She'll have good time. | She'll be sorry. | UNKNOWN → UNKNOWN |
| 20261206_161000 |  | To the table. | EMPTY → FETCH_TABLE |
| 20261206_161055 | Yeah. | Table. | UNKNOWN → FETCH_TABLE |
| 20261207_132155 | What do you mean by the significance of the | What do you mean by the significance? | UNKNOWN → UNKNOWN |
| 20261207_132415 | So the group was talking about the data. | So it was talking about the data. | UNKNOWN → UNKNOWN |
| 20261207_145227 | Fetched the bottle from the box. | Fetch the bottle from the box. | FETCH_BOX → FETCH_BOX |
| 20261207_150622 | Also, from the books. | From the books. | UNKNOWN → UNKNOWN |
