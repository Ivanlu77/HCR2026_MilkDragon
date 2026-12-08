# Voice + gaze (3 sessions, 60 trials)

Speech: live VAD + Parakeet; gaze window 0.5 s before to 1.0 s after the speech. Task accuracy %, 95 % Wilson interval in brackets. *_ref: from the reference text (no speech recognition).

| group | n | voice | gaze | fused | fused_novr | fused+ | voice_ref | fused_ref | fused_novr_ref | fused+_ref |
|---|---|---|---|---|---|---|---|---|---|---|
| all | 60 | 48.3 [36.2, 60.7] | 70.0 [57.5, 80.1] | 63.3 [50.7, 74.4] | 61.7 [49.0, 72.9] | 80.0 [68.2, 88.2] | 60.0 [47.4, 71.4] | 75.0 [62.8, 84.2] | 75.0 [62.8, 84.2] | 85.0 [73.9, 91.9] |
| kind explicit | 24 | 83.3 [64.1, 93.3] | 83.3 [64.1, 93.3] | 83.3 [64.1, 93.3] | 83.3 [64.1, 93.3] | 95.8 [79.8, 99.3] | 100.0 [86.2, 100.0] | 100.0 [86.2, 100.0] | 100.0 [86.2, 100.0] | 100.0 [86.2, 100.0] |
| region right | 9 | 44.4 [18.9, 73.3] | 100.0 [70.1, 100.0] | 44.4 [18.9, 73.3] | 44.4 [18.9, 73.3] | 100.0 [70.1, 100.0] | 66.7 [35.4, 87.9] | 66.7 [35.4, 87.9] | 66.7 [35.4, 87.9] | 100.0 [70.1, 100.0] |
| person f1 | 20 | 55.0 [34.2, 74.2] | 85.0 [64.0, 94.8] | 80.0 [58.4, 91.9] | 70.0 [48.1, 85.5] | 90.0 [69.9, 97.2] | 60.0 [38.7, 78.1] | 85.0 [64.0, 94.8] | 75.0 [53.1, 88.8] | 95.0 [76.4, 99.1] |
| kind at_robot | 12 | 75.0 [46.8, 91.1] | 33.3 [13.8, 60.9] | 58.3 [32.0, 80.7] | 75.0 [46.8, 91.1] | 58.3 [32.0, 80.7] | 100.0 [75.7, 100.0] | 75.0 [46.8, 91.1] | 100.0 [75.7, 100.0] | 75.0 [46.8, 91.1] |
| region robot | 12 | 75.0 [46.8, 91.1] | 33.3 [13.8, 60.9] | 58.3 [32.0, 80.7] | 75.0 [46.8, 91.1] | 58.3 [32.0, 80.7] | 100.0 [75.7, 100.0] | 75.0 [46.8, 91.1] | 100.0 [75.7, 100.0] | 75.0 [46.8, 91.1] |
| kind deictic | 24 | 0.0 [0.0, 13.8] | 75.0 [55.1, 88.0] | 45.8 [27.9, 64.9] | 33.3 [18.0, 53.3] | 75.0 [55.1, 88.0] | 0.0 [0.0, 13.8] | 50.0 [31.4, 68.6] | 37.5 [21.2, 57.3] | 75.0 [55.1, 88.0] |
| region left | 9 | 66.7 [35.4, 87.9] | 100.0 [70.1, 100.0] | 66.7 [35.4, 87.9] | 66.7 [35.4, 87.9] | 100.0 [70.1, 100.0] | 66.7 [35.4, 87.9] | 66.7 [35.4, 87.9] | 66.7 [35.4, 87.9] | 100.0 [70.1, 100.0] |
| region box | 15 | 33.3 [15.2, 58.3] | 86.7 [62.1, 96.3] | 80.0 [54.8, 93.0] | 80.0 [54.8, 93.0] | 93.3 [70.2, 98.8] | 40.0 [19.8, 64.3] | 93.3 [70.2, 98.8] | 93.3 [70.2, 98.8] | 93.3 [70.2, 98.8] |
| region table | 15 | 33.3 [15.2, 58.3] | 46.7 [24.8, 69.9] | 60.0 [35.7, 80.2] | 40.0 [19.8, 64.3] | 60.0 [35.7, 80.2] | 40.0 [19.8, 64.3] | 66.7 [41.7, 84.8] | 46.7 [24.8, 69.9] | 66.7 [41.7, 84.8] |
| person f2 | 20 | 50.0 [29.9, 70.1] | 75.0 [53.1, 88.8] | 65.0 [43.3, 81.9] | 70.0 [48.1, 85.5] | 80.0 [58.4, 91.9] | 60.0 [38.7, 78.1] | 75.0 [53.1, 88.8] | 80.0 [58.4, 91.9] | 85.0 [64.0, 94.8] |
| person f3 | 20 | 40.0 [21.9, 61.3] | 50.0 [29.9, 70.1] | 45.0 [25.8, 65.8] | 45.0 [25.8, 65.8] | 70.0 [48.1, 85.5] | 60.0 [38.7, 78.1] | 65.0 [43.3, 81.9] | 70.0 [48.1, 85.5] | 75.0 [53.1, 88.8] |

McNemar (paired, exact): trials the second arm fixed / broke compared with the first

| comparison | fixed | broke | p |
|---|---|---|---|
| fused vs voice (all) | 11 | 2 | 0.0225 |
| fused vs voice (kind explicit) | 0 | 0 | 1 |
| fused vs voice (kind deictic) | 11 | 0 | 0.000977 |
| fused vs voice (kind at_robot) | 0 | 2 | 0.5 |
| fused_novr vs voice (all) | 8 | 0 | 0.00781 |
| fused_novr vs voice (kind explicit) | 0 | 0 | 1 |
| fused_novr vs voice (kind deictic) | 8 | 0 | 0.00781 |
| fused_novr vs voice (kind at_robot) | 0 | 0 | 1 |
| fused_novr vs fused (all) | 2 | 3 | 1 |
| fused_novr vs fused (kind explicit) | 0 | 0 | 1 |
| fused_novr vs fused (kind deictic) | 0 | 3 | 0.25 |
| fused_novr vs fused (kind at_robot) | 2 | 0 | 0.5 |
| fused+ vs voice (all) | 22 | 3 | 0.000157 |
| fused+ vs voice (kind explicit) | 3 | 0 | 0.25 |
| fused+ vs voice (kind deictic) | 18 | 0 | 7.63e-06 |
| fused+ vs voice (kind at_robot) | 1 | 3 | 0.625 |
| fused vs gaze (all) | 7 | 11 | 0.481 |
| fused vs gaze (kind explicit) | 3 | 3 | 1 |
| fused vs gaze (kind deictic) | 0 | 7 | 0.0156 |
| fused vs gaze (kind at_robot) | 4 | 1 | 0.375 |
| fused_ref vs voice_ref (all) | 12 | 3 | 0.0352 |
| fused_ref vs voice_ref (kind explicit) | 0 | 0 | 1 |
| fused_ref vs voice_ref (kind deictic) | 12 | 0 | 0.000488 |
| fused_ref vs voice_ref (kind at_robot) | 0 | 3 | 0.25 |

## Fused errors

| id | look | gaze | heard | voice | fused |
|---|---|---|---|---|---|
| f1_ld1_t3 | left | left | Switch that off. | UNKNOWN | UNKNOWN |
| f1_ro4_t4 | robot | box | Bring me that one. | UNKNOWN | FETCH_BOX |
| f1_rd1_t17 | right | right | Throw that away. | UNKNOWN | UNKNOWN |
| f1_ro2_t20 | robot | table | Take out the tram. | UNKNOWN | FETCH_TABLE |
| f2_ro3_t2 | robot | box |  | UNKNOWN | UNKNOWN |
| f2_ld1_t3 | left | left | Switch that off. Oh no. | UNKNOWN | UNKNOWN |
| f2_td2_t7 | table | left | Can I have that button? | UNKNOWN | UNKNOWN |
| f2_td1_t12 | table | left | Bring me that one. | UNKNOWN | UNKNOWN |
| f2_ro4_t13 | robot | table | Bring me that one. | UNKNOWN | FETCH_TABLE |
| f2_te2_t17 | table | left | Bring me the cup on the cable. | UNKNOWN | UNKNOWN |
| f2_rd1_t18 | right | right | Throw that away. | UNKNOWN | UNKNOWN |
| f3_bd2_t1 | box | box | I have that spotted. | UNKNOWN | UNKNOWN |
| f3_re1_t4 | right | right | Oh wait, look. | UNKNOWN | UNKNOWN |
| f3_be2_t5 | box | box |  | UNKNOWN | UNKNOWN |
| f3_td3_t6 | table | box | Need that space. But what would it possibly be? | UNKNOWN | FETCH_BOX |
| f3_re2_t7 | right | right | Still a later rub issue. | UNKNOWN | UNKNOWN |
| f3_bd1_t8 | box | right |  | UNKNOWN | UNKNOWN |
| f3_td2_t12 | table | box | Can I have this bottle? | UNKNOWN | FETCH_BOX |
| f3_ro2_t16 | robot | box |  | UNKNOWN | UNKNOWN |
| f3_rd1_t17 | right | right | I don't know what they | UNKNOWN | UNKNOWN |
| f3_td1_t18 | table | box | Bring me just one. | UNKNOWN | FETCH_BOX |
| f3_ld1_t20 | left | left | I was just gonna shut up. | UNKNOWN | UNKNOWN |
