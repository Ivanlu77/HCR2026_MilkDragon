# VAD + ASR evaluation: `scripted_20261208_150405`

- set: `scripted`, commit `7df3f7cd7b` (dirty), sherpa-onnx 2.0.3, AMD Ryzen 7 7840HS w/ Radeon 780M Graphics, 2 ASR threads
- references checked by ear: 129/129

| group | n | WER % [95% CI] | CER % | SER % | sub/del/ins % | intent acc % [95% CI] | keyword recall % | = online % | text on silence % | decode median s | RTF |
|---|---|---|---|---|---|---|---|---|---|---|---|
| oracle | 129 | 35.6 [25.3, 48.8] | 29.5 | 45.0 | 9.3/2.0/24.3 | 80.6 [73.6, 86.8] | 79.3 | – | 66.7 (15) | 0.290 | 0.064 |
| oracle | cat:confirm | 15 | 86.7 [42.8, 135.5] | 82.9 | 66.7 | 6.7/30.0/50.0 | 53.3 [26.7, 80.0] | 50.0 | – | – (0) | 0.238 | 0.065 |
| oracle | cat:fetch_box | 18 | 13.2 [6.5, 20.5] | 9.5 | 50.0 | 10.1/0.8/2.3 | 88.9 [72.2, 100.0] | 90.5 | – | – (0) | 0.312 | 0.063 |
| oracle | cat:fetch_table | 18 | 12.7 [2.6, 25.0] | 8.6 | 27.8 | 7.9/0.8/4.0 | 100.0 [100.0, 100.0] | 100.0 | – | – (0) | 0.308 | 0.063 |
| oracle | cat:light | 15 | 24.4 [7.4, 42.7] | 17.7 | 46.7 | 12.8/0.0/11.5 | 93.3 [80.0, 100.0] | 66.7 | – | – (0) | 0.279 | 0.064 |
| oracle | cat:noise | 15 | – | – | 66.7 | –/–/– | 33.3 [13.3, 53.5] | – | – | 66.7 (15) | 0.316 | 0.063 |
| oracle | cat:other | 18 | 8.0 [0.0, 21.3] | 8.6 | 11.1 | 1.3/0.0/6.7 | 100.0 [100.0, 100.0] | – | – | – (0) | 0.283 | 0.064 |
| oracle | cat:stop | 15 | 91.7 [36.0, 168.2] | 57.9 | 53.3 | 25.0/0.0/66.7 | 73.3 [53.3, 93.3] | 71.4 | – | – (0) | 0.244 | 0.065 |
| oracle | cat:trash | 15 | 21.8 [6.4, 41.0] | 16.4 | 46.7 | 10.3/0.0/11.5 | 93.3 [80.0, 100.0] | 93.3 | – | – (0) | 0.292 | 0.065 |
| oracle | lab_1m | 129 | 35.6 [25.5, 48.4] | 29.5 | 45.0 | 9.3/2.0/24.3 | 80.6 [74.4, 86.8] | 79.3 | – | 66.7 (15) | 0.290 | 0.064 |
| pipeline@0.5s | 129 | 31.1 [23.0, 40.8] | 26.2 | 47.3 | 12.2/6.7/12.2 | 76.7 [69.8, 83.7] | 76.6 | – | 60.0 (15) | 0.168 | 0.070 |
| pipeline@0.5s | cat:confirm | 15 | 46.7 [18.7, 80.8] | 42.6 | 46.7 | 16.7/16.7/13.3 | 60.0 [33.3, 80.0] | 61.1 | – | – (0) | 0.123 | 0.079 |
| pipeline@0.5s | cat:fetch_box | 18 | 20.2 [9.7, 32.5] | 15.1 | 61.1 | 14.7/3.1/2.3 | 83.3 [66.7, 100.0] | 85.7 | – | – (0) | 0.203 | 0.069 |
| pipeline@0.5s | cat:fetch_table | 18 | 15.1 [3.9, 30.7] | 10.7 | 33.3 | 9.5/4.8/0.8 | 94.4 [83.3, 100.0] | 95.2 | – | – (0) | 0.189 | 0.069 |
| pipeline@0.5s | cat:light | 15 | 20.5 [6.4, 38.7] | 13.7 | 53.3 | 10.3/7.7/2.6 | 93.3 [80.0, 100.0] | 73.3 | – | – (0) | 0.211 | 0.072 |
| pipeline@0.5s | cat:noise | 15 | – | – | 60.0 | –/–/– | 40.0 [13.3, 66.7] | – | – | 60.0 (15) | 0.147 | 0.072 |
| pipeline@0.5s | cat:other | 18 | 18.7 [2.7, 37.0] | 16.5 | 22.2 | 9.3/8.0/1.3 | 94.4 [83.3, 100.0] | – | – | – (0) | 0.174 | 0.070 |
| pipeline@0.5s | cat:stop | 15 | 87.5 [29.1, 183.4] | 66.7 | 53.3 | 29.2/0.0/58.3 | 66.7 [40.0, 86.7] | 66.7 | – | – (0) | 0.151 | 0.068 |
| pipeline@0.5s | cat:trash | 15 | 21.8 [8.3, 38.5] | 18.9 | 53.3 | 10.3/11.5/0.0 | 73.3 [46.7, 93.3] | 73.3 | – | – (0) | 0.156 | 0.071 |
| pipeline@0.5s | lab_1m | 129 | 31.1 [22.0, 41.6] | 26.2 | 47.3 | 12.2/6.7/12.2 | 76.7 [68.2, 83.7] | 76.6 | – | 60.0 (15) | 0.168 | 0.070 |
| pipeline@0.8s | 129 | 29.6 [20.7, 39.3] | 24.1 | 44.2 | 11.3/4.8/13.5 | 76.0 [68.2, 82.9] | 74.8 | – | 60.0 (15) | 0.196 | 0.069 |
| pipeline@0.8s | cat:confirm | 15 | 66.7 [23.5, 125.8] | 59.7 | 53.3 | 16.7/16.7/33.3 | 60.0 [33.3, 86.7] | 61.1 | – | – (0) | 0.132 | 0.077 |
| pipeline@0.8s | cat:fetch_box | 18 | 20.2 [10.2, 32.8] | 15.9 | 61.1 | 12.4/5.4/2.3 | 83.3 [61.1, 100.0] | 85.7 | – | – (0) | 0.221 | 0.067 |
| pipeline@0.8s | cat:fetch_table | 18 | 13.5 [2.4, 27.7] | 9.3 | 27.8 | 7.9/4.8/0.8 | 94.4 [83.3, 100.0] | 95.2 | – | – (0) | 0.194 | 0.066 |
| pipeline@0.8s | cat:light | 15 | 19.2 [5.0, 40.0] | 12.9 | 46.7 | 9.0/7.7/2.6 | 93.3 [80.0, 100.0] | 73.3 | – | – (0) | 0.195 | 0.070 |
| pipeline@0.8s | cat:noise | 15 | – | – | 60.0 | –/–/– | 40.0 [19.8, 66.7] | – | – | 60.0 (15) | 0.149 | 0.071 |
| pipeline@0.8s | cat:other | 18 | 5.3 [0.0, 13.0] | 4.3 | 11.1 | 4.0/0.0/1.3 | 100.0 [100.0, 100.0] | – | – | – (0) | 0.219 | 0.066 |
| pipeline@0.8s | cat:stop | 15 | 104.2 [40.7, 195.2] | 76.2 | 60.0 | 33.3/4.2/66.7 | 53.3 [26.7, 80.0] | 57.1 | – | – (0) | 0.156 | 0.070 |
| pipeline@0.8s | cat:trash | 15 | 19.2 [5.7, 36.8] | 12.6 | 40.0 | 15.4/1.3/2.6 | 73.3 [53.3, 93.3] | 73.3 | – | – (0) | 0.212 | 0.068 |
| pipeline@0.8s | lab_1m | 129 | 29.6 [20.6, 41.1] | 24.1 | 44.2 | 11.3/4.8/13.5 | 76.0 [68.2, 83.7] | 74.8 | – | 60.0 (15) | 0.196 | 0.069 |
| pipeline@1.2s | 129 | 29.8 [20.8, 41.1] | 25.2 | 42.6 | 10.2/3.5/16.1 | 79.1 [71.3, 86.0] | 77.5 | – | 53.3 (15) | 0.207 | 0.068 |
| pipeline@1.2s | cat:confirm | 15 | 66.7 [22.6, 124.0] | 59.7 | 53.3 | 16.7/16.7/33.3 | 60.0 [33.3, 80.0] | 61.1 | – | – (0) | 0.163 | 0.072 |
| pipeline@1.2s | cat:fetch_box | 18 | 14.7 [7.6, 22.0] | 10.3 | 55.6 | 11.6/0.8/2.3 | 88.9 [72.2, 100.0] | 90.5 | – | – (0) | 0.242 | 0.067 |
| pipeline@1.2s | cat:fetch_table | 18 | 14.3 [2.4, 28.2] | 10.3 | 33.3 | 8.7/4.8/0.8 | 94.4 [83.3, 100.0] | 95.2 | – | – (0) | 0.212 | 0.067 |
| pipeline@1.2s | cat:light | 15 | 17.9 [5.3, 35.0] | 11.8 | 46.7 | 9.0/1.3/7.7 | 100.0 [100.0, 100.0] | 73.3 | – | – (0) | 0.239 | 0.067 |
| pipeline@1.2s | cat:noise | 15 | – | – | 53.3 | –/–/– | 46.7 [20.0, 73.3] | – | – | 53.3 (15) | 0.143 | 0.073 |
| pipeline@1.2s | cat:other | 18 | 2.7 [0.0, 8.2] | 2.1 | 5.6 | 2.7/0.0/0.0 | 100.0 [100.0, 100.0] | – | – | – (0) | 0.229 | 0.067 |
| pipeline@1.2s | cat:stop | 15 | 95.8 [32.1, 183.4] | 71.4 | 53.3 | 25.0/4.2/66.7 | 60.0 [33.3, 86.7] | 66.7 | – | – (0) | 0.213 | 0.069 |
| pipeline@1.2s | cat:trash | 15 | 24.4 [6.9, 46.3] | 20.2 | 46.7 | 11.5/6.4/6.4 | 73.3 [53.3, 93.3] | 73.3 | – | – (0) | 0.203 | 0.069 |
| pipeline@1.2s | lab_1m | 129 | 29.8 [20.8, 40.2] | 25.2 | 42.6 | 10.2/3.5/16.1 | 79.1 [72.1, 86.0] | 77.5 | – | 53.3 (15) | 0.207 | 0.068 |

| pipeline group | no segment % | >1 segment % | end-of-speech latency median s |
|---|---|---|---|
| pipeline@0.5s | 2.3 | 6.2 | 0.52 |
| pipeline@0.5s | cat:confirm | 6.7 | 6.7 | 0.50 |
| pipeline@0.5s | cat:fetch_box | 0.0 | 5.6 | 0.51 |
| pipeline@0.5s | cat:fetch_table | 0.0 | 0.0 | 0.52 |
| pipeline@0.5s | cat:light | 0.0 | 6.7 | 0.52 |
| pipeline@0.5s | cat:noise | 13.3 | 13.3 | 0.52 |
| pipeline@0.5s | cat:other | 0.0 | 11.1 | 0.52 |
| pipeline@0.5s | cat:stop | 0.0 | 0.0 | 0.50 |
| pipeline@0.5s | cat:trash | 0.0 | 6.7 | 0.50 |
| pipeline@0.5s | lab_1m | 2.3 | 6.2 | 0.52 |
| pipeline@0.8s | 2.3 | 3.9 | 0.82 |
| pipeline@0.8s | cat:confirm | 6.7 | 6.7 | 0.82 |
| pipeline@0.8s | cat:fetch_box | 0.0 | 5.6 | 0.80 |
| pipeline@0.8s | cat:fetch_table | 0.0 | 0.0 | 0.82 |
| pipeline@0.8s | cat:light | 0.0 | 6.7 | 0.82 |
| pipeline@0.8s | cat:noise | 13.3 | 13.3 | 0.82 |
| pipeline@0.8s | cat:other | 0.0 | 0.0 | 0.82 |
| pipeline@0.8s | cat:stop | 0.0 | 0.0 | 0.82 |
| pipeline@0.8s | cat:trash | 0.0 | 0.0 | 0.82 |
| pipeline@0.8s | lab_1m | 2.3 | 3.9 | 0.82 |
| pipeline@1.2s | 2.3 | 1.6 | 1.20 |
| pipeline@1.2s | cat:confirm | 6.7 | 6.7 | 1.20 |
| pipeline@1.2s | cat:fetch_box | 0.0 | 0.0 | 1.22 |
| pipeline@1.2s | cat:fetch_table | 0.0 | 0.0 | 1.20 |
| pipeline@1.2s | cat:light | 0.0 | 0.0 | 1.22 |
| pipeline@1.2s | cat:noise | 13.3 | 6.7 | 1.20 |
| pipeline@1.2s | cat:other | 0.0 | 0.0 | – |
| pipeline@1.2s | cat:stop | 0.0 | 0.0 | 1.20 |
| pipeline@1.2s | cat:trash | 0.0 | 0.0 | 1.20 |
| pipeline@1.2s | lab_1m | 2.3 | 1.6 | 1.20 |

## Oracle errors

| id | reference | transcript | intent ref → hyp |
|---|---|---|---|
| s1_lab_1m_l03_t1 | Can you turn the lamp off? | No. Can you re can you turn the light off? | TURN_OFF_LIGHT → TURN_OFF_LIGHT |
| s1_lab_1m_b01_t1 | Fetch the pill bottle from the box. | Fetch the pale bottle from the table. | FETCH_BOX → FETCH_TABLE |
| s1_lab_1m_r05_t1 | Get rid of the waste for me. | Get rid of the waste for the same as the bottom. | THROW_TRASH → THROW_TRASH |
| s1_lab_1m_b06_t1 | I need the snack that is in the box. | I need the snack that is in the table. | FETCH_BOX → FETCH_TABLE |
| s1_lab_1m_l04_t1 | It is too bright, turn off the lights. | The problem is that it is too bright. Turn off the light. | TURN_OFF_LIGHT → TURN_OFF_LIGHT |
| s1_lab_1m_r02_t1 | Throw away the rubbish. | So it's not just throw away the rubbish. | THROW_TRASH → THROW_TRASH |
| s1_lab_1m_s05_t1 | Emergency stop. | Emergency stock. | STOP → STOP |
| s1_lab_1m_t04_t1 | Get the medicine from the table, please. | Get the medicine from table piece. | FETCH_TABLE → FETCH_TABLE |
| s1_lab_1m_s03_t1 | Halt. | Why don't we order? | STOP → UNKNOWN |
| s1_lab_1m_n05_t1 |  | Okay. You know what? You need the line at the VLSS portal. | EMPTY → UNKNOWN |
| s1_lab_1m_t01_t1 | Fetch the pill bottle from the table. | Fetch the pale bottle from the table. | FETCH_TABLE → FETCH_TABLE |
| s1_lab_1m_n01_t1 |  | Let's see how it's going to | EMPTY → UNKNOWN |
| s1_lab_1m_b03_t1 | Can you get the cup out of the box? | Can you get the cup off out of the tap box? | FETCH_BOX → FETCH_BOX |
| s1_lab_1m_c03_t1 | Done. |  | CONFIRM → EMPTY |
| s1_lab_1m_n04_t1 |  | I guess I'll stop here. | EMPTY → STOP |
| s1_lab_1m_b04_t1 | Grab the medicine from the box, please. | Grabs the medicine from the box piece. | FETCH_BOX → FETCH_BOX |
| s1_lab_1m_c04_t1 | Got it, thanks. |  | CONFIRM → EMPTY |
| s1_lab_1m_l05_t1 | Lights off, please. | Light off, please. | TURN_OFF_LIGHT → TURN_OFF_LIGHT |
| s1_lab_1m_l01_t1 | Turn off the light. | Per after lighting. Oh yeah. | TURN_OFF_LIGHT → UNKNOWN |
| s2_lab_1m_o01_t1 | What time is it? | It's very important. What time is it? | UNKNOWN → UNKNOWN |
| s2_lab_1m_b01_t1 | Fetch the pill bottle from the box. | Fashion Pell bottle for the box. | FETCH_BOX → FETCH_BOX |
| s2_lab_1m_r04_t1 | Please throw this in the trash. | Please throw this in a trash. | THROW_TRASH → THROW_TRASH |
| s2_lab_1m_r01_t1 | Take out the trash. | Um take out that trash. | THROW_TRASH → THROW_TRASH |
| s2_lab_1m_n02_t1 |  | It's just you like I don't know what happened. | EMPTY → UNKNOWN |
| s2_lab_1m_n04_t1 |  | It's generally like racy. | EMPTY → UNKNOWN |
| s2_lab_1m_c02_t1 | Thank you. | But you are calling polar. | CONFIRM → UNKNOWN |
| s2_lab_1m_b02_t1 | Bring me the bottle from the box. | Heck, bring me the bottle from the box. | FETCH_BOX → FETCH_BOX |
| s2_lab_1m_l03_t1 | Can you turn the lamp off? | Can we turn the lamp off? | TURN_OFF_LIGHT → TURN_OFF_LIGHT |
| s2_lab_1m_o06_t1 | I will be right back. | I'll have you right back. | UNKNOWN → UNKNOWN |
| s2_lab_1m_r03_t1 | Can you empty the garbage? | Can we empty the garbage? | THROW_TRASH → THROW_TRASH |
| s2_lab_1m_b04_t1 | Grab the medicine from the box, please. | Grab the Madison from the box, please. | FETCH_BOX → FETCH_BOX |
| s2_lab_1m_s01_t1 | Stop. | Stuff. | STOP → UNKNOWN |
| s2_lab_1m_b06_t1 | I need the snack that is in the box. | I need a snack that is in the box. | FETCH_BOX → FETCH_BOX |
| s2_lab_1m_c03_t1 | Done. |  | CONFIRM → EMPTY |
| s2_lab_1m_t04_t1 | Get the medicine from the table, please. | That's fine. Get a medicine from the table, please. | FETCH_TABLE → FETCH_TABLE |
| s2_lab_1m_r05_t1 | Get rid of the waste for me. | Get rid of the waist for me. | THROW_TRASH → UNKNOWN |
| s2_lab_1m_n03_t1 |  | Okay, that's a hard time. | EMPTY → UNKNOWN |
| s2_lab_1m_s05_t1 | Emergency stop. | Emergency stopped. | STOP → STOP |
| s2_lab_1m_l04_t1 | It is too bright, turn off the lights. | It is too bright. Turn up the lights. | TURN_OFF_LIGHT → TURN_OFF_LIGHT |
| s2_lab_1m_t01_t1 | Fetch the pill bottle from the table. | But fashion a pale bottle front table. | FETCH_TABLE → FETCH_TABLE |
| s2_lab_1m_c01_t1 | Okay. |  | CONFIRM → EMPTY |
| s2_lab_1m_c05_t1 | I am finished. | So I am going to finish the colour. | CONFIRM → CONFIRM |
| s2_lab_1m_s03_t1 | Halt. | Hut | STOP → UNKNOWN |
| s2_lab_1m_r02_t1 | Throw away the rubbish. | Thorough weight of rubbish. | THROW_TRASH → THROW_TRASH |
| s2_lab_1m_b03_t1 | Can you get the cup out of the box? | Can we get a card out of the box? | FETCH_BOX → FETCH_BOX |
| s2_lab_1m_n05_t1 |  | So, what's the situation? | EMPTY → UNKNOWN |
| s3_lab_1m_s05_t1 | Emergency stop. | And I said, emergency stop. | STOP → STOP |
| s3_lab_1m_c02_t1 | Thank you. |  | CONFIRM → EMPTY |
| s3_lab_1m_n04_t1 |  | So I have to tell you. | EMPTY → UNKNOWN |
| s3_lab_1m_c01_t1 | Okay. |  | CONFIRM → EMPTY |
| s3_lab_1m_c04_t1 | Got it, thanks. | I think it's just like got it. Thanks. | CONFIRM → CONFIRM |
| s3_lab_1m_s03_t1 | Halt. | It's not a good idea. | STOP → UNKNOWN |
| s3_lab_1m_l01_t1 | Turn off the light. | Turn off the lights. | TURN_OFF_LIGHT → TURN_OFF_LIGHT |
| s3_lab_1m_n05_t1 |  | I would each each kind of. | EMPTY → UNKNOWN |
| s3_lab_1m_c03_t1 | Done. | So done. | CONFIRM → CONFIRM |
| s3_lab_1m_n03_t1 |  | How was it next? | EMPTY → UNKNOWN |
| s3_lab_1m_s04_t1 | Cancel that. | And uh I'm gonna cancel that. | STOP → STOP |
| s3_lab_1m_t01_t1 | Fetch the pill bottle from the table. | Oh, that's the pill bottle from the table. | FETCH_TABLE → FETCH_TABLE |
