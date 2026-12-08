# VAD + ASR evaluation: `scripted_20261208_142350`

- set: `scripted`, commit `a099dc4980` (dirty), sherpa-onnx 2.0.3, AMD Ryzen 7 7840HS w/ Radeon 780M Graphics, 2 ASR threads
- references checked by ear: 86/86

| group | n | WER % [95% CI] | CER % | SER % | sub/del/ins % | intent acc % [95% CI] | keyword recall % | = online % | text on silence % | decode median s | RTF |
|---|---|---|---|---|---|---|---|---|---|---|---|
| oracle | 86 | 41.4 [27.4, 58.2] | 34.7 | 53.5 | 13.1/2.2/26.1 | 77.9 [69.8, 86.0] | 74.3 | – | 70.0 (10) | 0.287 | 0.065 |
| oracle | cat:confirm | 10 | 80.0 [26.1, 136.9] | 77.9 | 60.0 | 10.0/30.0/40.0 | 50.0 [20.0, 80.0] | 41.7 | – | – (0) | 0.235 | 0.066 |
| oracle | cat:fetch_box | 12 | 19.8 [11.7, 28.9] | 14.3 | 75.0 | 15.1/1.2/3.5 | 83.3 [58.3, 100.0] | 85.7 | – | – (0) | 0.312 | 0.065 |
| oracle | cat:fetch_table | 12 | 15.5 [2.3, 32.1] | 10.6 | 33.3 | 10.7/1.2/3.6 | 100.0 [100.0, 100.0] | 100.0 | – | – (0) | 0.320 | 0.065 |
| oracle | cat:light | 10 | 34.6 [12.2, 59.6] | 26.2 | 60.0 | 17.3/0.0/17.3 | 90.0 [70.0, 100.0] | 60.0 | – | – (0) | 0.279 | 0.064 |
| oracle | cat:noise | 10 | – | – | 70.0 | –/–/– | 30.0 [10.0, 60.0] | – | – | 70.0 (10) | 0.321 | 0.064 |
| oracle | cat:other | 12 | 12.0 [0.0, 30.4] | 12.8 | 16.7 | 2.0/0.0/10.0 | 100.0 [100.0, 100.0] | – | – | – (0) | 0.277 | 0.066 |
| oracle | cat:stop | 10 | 56.2 [11.1, 138.5] | 32.1 | 50.0 | 31.2/0.0/25.0 | 70.0 [40.0, 100.0] | 64.3 | – | – (0) | 0.241 | 0.065 |
| oracle | cat:trash | 10 | 32.7 [12.8, 58.0] | 24.6 | 70.0 | 15.4/0.0/17.3 | 90.0 [70.0, 100.0] | 90.0 | – | – (0) | 0.291 | 0.065 |
| oracle | lab_1m | 86 | 41.4 [28.6, 58.1] | 34.7 | 53.5 | 13.1/2.2/26.1 | 77.9 [68.6, 87.2] | 74.3 | – | 70.0 (10) | 0.287 | 0.065 |
| pipeline@0.5s | 86 | 33.6 [23.4, 45.9] | 27.5 | 55.8 | 14.7/6.7/12.2 | 76.7 [68.6, 84.9] | 74.3 | – | 60.0 (10) | 0.154 | 0.076 |
| pipeline@0.5s | cat:confirm | 10 | 65.0 [26.3, 105.6] | 59.3 | 60.0 | 25.0/20.0/20.0 | 50.0 [20.0, 80.0] | 50.0 | – | – (0) | 0.105 | 0.080 |
| pipeline@0.5s | cat:fetch_box | 12 | 20.9 [12.4, 29.6] | 14.9 | 75.0 | 16.3/1.2/3.5 | 83.3 [58.3, 100.0] | 85.7 | – | – (0) | 0.175 | 0.069 |
| pipeline@0.5s | cat:fetch_table | 12 | 20.2 [3.4, 42.5] | 14.4 | 41.7 | 13.1/7.1/0.0 | 91.7 [75.0, 100.0] | 92.9 | – | – (0) | 0.176 | 0.073 |
| pipeline@0.5s | cat:light | 10 | 28.8 [10.0, 57.1] | 20.2 | 70.0 | 13.5/11.5/3.8 | 90.0 [70.0, 100.0] | 70.0 | – | – (0) | 0.144 | 0.078 |
| pipeline@0.5s | cat:noise | 10 | – | – | 60.0 | –/–/– | 40.0 [10.0, 70.0] | – | – | 60.0 (10) | 0.117 | 0.080 |
| pipeline@0.5s | cat:other | 12 | 18.0 [0.0, 37.5] | 15.6 | 25.0 | 14.0/2.0/2.0 | 100.0 [100.0, 100.0] | – | – | – (0) | 0.137 | 0.078 |
| pipeline@0.5s | cat:stop | 10 | 106.2 [23.5, 235.7] | 76.2 | 60.0 | 31.2/0.0/75.0 | 70.0 [40.0, 100.0] | 64.3 | – | – (0) | 0.165 | 0.076 |
| pipeline@0.5s | cat:trash | 10 | 19.2 [6.9, 37.2] | 15.6 | 60.0 | 7.7/11.5/0.0 | 80.0 [50.0, 100.0] | 80.0 | – | – (0) | 0.126 | 0.074 |
| pipeline@0.5s | lab_1m | 86 | 33.6 [23.0, 46.5] | 27.5 | 55.8 | 14.7/6.7/12.2 | 76.7 [68.6, 86.0] | 74.3 | – | 60.0 (10) | 0.154 | 0.076 |
| pipeline@0.8s | 86 | 33.9 [23.9, 46.6] | 26.6 | 53.5 | 14.4/5.3/14.2 | 73.3 [64.0, 82.6] | 70.3 | – | 60.0 (10) | 0.168 | 0.071 |
| pipeline@0.8s | cat:confirm | 10 | 95.0 [39.1, 181.2] | 84.9 | 70.0 | 25.0/20.0/50.0 | 50.0 [20.0, 80.0] | 50.0 | – | – (0) | 0.127 | 0.075 |
| pipeline@0.8s | cat:fetch_box | 12 | 20.9 [12.4, 29.8] | 14.9 | 75.0 | 16.3/1.2/3.5 | 83.3 [58.3, 100.0] | 85.7 | – | – (0) | 0.192 | 0.069 |
| pipeline@0.8s | cat:fetch_table | 12 | 17.9 [2.1, 42.0] | 12.4 | 33.3 | 10.7/7.1/0.0 | 91.7 [75.0, 100.0] | 92.9 | – | – (0) | 0.190 | 0.068 |
| pipeline@0.8s | cat:light | 10 | 26.9 [7.8, 53.0] | 19.0 | 60.0 | 11.5/11.5/3.8 | 90.0 [70.0, 100.0] | 70.0 | – | – (0) | 0.166 | 0.072 |
| pipeline@0.8s | cat:noise | 10 | – | – | 60.0 | –/–/– | 40.0 [10.0, 70.0] | – | – | 60.0 (10) | 0.116 | 0.074 |
| pipeline@0.8s | cat:other | 12 | 8.0 [0.0, 18.2] | 6.4 | 16.7 | 6.0/0.0/2.0 | 100.0 [100.0, 100.0] | – | – | – (0) | 0.186 | 0.070 |
| pipeline@0.8s | cat:stop | 10 | 131.2 [47.0, 264.3] | 90.5 | 70.0 | 37.5/6.2/87.5 | 50.0 [20.0, 80.0] | 50.0 | – | – (0) | 0.187 | 0.072 |
| pipeline@0.8s | cat:trash | 10 | 23.1 [6.2, 45.3] | 13.9 | 50.0 | 17.3/1.9/3.8 | 70.0 [40.0, 100.0] | 70.0 | – | – (0) | 0.141 | 0.072 |
| pipeline@0.8s | lab_1m | 86 | 33.9 [23.5, 48.2] | 26.6 | 53.5 | 14.4/5.3/14.2 | 73.3 [64.0, 82.6] | 70.3 | – | 60.0 (10) | 0.168 | 0.071 |
| pipeline@1.2s | 86 | 36.1 [25.0, 50.6] | 30.1 | 52.3 | 13.1/5.0/18.1 | 76.7 [68.6, 84.9] | 73.0 | – | 50.0 (10) | 0.186 | 0.070 |
| pipeline@1.2s | cat:confirm | 10 | 95.0 [41.2, 181.3] | 84.9 | 70.0 | 25.0/20.0/50.0 | 50.0 [20.0, 80.0] | 50.0 | – | – (0) | 0.140 | 0.077 |
| pipeline@1.2s | cat:fetch_box | 12 | 20.9 [13.3, 29.3] | 14.6 | 75.0 | 16.3/1.2/3.5 | 83.3 [58.3, 100.0] | 85.7 | – | – (0) | 0.200 | 0.070 |
| pipeline@1.2s | cat:fetch_table | 12 | 19.0 [2.5, 41.5] | 13.9 | 41.7 | 11.9/7.1/0.0 | 91.7 [75.0, 100.0] | 92.9 | – | – (0) | 0.202 | 0.070 |
| pipeline@1.2s | cat:light | 10 | 25.0 [7.1, 47.8] | 17.3 | 60.0 | 11.5/1.9/11.5 | 100.0 [100.0, 100.0] | 70.0 | – | – (0) | 0.198 | 0.068 |
| pipeline@1.2s | cat:noise | 10 | – | – | 50.0 | –/–/– | 50.0 [20.0, 80.0] | – | – | 50.0 (10) | 0.113 | 0.072 |
| pipeline@1.2s | cat:other | 12 | 4.0 [0.0, 12.0] | 3.2 | 8.3 | 4.0/0.0/0.0 | 100.0 [100.0, 100.0] | – | – | – (0) | 0.184 | 0.068 |
| pipeline@1.2s | cat:stop | 10 | 118.8 [27.7, 262.6] | 83.3 | 60.0 | 25.0/6.2/87.5 | 60.0 [30.0, 90.0] | 64.3 | – | – (0) | 0.195 | 0.073 |
| pipeline@1.2s | cat:trash | 10 | 30.8 [8.3, 56.6] | 25.4 | 60.0 | 11.5/9.6/9.6 | 70.0 [40.0, 90.0] | 70.0 | – | – (0) | 0.190 | 0.070 |
| pipeline@1.2s | lab_1m | 86 | 36.1 [24.5, 50.8] | 30.1 | 52.3 | 13.1/5.0/18.1 | 76.7 [67.4, 86.0] | 73.0 | – | 50.0 (10) | 0.186 | 0.070 |

| pipeline group | no segment % | >1 segment % | end-of-speech latency median s |
|---|---|---|---|
| pipeline@0.5s | 3.5 | 5.8 | 0.51 |
| pipeline@0.5s | cat:confirm | 10.0 | 10.0 | 0.50 |
| pipeline@0.5s | cat:fetch_box | 0.0 | 0.0 | 0.50 |
| pipeline@0.5s | cat:fetch_table | 0.0 | 0.0 | 0.51 |
| pipeline@0.5s | cat:light | 0.0 | 10.0 | 0.52 |
| pipeline@0.5s | cat:noise | 20.0 | 20.0 | 0.52 |
| pipeline@0.5s | cat:other | 0.0 | 8.3 | 0.52 |
| pipeline@0.5s | cat:stop | 0.0 | 0.0 | 0.50 |
| pipeline@0.5s | cat:trash | 0.0 | 0.0 | 0.50 |
| pipeline@0.5s | lab_1m | 3.5 | 5.8 | 0.51 |
| pipeline@0.8s | 3.5 | 4.7 | 0.82 |
| pipeline@0.8s | cat:confirm | 10.0 | 10.0 | 0.82 |
| pipeline@0.8s | cat:fetch_box | 0.0 | 0.0 | 0.80 |
| pipeline@0.8s | cat:fetch_table | 0.0 | 0.0 | 0.82 |
| pipeline@0.8s | cat:light | 0.0 | 10.0 | 0.81 |
| pipeline@0.8s | cat:noise | 20.0 | 20.0 | 0.81 |
| pipeline@0.8s | cat:other | 0.0 | 0.0 | 0.82 |
| pipeline@0.8s | cat:stop | 0.0 | 0.0 | 0.81 |
| pipeline@0.8s | cat:trash | 0.0 | 0.0 | 0.82 |
| pipeline@0.8s | lab_1m | 3.5 | 4.7 | 0.82 |
| pipeline@1.2s | 3.5 | 2.3 | 1.22 |
| pipeline@1.2s | cat:confirm | 10.0 | 10.0 | 1.20 |
| pipeline@1.2s | cat:fetch_box | 0.0 | 0.0 | 1.22 |
| pipeline@1.2s | cat:fetch_table | 0.0 | 0.0 | 1.21 |
| pipeline@1.2s | cat:light | 0.0 | 0.0 | 1.22 |
| pipeline@1.2s | cat:noise | 20.0 | 10.0 | 1.20 |
| pipeline@1.2s | cat:other | 0.0 | 0.0 | – |
| pipeline@1.2s | cat:stop | 0.0 | 0.0 | – |
| pipeline@1.2s | cat:trash | 0.0 | 0.0 | – |
| pipeline@1.2s | lab_1m | 3.5 | 2.3 | 1.22 |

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
