# Voice interaction experiments

These experiments evaluate the MilkDragon robot's wake-word detection, speaker direction estimates and offline command interpretation. The wake words are `NAILONG` (gaze selection) and `MILK_DRAGON` (spoken commands). The wake-word tests disabled downstream command recognition and used a 1 m reference distance.

| Test | Protocol | Data |
| --- | --- | --- |
| E1 Quiet detection | Three participants facing the array each spoke both wake words 20 times. The system returned to listening after each trial. | [Detection counts](wake_word_detection.csv) |
| E2 False activation | Counted the first trigger per trial in 132 similar-sounding negative trials, and all triggers in a 10-minute conversation log. | [False activation counts](false_activations.csv) |
| E3 Threshold sensitivity | Counted detector score exceedances at eight thresholds in each of two 10-minute sessions. | [Threshold counts](threshold_exceedances.csv) |
| E4 Background noise | Tested both wake words 20 times per word in white noise and music. Added 10 NAILONG trials with loud conversation behind the speaker. Background sound levels were unmeasured. | [Detection counts](wake_word_detection.csv) |
| E5 Speaker localisation | Logged 12 smoothed and calibrated estimates at a 0° reference bearing. The reported values describe bearing estimates. | [Bearing estimates](speaker_localisation.csv) |
| Offline command recognition | Tested 129 recordings from three speakers at 1 m. Compared Silero VAD (0.8 s end silence) and Parakeet TDT 0.6B int8 against manually trimmed input to the same recogniser, using keyword rules to map transcripts to intents. Gemini and DeepSeek evaluated the same 66 task transcripts separately. | [Command summary](command_recognition.csv), [per recording](command_recognition_per_recording.csv), [LLM comparison](llm_comparison.csv) |

Detection rate divides correct trials by completed positive trials. Discrete false activation rate divides negative trials that triggered by completed negative trials. Continuous false activations per hour divide the total triggers by monitored hours. Score exceedances describe threshold logging and are distinct from activation events. Frontal localisation had a mean signed error of −2.42°, a mean absolute error of 7.92°, and a root mean square error of 12.74°, using the shortest signed difference between the estimate and reference.

The completed counts come from the wake-word experiment workbook. The offline command results are logged per recording in [command_recognition_per_recording.csv](command_recognition_per_recording.csv) (manual trimming and VAD end silences of 0.5, 0.8 and 1.2 s; intents from keyword rules) and per item in [llm_comparison.csv](llm_comparison.csv). The LLM results come from one batch run of the deployed prompt with Gemini and DeepSeek; `NONE` marks a clarification or rejection. Both files omit the transcripts. The report draft listed eight conversational activations over 20 minutes, while the E2 workbook records four over 10 minutes. The CSV preserves the recorded E2 session. The E3 log also records 17 NAILONG exceedances at 0.80 and 18 at 0.85 in its second session. These counts are preserved as entered. The log does not establish the cause of that increase.

See [Ethics and data handling](ETHICS.md).
