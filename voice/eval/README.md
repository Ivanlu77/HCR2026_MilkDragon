# Voice evaluation: Silero VAD + Parakeet

How accurately the robot turns a spoken command into text, and into a task. The scripts
import the robot's own `voice_command.make_vad / make_recognizer / transcribe` and
`task_parser.parse`, so what is measured is what runs on the robot.

| File | Purpose |
|---|---|
| `manifest_from_recordings.py` | Freeze the clips the robot saved (`voice/recordings/`) into a set, paired with what it heard live |
| `run_eval.py` | Run the set through `oracle` (whole clip → Parakeet) and `pipeline` (live VAD in 1280-sample blocks → first segment → Parakeet); logs every result with code, model and machine provenance |
| `record_testset.py` | Record the scripted prompts from the reSpeaker: raw audio, 1 s silence each side, level / SNR check |
| `eval.sh` | One entry point: `check`, `record`, `status`, `run`, `score` |
| `score.py` | WER / CER / sentence error, intent accuracy, keyword recall, VAD rates, latency, speed; 95 % bootstrap intervals |
| `sets/<set>/manifest.jsonl` | Clip list with sha256 (in git) |
| `sets/<set>/refs.tsv` | Reference text, checked by ear (`verified=1`), speaker, condition (in git) |
| `data/<set>/` | Audio (not in git: shared separately) |
| `results/<set>_<stamp>/` | `run_info.json`, `results.jsonl`, `summary.md/json`, `per_utterance.tsv` (in git) |

## Sets

**`existing`**: the 53 commands saved by `voice_node` from 2026-12-01 to 2026-12-07 (136 s).
They were cut by the live VAD *before* being saved, so they measure the speech-to-text only.
`pipeline` mode on them is not meaningful: re-running the VAD on a clip with no leading
silence drops the first word. Several clips are background talk picked up after a wake word,
not commands: mark them `condition=background` in `refs.tsv`.

**`scripted`** (to record): raw audio with ~1 s silence on both sides, so the VAD is tested as well.
About 40 prompts (4 tasks × ~6 phrasings with objects, stop words, hand-over words, ~6 non-commands,
~5 noise-only clips) × speakers × conditions (quiet 1 m, lab noise 1 m, quiet 2 m).

## Recording the scripted set

`voice/eval/eval.sh` wraps everything (`check`, `record`, `status`, `run`, `score`).

```bash
voice/eval/eval.sh check                     # models, reSpeaker found, nothing else holding it
voice/eval/eval.sh record s1 quiet_1m        # 43 prompts in random order, ~10 min
voice/eval/eval.sh record s1 noise_1m        # same, with lab noise / base running
voice/eval/eval.sh record s1 quiet_2m        # same, 2 m from the mic
voice/eval/eval.sh status
voice/eval/eval.sh run scripted --end-silence 0.5 0.8 1.2
```

Speakers are anonymous ids (`s1`, `s2`, ...). Stand in front of the reSpeaker as you would face the
robot. Prompts: `sets/scripted/prompts.tsv` (category and robot state per line). A take you
misread: `e` to type what you actually said, or `r` to redo it. Quitting and rerunning the same
speaker + condition continues where it stopped.

## Reproduce

```bash
git switch eval/voice-asr                       # or: git worktree add <dir> eval/voice-asr
pip install -r voice/requirements.txt
python voice/download_models.py                 # Silero VAD + Parakeet TDT 0.6B v2 int8
# put the audio in voice/eval/data/<set>/ (run_eval checks each file's sha256 against the manifest)
python voice/eval/run_eval.py --set existing --repeat 3
python voice/eval/score.py voice/eval/results/existing_<stamp>
```

`run_eval.py --end-silence 0.5 0.8 1.2` sweeps the VAD's end-of-speech silence (robot: 0.8 s);
`--threads` sets Parakeet's threads (robot: 2). Run on the Jetson as well for its timing.

## Labelling references

Open `sets/<set>/refs.tsv`; `ref` is pre-filled with what the robot heard live. Listen to each clip,
write what was actually said (empty if nothing intelligible), set `verified=1`. `score.py` scores
only verified clips; `--include-unverified` gives draft numbers, biased towards 0 % WER.

## Notes found so far

- Decoding is deterministic for a given file, but not stable to tiny changes: with ±1 LSB of
  noise added, 16 of the 53 clips change transcript (mostly background talk and short noise; clear
  commands do not). This is why 9 clips decode differently from the live run: the live decode saw
  float samples, the saved file is 16-bit.
