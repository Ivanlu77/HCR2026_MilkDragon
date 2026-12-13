# README media

These previews are generated from the project recordings in `Videos/Assets`
(the source folder is outside this repository). The original recordings are
unchanged. All GIFs loop, have no audio, use 480 px width, 8 fps and a 96-colour
palette. Long sequences retain the complete recording at 6x speed.

| Repository file | Source | Playback |
|---|---|---|
| `robot.png` | `Robot_Pic.png` | Original image |
| `full-demo.gif` | `Full_Demo.mp4` | 6x |
| `alignment.gif` | `Align_to_box.mp4` | 1x |
| `fetch-from-table.gif` | `fetch_from_table.mp4` | 1x |
| `fetch-from-box.gif` | `fetch_from_box.mp4` | 1x |
| `throw-trash.gif` | `Throw_Trash.mp4` | 1x |
| `gaze.gif` | `GazeCam.mp4` | 1x |
| `head-camera.gif` | `HeadCam.mp4` | 6x |
| `phone-app.gif` | `PhoneApp.mp4` | 1x |

To regenerate a preview with FFmpeg, replace `INPUT.mp4`, `OUTPUT.gif` and
`SPEED` (1 or 6):

```sh
ffmpeg -i INPUT.mp4 -filter_complex "setpts=(PTS-STARTPTS)/SPEED,fps=8,scale=480:-2:flags=lanczos,split[a][b];[a]palettegen=max_colors=96:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle" -an -loop 0 OUTPUT.gif
```

The app recording shows character animation and controls while disconnected;
it does not demonstrate a live robot connection.
