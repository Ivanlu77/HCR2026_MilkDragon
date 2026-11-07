"""How well can recorded targets be told apart? For each labelled target: where the head and the eyes pointed and
how steadily; then a nearest-centre classifier scored on recordings it wasn't trained on, using the head alone and
head + eyes (640x360 iris vs full-resolution iris).

    python analyze.py data/<session>.jsonl [more.jsonl ...]

Angles are "facing" angles in degrees: 0 is toward the camera, positive is the person's left and up. Eye angles
are uncalibrated; a constant offset doesn't matter here because each target's centre is learned from the data.
"""
import json
import sys
from collections import Counter, defaultdict

import numpy as np

from eyes import from_head_angles
from head_pose import facing_angles

PATHS = {"head only": None, "head + eyes (640x360)": "eyes_lowres", "head + eyes (full resolution)": "eyes_fullres"}
VOTE_FRAMES = 15  # about half a second


def direction(row, eyes_key):
    R = np.array(row["head_R"])
    if eyes_key is None:
        return np.array(facing_angles(R[:, 2]))
    yaw, pitch = np.mean(list(row[eyes_key].values()), axis=0)
    return np.array(facing_angles(R @ from_head_angles(yaw, pitch)))


def load(paths):
    rows = []
    for i, path in enumerate(paths):
        with open(path) as f:
            for line in f:
                row = json.loads(line)
                row["segment"] = (i, row["segment"])  # recordings are numbered per file
                rows.append(row)
    return rows


def splits(rows):
    """Leave one recording out when every target has at least two; otherwise train on the first half of each
    recording and test on the second."""
    segments = defaultdict(set)
    for r in rows:
        segments[r["label"]].add(r["segment"])
    if all(len(s) >= 2 for s in segments.values()):
        for seg in sorted({r["segment"] for r in rows}):
            yield [r for r in rows if r["segment"] != seg], [r for r in rows if r["segment"] == seg]
        return
    by_segment = defaultdict(list)
    for r in rows:
        by_segment[r["segment"]].append(r)
    train, test = [], []
    for seg_rows in by_segment.values():
        train += seg_rows[: len(seg_rows) // 2]
        test += seg_rows[len(seg_rows) // 2:]
    yield train, test


def accuracy(rows, key):
    """(per-frame accuracy, accuracy of a majority vote over ~0.5 s windows)."""
    frames = [0, 0]
    windows = [0, 0]
    for train, test in splits(rows):
        labels = sorted({r["label"] for r in train})
        centres = np.array([np.mean([direction(r, key) for r in train if r["label"] == lab], axis=0) for lab in labels])
        by_segment = defaultdict(list)
        for r in test:
            guess = labels[int(np.argmin(((centres - direction(r, key)) ** 2).sum(1)))]
            by_segment[r["segment"]].append((guess, r["label"]))
            frames[0] += guess == r["label"]
            frames[1] += 1
        for pairs in by_segment.values():
            for i in range(0, len(pairs) - VOTE_FRAMES + 1, VOTE_FRAMES):
                chunk = pairs[i:i + VOTE_FRAMES]
                windows[0] += Counter(g for g, _ in chunk).most_common(1)[0][0] == chunk[0][1]
                windows[1] += 1
    return frames[0] / max(frames[1], 1), windows[0] / max(windows[1], 1)


def main(paths):
    rows = load(paths)
    labels = sorted({r["label"] for r in rows})
    print(f"{len(rows)} frames, {len(labels)} targets, {len({r['segment'] for r in rows})} recordings\n")

    for name, key in PATHS.items():
        print(f"== {name} ==")
        centres, spreads = [], []
        for lab in labels:
            d = np.array([direction(r, key) for r in rows if r["label"] == lab])
            centres.append(d.mean(0))
            spreads.append(d.std(0))
            print(f"  {lab:<14} left/right {d[:, 0].mean():+6.1f}° ±{d[:, 0].std():4.1f}   up/down {d[:, 1].mean():+6.1f}° ±{d[:, 1].std():4.1f}   ({len(d)} frames)")
        if len(labels) > 1:
            c = np.array(centres)
            gaps = np.sqrt(((c[:, None] - c[None]) ** 2).sum(-1))[np.triu_indices(len(c), 1)]
            noise = float(np.sqrt((np.array(spreads) ** 2).sum(1).mean()))
            per_frame, per_window = accuracy(rows, key)
            print(f"  Smallest gap between targets {gaps.min():.1f}°, spread within a target {noise:.1f}°, ratio {gaps.min() / max(noise, 1e-6):.1f}")
            print(f"  Classifier accuracy: per frame {per_frame:.0%}, 0.5 s vote {per_window:.0%}")
        print()

    refined = [all(r["refined"].values()) for r in rows]
    print(f"Frames with the full-resolution iris found in both eyes: {np.mean(refined):.0%}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1:])
