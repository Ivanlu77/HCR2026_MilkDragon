"""How well can recorded targets be told apart? For each labelled target: where the head and the eyes pointed and
how steadily; then a nearest-centre classifier scored on recordings it wasn't trained on, using the head alone and
head + eyes (640x480 iris vs full-resolution iris).

    python analyze.py data/<session>.jsonl [more.jsonl ...]

When labels are region ids or names from field.json (left, table, box, right), it also scores the
geometric field model, which needs no training data, and replays the whole live decision (eye/head choice,
smoothing, hysteresis, dwell) frame by frame, before and after the anti-jitter changes, counting how often the
reported table changed during a recording where it should have stayed put:

    python analyze.py [--field field.json] data/<session>.jsonl

Recordings from the old three-table layout: left and right (and their old names "Left table", "Right table")
still map to the same regions. "middle" covered both table and box, so those recordings cannot be scored.

Angles are "facing" angles in degrees: 0 is toward the camera, positive is the person's left and up. Eye angles
are uncalibrated; a constant offset doesn't matter here because each target's centre is learned from the data.
"""
import argparse
import glob
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from eyes import EYES, EyeModel, Gaze, GazeSmoother, IrisFusion, from_head_angles
from field import DEFAULT_PATH as FIELD_PATH, Field, RaySelector, TargetTracker
from head_pose import HeadPose, PoseSmoother, facing_angles

# Labels from the old three-table layout that still name a region; "middle" has no single region now.
OLD_LABELS = {"Left table": "left", "Right table": "right"}
PATHS = {"head only": None, "head + eyes (640x480)": "eyes_lowres", "head + eyes (full resolution)": "eyes_fullres"}
VOTE_FRAMES = 15  # about half a second


def direction(row, eyes_key):
    R = np.array(row["head_R"])
    if eyes_key is None:
        return np.array(facing_angles(R[:, 2]))
    yaw, pitch = np.mean(list(row[eyes_key].values()), axis=0)
    return np.array(facing_angles(R @ from_head_angles(yaw, pitch)))


def load(paths):
    """(rows with a face, Counter of frames per label where the face was lost, every row of each file in time
    order including lost ones, for replay)."""
    rows, lost, files = [], Counter(), []
    for i, path in enumerate(paths):
        stream = []
        with open(path) as f:
            for line in f:
                row = json.loads(line)
                row["segment"] = (i, row["segment"])  # recordings are numbered per file
                stream.append(row)
                if row.get("lost"):
                    lost[row["label"]] += 1
                    continue
                rows.append(row)
        files.append(sorted(stream, key=lambda r: r["t"]))
    return rows, lost, files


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


def camera_ray(row, eyes_key, eye_pitch=None):
    """The ray the live classifier would use, in the camera frame. Eye angles get the calibration offsets that were
    in effect while recording subtracted, when the recording has them. eye_pitch replaces the eyes' vertical angle,
    as live does with use_eye_pitch false."""
    R, origin = np.array(row["head_R"]), np.array(row["head_pos"])
    if eyes_key is None:
        return origin, R[:, 2]
    offsets = row.get("eye_offsets", {}).get(eyes_key, {})
    angles = [np.subtract(a, offsets.get(name, (0, 0))) for name, a in row[eyes_key].items()]
    yaw, pitch = np.mean(angles, axis=0)
    return origin, R @ from_head_angles(yaw, pitch if eye_pitch is None else eye_pitch)


def label_ids(fld):
    """Recording label -> region id: field.json ids and names, plus the old labels that still apply."""
    ids = {t.id: t.id for t in fld.tables} | {t.name: t.id for t in fld.tables}
    return ids | {k: v for k, v in OLD_LABELS.items() if v in ids}


def field_report(rows, fld):
    """Accuracy of the geometric region classifier on frames whose label names a region."""
    ids = label_ids(fld)
    rows = [r for r in rows if r["label"] in ids]
    if not rows:
        return
    print("== Field model (no training data) ==")
    uncalibrated = sum(not r.get("calibrated") for r in rows)
    if uncalibrated:
        print(f"  Note: {uncalibrated}/{len(rows)} frames were recorded with uncalibrated eyes; the 'head + eyes' rows below carry a fixed offset")
    for name, key in PATHS.items():
        confusion = defaultdict(Counter)
        for r in rows:
            fld.set_facing(r.get("facing_deg", fld.home_facing))  # older recordings: robot at home
            if r.get("up_cam"):
                fld.set_up(r["up_cam"])  # the camera's tilt as measured while recording
            o, d = camera_ray(r, key, None if fld.classifier.get("use_eye_pitch", False) else 0.0)
            o, d = fld.point_to_field(o), fld.dir_to_field(d)
            if key is None:
                d = fld.amplify_head(o, d)
            guess, _ = fld.classify(o, d)
            confusion[ids[r["label"]]][guess or "none"] += 1
        right = sum(c[t] for t, c in confusion.items())
        print(f"  {name}: per frame {right / len(rows):.0%}")
        for t, c in sorted(confusion.items()):
            print(f"    {t:<7} -> " + ", ".join(f"{g} {n}" for g, n in c.most_common()))
    # Heads turn only part of the way to a target; see which head_yaw_gain fits this person best.
    rays = []
    for r in rows:
        fld.set_facing(r.get("facing_deg", fld.home_facing))
        if r.get("up_cam"):
            fld.set_up(r["up_cam"])
        o, d = camera_ray(r, None)
        rays.append((fld.point_to_field(o), fld.dir_to_field(d), ids[r["label"]]))
    scores = {g: np.mean([fld.classify(o, fld.amplify_head(o, d, g))[0] == lab for o, d, lab in rays])
              for g in (1.0, 1.2, 1.3, 1.5, 1.7, 2.0)}
    best = max(scores, key=scores.get)
    print("  Head-only accuracy by head_yaw_gain: " + ", ".join(f"{g} {v:.0%}" for g, v in scores.items())
          + f" (current {fld.classifier.get('head_yaw_gain', 1.0)}, best {best})")
    print()


# The live decision with and without the anti-jitter steps. Both use the current classifier (horizontal direction
# only); the earlier one, which followed the ray in 3D and dropped rays that reached the floor, is gone.
REPLAYS = {
    "Without anti-jitter (eye pitch used, iris sources switched, no median, no hysteresis)": dict(fuse=False, classifier={
        "use_eye_pitch": True, "hysteresis_deg": 0, "eyes_hysteresis_deg": 0}),
    "Current": dict(fuse=True, classifier={}),
}


def replay(files, fld, fuse, classifier):
    """Run each file's frames, lost ones included, through the live pipeline from the recorded head pose and eye
    angles, as gaze.py does frame by frame. Returns {label: [reported table per frame] per recording} and the
    share of face frames that used the eyes."""
    f = Field(fld.cfg)
    f.classifier = {**f.classifier, **classifier}
    eye_pitch = None if f.classifier.get("use_eye_pitch", False) else 0.0
    model = EyeModel(Path(__file__).parent / "models" / "canonical_face_model.obj", np.eye(3))
    out, eye_frames = defaultdict(list), [0, 0]
    for stream in files:
        # Live keeps these across recordings within a session; the tracker restarts per recording so each one
        # is scored on its own.
        fusion, smooth, head_smooth, selector = IrisFusion(), GazeSmoother(), PoseSmoother(), RaySelector(f.classifier)
        segment, tracker, answers = None, None, None
        for r in stream:
            if r["segment"] != segment:
                segment, tracker, answers = r["segment"], TargetTracker(f), []
                out[r["label"]].append(answers)
            if r.get("lost"):
                fusion.reset()
                smooth(None)
                head_smooth(None)
                answers.append(tracker.update(r["t"])["table"])
                continue
            f.set_facing(r.get("facing_deg", f.home_facing))
            if r.get("up_cam"):
                f.set_up(r["up_cam"])
            R, pos = np.array(r["head_R"]), np.array(r["head_pos"])
            head = head_smooth(HeadPose(R, pos, "stereo", r.get("scale", 1.0)))
            offsets = r.get("eye_offsets", {}).get("eyes_fullres", {})
            model.offsets = {name: np.array(offsets.get(name, (0.0, 0.0))) for name in EYES}
            if fuse:
                for name in EYES:
                    if "eyes_fused" in r and name in r["eyes_fused"]:  # what live fed the median
                        fusion.recent[name].append(np.array(r["eyes_fused"][name]))
                    elif name in r["eyes_lowres"]:
                        fusion.update(name, r["eyes_lowres"][name], r["eyes_fullres"][name] if r["refined"].get(name) else None)
                raw = fusion.filtered()
            else:
                raw = {n: np.array(a) for n, a in r["eyes_fullres"].items()}
            gaze = None
            if raw:
                g = model.gaze_from_angles(HeadPose(R, pos, "stereo"), raw, eye_pitch)
                gaze = smooth(Gaze(pos, g.direction, g.eyes))
            head_yaw = float(np.degrees(np.arctan2(R[0, 2], -R[2, 2])))
            use_eyes = selector.update(head_yaw, gaze.eyes if gaze else None)
            eye_frames[0] += use_eyes
            eye_frames[1] += 1
            o, d, src = (gaze.origin, gaze.direction, "gaze") if use_eyes else (head.position, head.forward, "head")
            answers.append(tracker.update(r["t"], o, d, src)["table"])
    return out, eye_frames[0] / max(eye_frames[1], 1)


def replay_report(files, fld):
    ids = label_ids(fld)
    files =[[r for r in stream if r["label"] in ids and (r.get("lost") or "eyes_lowres" in r)] for stream in files]
    files = [stream for stream in files if stream]
    if not files:
        return
    print("== Frame-by-frame replay of the live pipeline (what the page shows, lost-face frames included) ==")
    for name, opts in REPLAYS.items():
        result, eye_share = replay(files, fld, **opts)
        print(f"  {name}: eyes used in {eye_share:.0%} of frames")
        for label, segments in sorted(result.items()):
            # Scored from the first answer on: each replayed recording starts cold and needs dwell_frames first,
            # which the live page, running all along, doesn't.
            segments = [seg[next((k for k, a in enumerate(seg) if a is not None), len(seg)):] for seg in segments]
            frames = [a for seg in segments for a in seg] or [None]
            right = np.mean([a == ids[label] for a in frames])
            none = np.mean([a is None for a in frames])
            flips = [sum(a != b for a, b in zip(seg, seg[1:])) for seg in segments]
            print(f"    {label:<7} correct {right:4.0%}, no answer {none:4.0%}, answer flips per recording {'/'.join(map(str, flips))}")
    print()


def main(paths, fld=None):
    rows, lost, files = load(paths)
    labels = sorted({r["label"] for r in rows})
    print(f"{len(rows)} frames, {len(labels)} targets, {len({r['segment'] for r in rows})} recordings")
    if lost:
        found = Counter(r["label"] for r in rows)
        print("Frames with the face lost (left out of the statistics below): " + ", ".join(
            f"{lab} {n}/{n + found[lab]} ({n / (n + found[lab]):.0%})" for lab, n in sorted(lost.items())))
    print()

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

    if fld is not None:
        field_report(rows, fld)
        replay_report(files, fld)

    refined = [all(r["refined"].values()) for r in rows]
    print(f"Frames with the full-resolution iris found in both eyes: {np.mean(refined):.0%}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="*", help="recorded .jsonl files (default: everything in data/)")
    ap.add_argument("--field", default=str(FIELD_PATH), help="test field layout")
    args = ap.parse_args()
    paths = args.paths or sorted(glob.glob(str(Path(__file__).parent / "data" / "*.jsonl")))
    if not paths:
        ap.error("no recordings in data/; record some on the page first")
    print("Analysing: " + ", ".join(Path(p).name for p in paths))
    main(paths, Field.load(args.field))
