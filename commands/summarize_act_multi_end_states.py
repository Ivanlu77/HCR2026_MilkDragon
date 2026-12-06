"""Summarize each episode's final measured state/action into task-specific ranges."""

from __future__ import annotations

import argparse
import hashlib
import html
import json
from pathlib import Path


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def summarize(dataset):
    import numpy as np
    import pandas as pd

    dataset = Path(dataset).resolve()
    info_path = dataset / "meta/info.json"
    info = json.loads(info_path.read_text())
    files = sorted(dataset.glob("data/chunk-*/file-*.parquet"))
    if not files:
        raise ValueError(f"No data parquet files under {dataset}")
    columns = ["episode_index", "frame_index", "index", "task_index", "task_complete", "stage_index",
               "observation.state", "action"]
    data = pd.concat([pd.read_parquet(path, columns=columns) for path in files], ignore_index=True)
    data = data.sort_values(["episode_index", "frame_index"])
    if data.duplicated(["episode_index", "frame_index"]).any():
        raise ValueError("Duplicate episode/frame keys in dataset")
    if len(data) != info["total_frames"] or data.episode_index.nunique() != info["total_episodes"]:
        raise ValueError("Dataset frame/episode totals do not match metadata")
    grouped = data.groupby("episode_index", sort=True)
    if (grouped.task_index.nunique() != 1).any():
        raise ValueError("An episode contains multiple task indices")
    if (grouped.frame_index.min() != 0).any() or (grouped.frame_index.max()+1 != grouped.size()).any():
        raise ValueError("An episode's frame indices are not contiguous from zero")
    ends = grouped.tail(1).copy()
    starts = grouped.head(1)
    names = {key: info["features"][key]["names"] for key in ("observation.state", "action")}
    for key, joint_names in names.items():
        if not joint_names or len(set(joint_names)) != len(joint_names):
            raise ValueError(f"Invalid joint names for {key}")
        for values in ends[key]:
            if len(values) != len(joint_names) or not np.isfinite(values).all():
                raise ValueError(f"Invalid final {key} vector")
    task_table = pd.read_parquet(dataset / "meta/tasks.parquet").reset_index()
    task_names = {int(row.task_index): str(row.task) for row in task_table.itertuples()}

    def statistics(matrix):
        return {"min": matrix.min(0).tolist(), "max": matrix.max(0).tolist(),
                "mean": matrix.mean(0).tolist(), "std": matrix.std(0).tolist(),
                "median": np.median(matrix, axis=0).tolist(),
                "q01": np.quantile(matrix, .01, axis=0).tolist(),
                "q99": np.quantile(matrix, .99, axis=0).tolist()}

    tasks = {}
    for index, rows in ends.groupby("task_index", sort=True):
        index = int(index)
        state = np.stack(rows["observation.state"]).astype(float)
        action = np.stack(rows["action"]).astype(float)
        first_state = np.stack(starts[starts.task_index.eq(index)]["observation.state"]).astype(float)
        episode_ids = rows.episode_index.tolist()
        tasks[str(index)] = {
            "task_index": index, "task_name": task_names[index], "episode_count": len(rows),
            "episode_indices": [int(value) for value in episode_ids],
            "endpoints_task_complete_true": int(rows.task_complete.sum()),
            "episodes_with_completion_label": int(grouped.task_complete.any().loc[episode_ids].sum()),
            "final_stage_counts": {str(int(key)): int(value) for key, value in rows.stage_index.value_counts().items()},
            "initial_states_inside_unpadded_end_range": int(np.all(
                (first_state >= state.min(0)) & (first_state <= state.max(0)), axis=1).sum()),
            "state": statistics(state), "action": statistics(action),
        }
    endpoints = []
    for _, row in ends.iterrows():
        endpoints.append({"episode_index": int(row["episode_index"]), "task_index": int(row["task_index"]),
                          "frame_index": int(row["frame_index"]), "index": int(row["index"]),
                          "task_complete": bool(row["task_complete"]), "stage_index": int(row["stage_index"]),
                          "state": [float(value) for value in row["observation.state"]],
                          "action": [float(value) for value in row["action"]]})
    return {
        "format": "act_multi_end_state_ranges_v1", "source_dataset": str(dataset),
        "selection": "one final recorded frame (maximum frame_index) per episode; all episodes included",
        "total_episodes": len(ends), "total_frames": len(data), "fps": info["fps"],
        "state_names": names["observation.state"], "action_names": names["action"],
        "runtime_feature": "observation.state", "runtime_bounds": "per-task full minimum/maximum; no outlier trimming",
        "source_files": [{"path": str(path.relative_to(dataset)), "sha256": _sha256(path)}
                         for path in [info_path, dataset / "meta/tasks.parquet", *files]],
        "tasks": tasks, "episode_endpoints": endpoints,
    }


def write_report(summary, path):
    sections = []
    for task in summary["tasks"].values():
        rows = []
        for i, name in enumerate(summary["state_names"]):
            a = summary["action_names"].index(name)
            rows.append("<tr><td>" + html.escape(name) + "</td>" + "".join(
                f"<td>{value:.4f}</td>" for value in (
                    task["state"]["min"][i], task["state"]["max"][i], task["state"]["median"][i],
                    task["action"]["min"][a], task["action"]["max"][a])) + "</tr>")
        sections.append(f"<h2>Task {task['task_index']}: {html.escape(task['task_name'])}</h2>"
                        f"<p>{task['episode_count']} episode endpoints; "
                        f"{task['episodes_with_completion_label']} episodes contain a completion label. "
                        f"{task['initial_states_inside_unpadded_end_range']} starting poses also fall inside this end range.</p>"
                        "<table><thead><tr><th>Joint</th><th>State min</th><th>State max</th><th>State median</th>"
                        "<th>Action min</th><th>Action max</th></tr></thead><tbody>" + "".join(rows) + "</tbody></table>")
    Path(path).write_text("<!doctype html><html lang='en'><meta charset='utf-8'><title>ACT Multi end-state ranges</title>"
                          "<style>body{font:15px system-ui;margin:32px;max-width:1200px;color:#182536}"
                          "table{border-collapse:collapse;width:100%;margin-bottom:32px}th,td{padding:8px;border:1px solid #ccd4df}"
                          "td:not(:first-child){text-align:right;font-variant-numeric:tabular-nums}th{background:#edf2f8}</style>"
                          f"<h1>ACT Multi end-state ranges</h1><p>{summary['total_episodes']} episodes; "
                          f"{summary['total_frames']} frames. One final recorded frame per episode, grouped by task. "
                          "All endpoints are included; no outliers are removed. These empirical ranges are not physical joint limits.</p>"
                          "<p>Runtime checks measured state against state min/max plus configured margins. "
                          "Completion-head confirmation is also required. Final frames follow the annotated completion event; "
                          "their own task_complete labels may be false.</p>" + "".join(sections) + "</html>")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summary = summarize(args.dataset)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    write_report(summary, args.output.with_suffix(".html"))
    print(f"Summarized {summary['total_episodes']} endpoints into {args.output}")
    for task in summary["tasks"].values():
        print(f"task_index={task['task_index']}: {task['episode_count']} endpoints; "
              f"{task['initial_states_inside_unpadded_end_range']} initial states also inside end range")


if __name__ == "__main__":
    main()
