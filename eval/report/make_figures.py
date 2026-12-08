"""Report figures for the three evaluations (voice, gaze, voice + gaze), from their summary.json files.

    python eval/report/make_figures.py                 # -> eval/report/figures/*.png and *.svg
    python eval/report/make_figures.py --out <dir>

Which result folders are used is set in RUNS below; every number on a figure comes from them.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
RUNS = {
    "voice": REPO / "voice/eval/results/scripted_20261208_150405/summary.json",
    "gaze": REPO / "gaze/eval/results/20261208_145452/summary.json",
    "fusion": REPO / "eval/fusion/results/20261208_152834/summary.json",
}
# Reference palette (dataviz skill, palette.md), categorical slots in their fixed order; light surface.
S1, S2, S3, S4 = "#257de0", "#f47230", "#00b894", "#f2a600"
TEXT, TEXT2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
BLUE_RAMP = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

plt.rcParams.update({
    "font.family": ["Noto Sans", "DejaVu Sans"],
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.titlecolor": TEXT, "axes.titlelocation": "left",
    "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "legend.frameon": False, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.dpi": 200, "svg.fonttype": "none",
})


def load(name):
    return json.loads(RUNS[name].read_text())


def save(fig, out, name, note):
    # The note goes under everything already drawn (tick labels, axis titles), never on top of it.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bottom = min(ax.get_tightbbox(renderer).y0 for ax in fig.axes) / fig.bbox.height
    fig.text(0.01, bottom - 0.02, note, fontsize=7.5, color=TEXT2, ha="left", va="top", linespacing=1.5)
    for ext in ("png", "svg"):
        fig.savefig(out / f"{name}.{ext}", bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    print(f"  {name}.png / .svg")


def err(acc, ci):
    """Error-bar lengths (below, above) from an interval, in %."""
    lo, hi = ci if ci and ci[0] is not None else (acc, acc)
    return [max(0, 100 * (acc - lo))], [max(0, 100 * (hi - acc))]


def grouped_bars(ax, groups, series, values, cis, colors, labels_fmt="{:.0f}", ymax=105):
    """Vertical grouped bars with interval whiskers and a value on each bar."""
    n = len(series)
    width = 0.8 / n
    x = np.arange(len(groups))
    for j, (s, c) in enumerate(zip(series, colors)):
        pos = x - 0.4 + width * (j + 0.5)
        vals = [100 * values[g][s] for g in groups]
        ax.bar(pos, vals, width, color=c, label=s, edgecolor=SURFACE, linewidth=1.5, zorder=2)
        for p, g, v in zip(pos, groups, vals):
            lo, hi = err(values[g][s], cis[g][s])
            ax.errorbar(p, v, yerr=[lo, hi], color=TEXT2, linewidth=0.9, capsize=2, zorder=3)
            ax.text(p, 1.5, labels_fmt.format(v), ha="center", va="bottom", fontsize=7.5,
                    color=SURFACE if v > 12 else TEXT, zorder=4, fontweight="bold")
    ax.set_xticks(x)
    ax.set_ylim(0, ymax)
    ax.grid(axis="x", visible=False)


# ---------------------------------------------------------------- voice
def voice_intent(out):
    g = load("voice")["groups"]
    cats = [("fetch_table", "Fetch: table"), ("fetch_box", "Fetch: box"), ("light", "Light off"), ("trash", "Trash"),
            ("other", "Unrelated"), ("stop", "Stop (one word)"), ("confirm", "Confirm (one word)")]
    modes = [("oracle", "ASR only (whole clip to Parakeet)", S1), ("pipeline@0.8s", "VAD + ASR (as on the robot)", S2)]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    y = np.arange(len(cats))
    h = 0.38
    for j, (mode, label, color) in enumerate(modes):
        accs = [g[f"{mode} | cat:{c}"]["intent_acc"] for c, _ in cats]
        cis = [g[f"{mode} | cat:{c}"]["intent_acc_ci"] for c, _ in cats]
        pos = y - h / 2 + j * h
        ax.barh(pos, [100 * a for a in accs], h, color=color, label=label, edgecolor=SURFACE, linewidth=1.5)
        for p, a, ci in zip(pos, accs, cis):
            lo, hi = err(a, ci)
            ax.errorbar(100 * a, p, xerr=[lo, hi], color=TEXT2, linewidth=0.9, capsize=2)
            ax.text(1.5, p, f"{100 * a:.0f}", va="center", fontsize=7.5, color=SURFACE, fontweight="bold")
    ax.set_yticks(y, [n for _, n in cats])
    ax.invert_yaxis()
    ax.set_xlim(0, 105)
    ax.set_xlabel("Intent accuracy % (keyword rules, no LLM; whiskers: 95% bootstrap interval)")
    ax.grid(axis="y", visible=False)
    n = g["oracle"]["n"]
    ax.set_title("Voice: intent accuracy by command type", pad=26)
    ax.legend(loc="upper left", bbox_to_anchor=(0, 1.09), ncol=2, fontsize=8.5, handlelength=1.2)
    save(fig, out, "fig1_voice_intent_by_category",
         f"3 speakers x 43 takes in the lab at 0.5-1 m, {n} in all (the 15 noise-only takes are in Fig. 2); END_SILENCE = 0.8 s.\n"
         "On the robot, stop and confirm words go to the KWS keyword spotter, not to Parakeet.")


def voice_end_silence(out):
    g = load("voice")["groups"]
    xs = [0.5, 0.8, 1.2]
    keys = [f"pipeline@{x}s" for x in xs]
    panels = [
        ("Word error rate %", [100 * g[k]["wer"] for k in keys], "{:.1f}"),
        ("End-of-speech delay, s (median)", [g[k]["eos_latency_s_median"] for k in keys], "{:.2f}"),
        ("Noise-only takes given text %", [100 * g[k]["false_text_rate"] for k in keys], "{:.0f}"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(8.4, 2.9))
    for ax, (title, vals, fmt) in zip(axes, panels):
        ax.plot(xs, vals, color=S1, linewidth=2, marker="o", markersize=7,
                markeredgecolor=SURFACE, markeredgewidth=2)
        for x, v in zip(xs, vals):
            ax.annotate(fmt.format(v), (x, v), textcoords="offset points", xytext=(0, 8), ha="center",
                        fontsize=8, color=TEXT)
        ax.axvline(0.8, color=TEXT2, linewidth=0.8, linestyle=(0, (3, 3)))
        ax.set_xticks(xs, [f"{x} s" for x in xs])
        ax.set_title(title, fontsize=9.5)
        lo, hi = min(vals), max(vals)
        pad = (hi - lo) * 0.6 or 1
        ax.set_ylim(max(0, lo - pad), hi + pad)
        ax.grid(axis="x", visible=False)
    fig.suptitle("Voice: the VAD end-of-speech silence, END_SILENCE (dashed: the robot's 0.8 s)", x=0.01, ha="left",
                 fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, out, "fig2_voice_end_silence",
         f"The same {g['pipeline@0.8s']['n']} takes replayed through the robot's live VAD (1280-sample blocks); 15 noise-only takes.")


# ---------------------------------------------------------------- gaze
REGIONS = [("left", "Light switch (left)"), ("table", "Table"), ("box", "Box"), ("right", "Bin (right)")]


def gaze_confusion(out):
    s = load("gaze")
    conf = s["confusion"]
    cols = REGIONS + [("none", "No decision")]
    m = np.array([[conf.get(r, {}).get(c, 0) for c, _ in cols] for r, _ in REGIONS])
    fig, ax = plt.subplots(figsize=(5.6, 4.0))
    vmax = m.max()
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("blue", BLUE_RAMP)
    ax.imshow(m, cmap=cmap, vmin=0, vmax=vmax, aspect="auto")
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            v = m[i, j]
            ax.text(j, i, str(v), ha="center", va="center", fontsize=11, fontweight="bold" if i == j else "normal",
                    color=SURFACE if v > vmax * 0.55 else (TEXT if v else TEXT2))
    ax.set_xticks(range(len(cols)), [n for _, n in cols])
    ax.set_yticks(range(len(REGIONS)), [n for _, n in REGIONS])
    ax.set_xlabel("Region decided by the robot (2 s hold, gaze_fusion.dwell)")
    ax.set_ylabel("Region asked for")
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xticks(np.arange(-0.5, len(cols)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(REGIONS)), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2)
    ax.tick_params(which="minor", length=0)
    a = s["groups"]["all"]
    ax.set_title(f"Gaze: decisions (accuracy {100 * a['acc']:.1f}%)")
    save(fig, out, "fig3_gaze_confusion",
         f"3 people x 20 trials = {a['n']}; 15 per region. Errors are on the box, next to the table (their border was not measured on site).")


def gaze_accuracy(out):
    g = load("gaze")["groups"]
    rows = [(f"region {r}", n) for r, n in REGIONS] + [(None, None)] + \
           [(f"person p{i}", f"Person p{i}") for i in (1, 2, 3)] + [(None, None), ("all", "All")]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    labels, y = [], 0
    for key, name in rows:
        if key is None:
            y += 0.5
            continue
        s = g[key]
        lo, hi = err(s["acc"], s["acc_ci"])
        color = TEXT if key == "all" else S1
        ax.errorbar(100 * s["acc"], y, xerr=[lo, hi], fmt="o", color=color, markersize=8,
                    markeredgecolor=SURFACE, markeredgewidth=2, ecolor=TEXT2, elinewidth=1.2, capsize=3)
        ax.text(101.5, y, f"{100 * s['acc']:.0f}%  ({s['correct']}/{s['n']})", va="center", fontsize=8.5)
        labels.append((y, name))
        y += 1
    ax.set_yticks([p for p, _ in labels], [n for _, n in labels])
    ax.invert_yaxis()
    ax.set_xlim(40, 118)
    ax.set_xticks([40, 50, 60, 70, 80, 90, 100])
    ax.set_xlabel("Decision accuracy % (whiskers: 95% Wilson interval)")
    ax.grid(axis="y", visible=False)
    ax.set_title("Gaze: accuracy by region and by person")
    save(fig, out, "fig4_gaze_accuracy",
         "Natural head and eye movement, eyes calibrated per person; p3 stood further away (about 122 cm) and the face was lost in 38.6% of frames.")


# ---------------------------------------------------------------- voice + gaze
ARMS = [("voice", "Voice only", S1), ("gaze", "Gaze only", S2), ("fused", "Fused (robot's rule)", S3),
        ("fused+", "Fused+ (gaze also decides words not understood)", S4)]


def fusion_by_kind(out):
    f = load("fusion")
    acc = f["accuracy"]
    kinds = [("kind explicit", "Explicit\n(place or task said)"), ("kind deictic", "\"That one\"\n(place only by gaze)"),
             ("kind at_robot", "Looking at robot\n(see note)"), ("all", "All")]
    values = {k: {a: acc[k][a]["acc"] for a, _, _ in ARMS} for k, _ in kinds}
    cis = {k: {a: acc[k][a]["ci"] for a, _, _ in ARMS} for k, _ in kinds}
    fig, ax = plt.subplots(figsize=(8.0, 4.3))
    grouped_bars(ax, [k for k, _ in kinds], [a for a, _, _ in ARMS], values, cis, [c for _, _, c in ARMS])
    ax.set_xticklabels([f"{n}\nn = {acc[k]['voice']['n']}" for k, n in kinds], fontsize=8.5)
    ax.set_ylabel("Task accuracy % (whiskers: 95% Wilson interval)")
    handles = [matplotlib.patches.Patch(color=c, label=n) for _, n, c in ARMS]
    ax.legend(handles=handles, ncol=2, loc="upper left", bbox_to_anchor=(0, 1.17), fontsize=8.5,
              handlelength=1.2, columnspacing=1.2)
    p = f["mcnemar"]["fused vs voice (all)"]
    pd = f["mcnemar"]["fused vs voice (kind deictic)"]
    ax.set_title("Voice + gaze: task accuracy (3 people x 20 trials)", pad=40)
    save(fig, out, "fig5_fusion_by_kind",
         f"Fused vs voice only (exact McNemar): {p['fixed']} trials fixed, {p['broken']} broken, p = {p['p']:.3f}; "
         f"\"that one\": {pd['fixed']} fixed, {pd['broken']} broken, p = {pd['p']:.4f}.\n"
         "Looking at the robot, the right answer to \"Bring me that one\" is to ask (UNKNOWN). "
         "These 3 sessions had no per-person eye calibration (NOTES.md).")


def fusion_asr_effect(out):
    acc = load("fusion")["accuracy"]["all"]
    arms = [("voice", "Voice only"), ("fused", "Fused"), ("fused+", "Fused+")]
    series = [("", "ASR transcript (as heard)", S1), ("_ref", "Reference text (perfect recognition)", S2)]
    values = {a: {s: acc[a + s]["acc"] for s, _, _ in series} for a, _ in arms}
    cis = {a: {s: acc[a + s]["ci"] for s, _, _ in series} for a, _ in arms}
    fig, ax = plt.subplots(figsize=(6.0, 3.9))
    grouped_bars(ax, [a for a, _ in arms], [s for s, _, _ in series], values, cis, [c for _, _, c in series])
    ax.set_xticklabels([n for _, n in arms])
    ax.set_ylabel("Task accuracy % (whiskers: 95% Wilson interval)")
    handles = [matplotlib.patches.Patch(color=c, label=n) for _, n, c in series]
    ax.legend(handles=handles, ncol=2, loc="upper left", bbox_to_anchor=(0, 1.12), fontsize=8.5)
    ax.set_title("Voice + gaze: what speech-recognition errors cost", pad=24)
    save(fig, out, "fig6_fusion_asr_effect",
         f"The same {acc['voice']['n']} trials and gaze data; only the transcript replaced by what was actually said.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "figures")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for make in (voice_intent, voice_end_silence, gaze_confusion, gaze_accuracy, fusion_by_kind, fusion_asr_effect):
        make(args.out)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
