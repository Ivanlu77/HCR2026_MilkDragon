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
    "font.family": ["Noto Sans CJK SC", "Noto Sans CJK JP", "DejaVu Sans"],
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
    cats = [("fetch_table", "取物：桌子"), ("fetch_box", "取物：箱子"), ("light", "关灯"), ("trash", "扔垃圾"),
            ("other", "无关句子"), ("stop", "停止（单词）"), ("confirm", "确认词（单词）")]
    modes = [("oracle", "仅 ASR（整段送 Parakeet）", S1), ("pipeline@0.8s", "VAD + ASR（机器人实际流程）", S2)]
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
    ax.set_xlabel("意图正确率 %（关键词规则，不用 LLM；须线为 95% bootstrap 区间）")
    ax.grid(axis="y", visible=False)
    n = g["oracle"]["n"]
    ax.set_title("语音：各类指令的意图正确率", pad=26)
    ax.legend(loc="upper left", bbox_to_anchor=(0, 1.09), ncol=2, fontsize=8.5, handlelength=1.2)
    save(fig, out, "fig1_voice_intent_by_category",
         f"3 名说话人 × 43 条，实验室环境 0.5–1 m，共 {n} 条（纯噪声段 15 条见图 2）；VAD 静音阈值 END_SILENCE = 0.8 s。\n"
         "停止词和确认词在机器人上由 KWS 关键词检测处理，不经过 Parakeet。")


def voice_end_silence(out):
    g = load("voice")["groups"]
    xs = [0.5, 0.8, 1.2]
    keys = [f"pipeline@{x}s" for x in xs]
    panels = [
        ("词错误率 WER %", [100 * g[k]["wer"] for k in keys], "{:.1f}"),
        ("说完到出结果的延迟 s（中位数）", [g[k]["eos_latency_s_median"] for k in keys], "{:.2f}"),
        ("纯噪声段被转出文字 %", [100 * g[k]["false_text_rate"] for k in keys], "{:.0f}"),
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
    fig.suptitle("语音：VAD 静音阈值 END_SILENCE 的取舍（虚线 = 机器人当前值 0.8 s）", x=0.01, ha="left",
                 fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, out, "fig2_voice_end_silence",
         f"同一批 {g['pipeline@0.8s']['n']} 条录音，按机器人的实时 VAD 流程（1280 样本一块）重放；纯噪声段 15 条。")


# ---------------------------------------------------------------- gaze
REGIONS = [("left", "灯开关（左）"), ("table", "桌子"), ("box", "箱子"), ("right", "垃圾桶（右）")]


def gaze_confusion(out):
    s = load("gaze")
    conf = s["confusion"]
    cols = REGIONS + [("none", "无判定")]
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
    ax.set_xlabel("机器人判定的区域（注视 2 s，gaze_fusion.dwell）")
    ax.set_ylabel("要求看的区域")
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xticks(np.arange(-0.5, len(cols)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(REGIONS)), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2)
    ax.tick_params(which="minor", length=0)
    a = s["groups"]["all"]
    ax.set_title(f"视线：判定混淆矩阵（总正确率 {100 * a['acc']:.1f}%）")
    save(fig, out, "fig3_gaze_confusion",
         f"3 人 × 20 次 = {a['n']} 次；每个区域 15 次。错误集中在箱子（与桌子相邻，桌/箱分界未实测）。")


def gaze_accuracy(out):
    g = load("gaze")["groups"]
    rows = [(f"region {r}", n) for r, n in REGIONS] + [(None, None)] + \
           [(f"person p{i}", f"被试 p{i}") for i in (1, 2, 3)] + [(None, None), ("all", "总体")]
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
    ax.set_xlabel("判定正确率 %（须线为 95% Wilson 区间）")
    ax.grid(axis="y", visible=False)
    ax.set_title("视线：按区域和被试的判定正确率")
    save(fig, out, "fig4_gaze_accuracy",
         "自然转头 + 眼动，每人开始前做眼睛标定；p3 站得更远（约 122 cm），38.6% 的帧丢失人脸。")


# ---------------------------------------------------------------- voice + gaze
ARMS = [("voice", "只用语音", S1), ("gaze", "只用视线", S2), ("fused", "融合（机器人现规则）", S3),
        ("fused+", "融合+（视线也决定未听懂的话）", S4)]


def fusion_by_kind(out):
    f = load("fusion")
    acc = f["accuracy"]
    kinds = [("kind explicit", "明确指令\n（说了地点/任务）"), ("kind deictic", "“那个”类请求\n（地点只靠视线）"),
             ("kind at_robot", "看着机器人说\n（正确应答见注）"), ("all", "总体")]
    values = {k: {a: acc[k][a]["acc"] for a, _, _ in ARMS} for k, _ in kinds}
    cis = {k: {a: acc[k][a]["ci"] for a, _, _ in ARMS} for k, _ in kinds}
    fig, ax = plt.subplots(figsize=(8.0, 4.3))
    grouped_bars(ax, [k for k, _ in kinds], [a for a, _, _ in ARMS], values, cis, [c for _, _, c in ARMS])
    ax.set_xticklabels([f"{n}\nn = {acc[k]['voice']['n']}" for k, n in kinds], fontsize=8.5)
    ax.set_ylabel("任务正确率 %（须线为 95% Wilson 区间）")
    handles = [matplotlib.patches.Patch(color=c, label=n) for _, n, c in ARMS]
    ax.legend(handles=handles, ncol=4, loc="upper left", bbox_to_anchor=(0, 1.13), fontsize=8.5,
              handlelength=1.2, columnspacing=1.2)
    p = f["mcnemar"]["fused vs voice (all)"]
    pd = f["mcnemar"]["fused vs voice (kind deictic)"]
    ax.set_title("语音 + 视线：任务正确率（3 人 × 20 次）", pad=28)
    save(fig, out, "fig5_fusion_by_kind",
         f"融合 vs 只用语音（McNemar 精确检验）：总体纠正 {p['fixed']} 次、弄错 {p['broken']} 次，p = {p['p']:.3f}；"
         f"“那个”类纠正 {pd['fixed']}、弄错 {pd['broken']}，p = {pd['p']:.4f}。\n"
         "看着机器人说的 4 条中，“Bring me that one” 的正确应答是反问（UNKNOWN）。"
         "这 3 组未做每人眼睛标定（见 NOTES.md）。")


def fusion_asr_effect(out):
    acc = load("fusion")["accuracy"]["all"]
    arms = [("voice", "只用语音"), ("fused", "融合"), ("fused+", "融合+")]
    series = [("", "ASR 转写（实际）", S1), ("_ref", "参考文本（假设识别全对）", S2)]
    values = {a: {s: acc[a + s]["acc"] for s, _, _ in series} for a, _ in arms}
    cis = {a: {s: acc[a + s]["ci"] for s, _, _ in series} for a, _ in arms}
    fig, ax = plt.subplots(figsize=(6.0, 3.9))
    grouped_bars(ax, [a for a, _ in arms], [s for s, _, _ in series], values, cis, [c for _, _, c in series])
    ax.set_xticklabels([n for _, n in arms])
    ax.set_ylabel("任务正确率 %（须线为 95% Wilson 区间）")
    handles = [matplotlib.patches.Patch(color=c, label=n) for _, n, c in series]
    ax.legend(handles=handles, ncol=2, loc="upper left", bbox_to_anchor=(0, 1.12), fontsize=8.5)
    ax.set_title("语音 + 视线：语音识别错误让正确率损失多少", pad=24)
    save(fig, out, "fig6_fusion_asr_effect",
         f"同样 {acc['voice']['n']} 次试验，同一份视线数据；只把转写换成被试实际说的话。")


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
