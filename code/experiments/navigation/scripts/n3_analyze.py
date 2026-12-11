#!/usr/bin/env python3
"""N3 odometry drift: per-lap return-to-origin errors, statistics, figure.

    python3 n3_analyze.py <poses.csv> <out_dir>

Input: the CSV from n3_extract.py. Protocol (UMBmark-style, driven by
keyboard): 1 m square laps; after each lap the robot is put back on a
taped outline, so the true motion of each lap is zero. For each lap the
pose change of every estimate between its start mark and end mark,
expressed in the start's own body frame, is that estimate's error.

Session square_1837 (2026-12-07):
  CW  laps 1-5 : marks at the end of each lap-end pause.
  CCW laps 1-4 : the robot was turned on the tape before CCW lap 1, so
                 that lap's true heading change is -90 deg (measured
                 turn direction; ROS yaw is counter-clockwise positive).
  CCW lap 5 is excluded: it ended ~0.3 m short of the tape in both the
  map and the odometry.
"""

import csv
import itertools
import math
import os
import sys

import numpy as np

# (label, start mark end-time s, end mark end-time s, true dyaw deg)
LAPS = [
    ('CW1', 10.0, 79.7, 0), ('CW2', 79.7, 148.2, 0),
    ('CW3', 148.2, 214.0, 0), ('CW4', 214.0, 281.7, 0),
    ('CW5', 281.7, 352.8, 0),
    ('CCW1', 352.8, 432.7, -90), ('CCW2', 432.7, 500.7, 0),
    ('CCW3', 500.7, 571.6, 0), ('CCW4', 571.6, 633.1, 0),
]
SOURCES = [   # column prefix, label (fixed order = fixed colour)
    ('wheel', 'Wheels only'),
    ('mouse_wheel', 'Mouse + wheel heading'),
    ('wheel_bno', 'Wheels + BNO08x'),
    ('ekf', 'Mouse + BNO08x (EKF)'),
    ('map', 'Map (RTAB-Map localised)'),
]
COLOURS = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac']
WINDOW = 0.8   # s averaged at each mark (the robot is still)


def load(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    cols = rows[0].keys()
    return {c: np.array([float(r[c]) for r in rows]) for c in cols}


def mark(d, s, t_end):
    sel = (d['t'] > t_end - WINDOW) & (d['t'] <= t_end)
    yaw = d[s + '_yaw'][sel]
    return (d[s + '_x'][sel].mean(), d[s + '_y'][sel].mean(),
            math.atan2(np.sin(yaw).mean(), np.cos(yaw).mean()))


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def path_length(d, a, b):
    sel = (d['t'] >= a) & (d['t'] <= b)
    x, y = d['ekf_x'][sel], d['ekf_y'][sel]
    ok = np.isfinite(x) & np.isfinite(y)
    return float(np.sum(np.hypot(np.diff(x[ok]), np.diff(y[ok]))))


def holm(pvals):
    order = np.argsort(pvals)
    adj = np.empty(len(pvals))
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvals) - rank) * pvals[i]))
        adj[i] = running
    return adj


def main():
    d = load(sys.argv[1])
    out = sys.argv[2]
    os.makedirs(out, exist_ok=True)

    laps = []
    for label, ta, tb, truth in LAPS:
        L = path_length(d, ta, tb)
        for s, name in SOURCES:
            xa, ya, wa = mark(d, s, ta)
            xb, yb, wb = mark(d, s, tb)
            dx, dy = xb - xa, yb - ya
            ex = math.cos(wa) * dx + math.sin(wa) * dy      # start body frame
            ey = -math.sin(wa) * dx + math.cos(wa) * dy
            eyaw = math.degrees(wrap(wb - wa - math.radians(truth)))
            laps.append(dict(lap=label, dir=label.rstrip('0123456789'),
                             source=s, length_m=round(L, 3),
                             ex_cm=round(ex * 100, 2), ey_cm=round(ey * 100, 2),
                             pos_err_cm=round(math.hypot(ex, ey) * 100, 2),
                             yaw_err_deg=round(eyaw, 2),
                             pct_of_distance=round(math.hypot(ex, ey) / L * 100, 3)))
    with open(os.path.join(out, 'N3_laps.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, laps[0].keys())
        w.writeheader()
        w.writerows(laps)

    # ---- summary ----------------------------------------------------
    lines = ['# N3 odometry drift: square_1837 (9 laps: 5 CW, 4 CCW)', '',
             '| Source | Position error per lap (cm) | Heading error per lap (deg, |mean|) '
             '| % of distance | Systematic CW centroid (cm) | CCW centroid (cm) |',
             '|---|---|---|---|---|---|']
    pos = {}
    for s, name in SOURCES:
        r = [x for x in laps if x['source'] == s]
        p = np.array([x['pos_err_cm'] for x in r])
        y = np.abs([x['yaw_err_deg'] for x in r])
        pc = np.array([x['pct_of_distance'] for x in r])
        pos[s] = p
        cents = []
        for dirn in ('CW', 'CCW'):
            q = [x for x in r if x['dir'] == dirn]
            cents.append((np.mean([x['ex_cm'] for x in q]),
                          np.mean([x['ey_cm'] for x in q])))
        lines.append(
            f'| {name} | {p.mean():.1f} ± {p.std(ddof=1):.1f} (median {np.median(p):.1f}) '
            f'| {y.mean():.1f} ± {y.std(ddof=1):.1f} | {pc.mean():.2f} '
            f'| ({cents[0][0]:+.1f}, {cents[0][1]:+.1f}) '
            f'| ({cents[1][0]:+.1f}, {cents[1][1]:+.1f}) |')

    try:
        from scipy import stats
        arr = np.array([pos[s] for s, _ in SOURCES])
        chi, p = stats.friedmanchisquare(*arr)
        lines += ['', f'Friedman test on per-lap position error, k={len(SOURCES)} '
                  f'sources, n={arr.shape[1]} laps: chi2 = {chi:.2f}, p = {p:.2g}.', '',
                  'Pairwise Wilcoxon signed-rank (two-sided), Holm-corrected:', '']
        pairs = list(itertools.combinations(range(len(SOURCES)), 2))
        raw = []
        for i, j in pairs:
            raw.append(stats.wilcoxon(arr[i], arr[j]).pvalue)
        adj = holm(np.array(raw))
        for (i, j), pr, pa in zip(pairs, raw, adj):
            lines.append(f'- {SOURCES[i][1]} vs {SOURCES[j][1]}: '
                         f'p = {pr:.3g}, Holm p = {pa:.3g}')
    except ImportError:
        lines += ['', '(scipy not installed: no statistics)']
    lines += ['', '## Cumulative error from the start of each set (no reset between laps)', '',
              '| Set | Laps | Mouse + BNO08x (EKF) | Wheels + BNO08x | Map (localised) |',
              '|---|---|---|---|---|']
    for name, start, ends in (('CW', LAPS[0][1], [l[2] for l in LAPS[:5]]),
                              ('CCW', LAPS[6][1], [l[2] for l in LAPS[6:]])):
        for k, t in enumerate(ends, 1):
            cells = []
            for s in ('ekf', 'wheel_bno', 'map'):
                a, b = mark(d, s, start), mark(d, s, t)
                cells.append(f'{math.hypot(b[0] - a[0], b[1] - a[1]) * 100:.1f} cm, '
                             f'{math.degrees(wrap(b[2] - a[2])):+.1f}°')
            lines.append(f'| {name} | {k} | ' + ' | '.join(cells) + ' |')
    text = '\n'.join(lines) + '\n'
    with open(os.path.join(out, 'N3_summary.md'), 'w') as f:
        f.write(text)
    print(text)

    # ---- figure -----------------------------------------------------
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 8, 'axes.edgecolor': '#666666',
                         'axes.labelcolor': '#191919', 'xtick.color': '#666666',
                         'ytick.color': '#666666', 'axes.spines.top': False,
                         'axes.spines.right': False})
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.1),
                             gridspec_kw={'width_ratios': [1.25, 1]})
    big = max(max(abs(x['ex_cm']), abs(x['ey_cm'])) for x in laps)
    big = 25 * math.ceil((big + 8) / 25)
    for ax, subset, lim, title in (
            (axes[0], [s for s, _ in SOURCES], big, '(a) All sources'),
            (axes[1], ['ekf', 'map'], 25, '(b) Mouse + BNO08x and map (zoom)')):
        ax.axhline(0, color='#e0e0e0', lw=0.8, zorder=0)
        ax.axvline(0, color='#e0e0e0', lw=0.8, zorder=0)
        for (s, name), c in zip(SOURCES, COLOURS):
            if s not in subset:
                continue
            for dirn, mk, face in (('CW', 'o', c), ('CCW', '^', 'white')):
                q = [x for x in laps if x['source'] == s and x['dir'] == dirn]
                ax.scatter([x['ex_cm'] for x in q], [x['ey_cm'] for x in q],
                           s=34, marker=mk, facecolors=face, edgecolors=c,
                           linewidths=1.4, zorder=3,
                           label=f'{name}' if dirn == 'CW' else None)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect('equal')
        ax.set_xlabel('Return error, forward (cm)')
        ax.set_ylabel('Return error, left (cm)')
        ax.set_title(title, fontsize=8, color='#191919', loc='left')
        ax.grid(color='#f0f0f0', lw=0.6)
    handles, labels = axes[0].get_legend_handles_labels()
    from matplotlib.lines import Line2D
    handles += [Line2D([], [], marker='o', ls='', mfc='#666666', mec='#666666'),
                Line2D([], [], marker='^', ls='', mfc='white', mec='#666666')]
    labels += ['Clockwise lap', 'Anticlockwise lap']
    fig.legend(handles, labels, loc='lower center', ncol=4, frameon=False,
               fontsize=7, labelcolor='#191919')
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(out, f'N3_umbmark.{ext}'), dpi=300)
    print('figure ->', os.path.join(out, 'N3_umbmark.png'))


if __name__ == '__main__':
    main()
