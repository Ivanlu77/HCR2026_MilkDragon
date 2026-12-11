#!/usr/bin/env python3
"""N3 extra figures: cumulative drift over laps, and one lap's trajectories.

    python3 n3_figures.py <poses.csv> <out_dir>

Fig N3_cumulative: error from the start of the clockwise set after each
  lap (no reset between laps), per source. (a) position, (b) heading.
Fig N3_trajectory: lap CW2 as each source reconstructs it, every source
  started from the same pose, against the 1 m square actually driven.
"""

import csv
import math
import os
import sys

import numpy as np

SOURCES = [
    ('wheel', 'Wheels only'),
    ('mouse_wheel', 'Mouse + wheel heading'),
    ('wheel_bno', 'Wheels + BNO08x'),
    ('ekf', 'Mouse + BNO08x (EKF)'),
    ('map', 'Map (RTAB-Map localised)'),
]
COLOURS = dict(zip([s for s, _ in SOURCES],
                   ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac']))
CW_START, CW_ENDS = 10.0, [79.7, 148.2, 214.0, 281.7, 352.8]
LAP = (79.7, 148.2)   # CW2


def load(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return {c: np.array([float(r[c]) for r in rows]) for c in rows[0]}


def mark(d, s, t):
    sel = (d['t'] > t - 0.8) & (d['t'] <= t)
    y = d[s + '_yaw'][sel]
    return (d[s + '_x'][sel].mean(), d[s + '_y'][sel].mean(),
            math.atan2(np.sin(y).mean(), np.cos(y).mean()))


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def style(plt):
    plt.rcParams.update({'font.size': 8, 'axes.edgecolor': '#666666',
                         'axes.labelcolor': '#191919', 'xtick.color': '#666666',
                         'ytick.color': '#666666', 'axes.spines.top': False,
                         'axes.spines.right': False})


def lap_distances(d):
    out, last = [], CW_START
    total = 0.0
    for t in CW_ENDS:
        sel = (d['t'] >= last) & (d['t'] <= t)
        x, y = d['ekf_x'][sel], d['ekf_y'][sel]
        total += float(np.sum(np.hypot(np.diff(x), np.diff(y))))
        out.append(total)
        last = t
    return out


def cumulative(d, out, plt):
    dist = [0.0] + lap_distances(d)
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 3.2))
    for s, name in SOURCES:
        p0 = mark(d, s, CW_START)
        pos, hdg = [0.0], [0.0]
        for t in CW_ENDS:
            p = mark(d, s, t)
            pos.append(math.hypot(p[0] - p0[0], p[1] - p0[1]) * 100)
            hdg.append(math.degrees(wrap(p[2] - p0[2])))
        c = COLOURS[s]
        if s == 'ekf':
            hdg_bno = hdg
        if s == 'map':
            hdg_map = hdg
        a.plot(dist, pos, color=c, lw=2, marker='o', ms=4, label=name)
        if s == 'ekf':      # both BNO08x sources share this heading
            b.plot(dist, hdg, color=c, lw=2, marker='o', ms=4)
        elif s == 'map':
            b.plot(dist, hdg, color=c, lw=2, marker='o', ms=4)
        nudge = {'wheel': 5, 'wheel_bno': -5}.get(s, 0)
        a.annotate(f'{pos[-1]:.0f} cm', (dist[-1], pos[-1]),
                   textcoords='offset points', xytext=(4, nudge), va='center',
                   fontsize=7, color='#191919')
    a.set_xlabel('Distance driven (m)')
    a.set_ylabel('Position error from start (cm)')
    a.set_title('(a) Position error, 5 clockwise laps', fontsize=8, loc='left')
    b.axhline(0, color='#e0e0e0', lw=0.8, zorder=0)
    b.set_xlabel('Distance driven (m)')
    b.set_ylabel('Heading error from start (deg)')
    b.set_title('(b) Heading error: BNO08x heading vs map', fontsize=8,
                loc='left')
    b.annotate('BNO08x heading (both BNO08x sources)', (dist[-1], hdg_bno[-1]),
               textcoords='offset points', xytext=(-8, 2), ha='right',
               fontsize=7, color='#191919')
    b.annotate('Map', (dist[-1], hdg_map[-1]), textcoords='offset points',
               xytext=(-6, -10), ha='right', fontsize=7, color='#191919')
    for ax in (a, b):
        ax.grid(color='#f0f0f0', lw=0.6)
        ax.set_xlim(-0.5, dist[-1] + 4)
    handles, labels = a.get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=3, frameon=False,
               fontsize=7)
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(out, f'N3_cumulative.{ext}'), dpi=300)


def trajectory(d, out, plt):
    sel = (d['t'] >= LAP[0] - 0.4) & (d['t'] <= LAP[1])
    fig, ax = plt.subplots(figsize=(3.4, 3.4))
    for s, name in SOURCES:
        x0, y0, w0 = mark(d, s, LAP[0])
        x, y = d[s + '_x'][sel] - x0, d[s + '_y'][sel] - y0
        c, sn = math.cos(-w0), math.sin(-w0)
        xr, yr = c * x - sn * y, sn * x + c * y   # start frame: x forward
        ax.plot(xr, yr, color=COLOURS[s], lw=2 if s in ('ekf', 'map') else 1.4,
                label=name)
        ax.plot(xr[-1], yr[-1], 'o', ms=5, color=COLOURS[s],
                mec='white', mew=1)
    ax.plot(0, 0, marker='s', ms=7, color='#191919', ls='', label='Start = true end')
    ax.set_aspect('equal')
    ax.set_xlabel('Forward from start (m)')
    ax.set_ylabel('Left from start (m)')
    ax.set_title('One clockwise lap (CW2) as each source sees it',
                 fontsize=8, loc='left')
    ax.grid(color='#f0f0f0', lw=0.6)
    ax.legend(frameon=False, fontsize=6.5, loc='upper center',
              bbox_to_anchor=(0.5, -0.17), ncol=2)
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(out, f'N3_trajectory.{ext}'), dpi=300)


def main():
    d = load(sys.argv[1])
    out = sys.argv[2]
    os.makedirs(out, exist_ok=True)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    style(plt)
    cumulative(d, out, plt)
    trajectory(d, out, plt)
    print('figures ->', out)


if __name__ == '__main__':
    main()
