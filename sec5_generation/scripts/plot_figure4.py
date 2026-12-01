#!/usr/bin/env python3
"""Figure 4: implementation rates by information state (Standard and Specified).

Groups: All | four Data Grounding types | four Answer Specification types, four models pooled.
Two bars per type group, Missing (Standard) and Stated (Specified), on the same decisions;
the All group adds Available (Standard).

Reads sec5_generation/tables/figure4_data.csv (written by make_sec5.py).
Writes sec5_generation/figures/figure4.pdf. Needs matplotlib.

    python sec5_generation/scripts/plot_figure4.py
"""
import csv
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[2]
TYPES = ['Column', 'Value', 'Format', 'Linkage', 'Entity', 'Scope', 'Calculation', 'Output']
LABS = ['All'] + [('Calc.' if t == 'Calculation' else t) for t in TYPES]
XS = [0, 1.3, 2.3, 3.3, 4.3, 5.45, 6.45, 7.45, 8.45]

v = {(r['group'], r['series']): float(r['rate']) for r in csv.DictReader(open(ROOT / 'sec5_generation/tables/figure4_data.csv'))}
AVAILABLE = v[('All', 'Available (Standard)')]
MISSING = [v[(g, 'Missing (Standard)')] for g in ['All'] + TYPES]
STATED = [v[(g, 'Stated (Specified)')] for g in ['All'] + TYPES]

EDGE, EW, GRID = '#222222', .45, '#b0b0b0'
WHITE, LIGHT, DARK = ('#ffffff', ''), ('#c4c4c4', '///'), ('#6b6b6b', '')
RC = {'font.family': 'DejaVu Sans', 'font.size': 6.2, 'axes.labelsize': 6.8, 'xtick.labelsize': 5.6,
      'ytick.labelsize': 6, 'axes.linewidth': EW, 'hatch.linewidth': .4, 'hatch.color': EDGE,
      'xtick.major.width': EW, 'ytick.major.width': EW, 'xtick.major.size': 2, 'ytick.major.size': 2,
      'xtick.major.pad': 1.5, 'ytick.major.pad': 1.5, 'pdf.fonttype': 42}
out = ROOT / 'sec5_generation/figures'
out.mkdir(parents=True, exist_ok=True)

with plt.rc_context(RC):
    fig, ax = plt.subplots(figsize=(3.33, 1.42))
    w = .36

    def lab(b, val):
        ax.text(b.get_x() + b.get_width() / 2, val + 2, f'{val:.0f}', ha='center', va='bottom', fontsize=5)
    for val, (f, h), off in [(AVAILABLE, WHITE, -w), (MISSING[0], LIGHT, 0), (STATED[0], DARK, w)]:
        lab(ax.bar([XS[0] + off], [val], width=w, color=f, hatch=h, edgecolor=EDGE, linewidth=EW, zorder=3)[0], val)
    for vals, (f, h), off in [(MISSING, LIGHT, -w / 2), (STATED, DARK, w / 2)]:
        for b, val in zip(ax.bar([x + off for x in XS[1:]], vals[1:], width=w, color=f, hatch=h,
                                 edgecolor=EDGE, linewidth=EW, zorder=3), vals[1:]):
            lab(b, val)
    for x in (.65, 4.875):
        ax.axvline(x, color='black', linewidth=EW, linestyle='--', zorder=4)
    for x, t in [(2.8, 'Data Grounding'), (6.95, 'Answer Specification')]:
        ax.text(x, 137, t, ha='center', va='top', fontsize=6)
    ax.yaxis.grid(True, color=GRID, linestyle=':', linewidth=.45, zorder=0); ax.set_axisbelow(True)
    ax.set_ylim(0, 140); ax.set_yticks([0, 25, 50, 75, 100]); ax.set_ylabel('Implemented (%)', labelpad=2)
    ax.set_xlim(-.75, 9.0); ax.set_xticks(XS); ax.set_xticklabels(LABS)
    ax.legend(handles=[Patch(facecolor=WHITE[0], edgecolor=EDGE, linewidth=EW, label='Available (Standard)'),
                       Patch(facecolor=LIGHT[0], hatch=LIGHT[1], edgecolor=EDGE, linewidth=EW, label='Missing (Standard)'),
                       Patch(facecolor=DARK[0], edgecolor=EDGE, linewidth=EW, label='Stated (Specified)')],
              loc='lower center', bbox_to_anchor=(.5, .985), ncol=3, frameon=False, fontsize=5.8,
              handlelength=1.4, handleheight=.8, handletextpad=.4, columnspacing=.9, borderaxespad=.2)
    fig.subplots_adjust(left=.115, right=.995, bottom=.135, top=.865)
    fig.savefig(out / 'figure4.pdf')
print('wrote', out / 'figure4.pdf')
