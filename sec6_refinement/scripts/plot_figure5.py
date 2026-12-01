#!/usr/bin/env python3
"""Figure 5: clarification by list length (GPT-5.5, Sonnet 5, DeepSeek), one column wide.

Reads sec6_refinement/tables/figure5_data.csv (written by make_sec6.py).
Writes sec6_refinement/figures/figure5.pdf.

    python sec6_refinement/scripts/plot_figure5.py
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
EW, GRID = .6, '#b0b0b0'
RC = {'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.labelsize': 8.5, 'xtick.labelsize': 6.8,
      'ytick.labelsize': 7.5, 'axes.linewidth': EW, 'hatch.linewidth': EW, 'hatch.color': '#222222',
      'xtick.major.width': EW, 'ytick.major.width': EW, 'xtick.major.size': 3, 'ytick.major.size': 3,
      'xtick.major.pad': 2, 'ytick.major.pad': 2, 'pdf.fonttype': 42}
SERIES = [('Correction after delivery', 'correction_after_delivery_pct', '#2e4e5d', '^', (0, (1, 1.6))),
          ('Requirement delivered', 'requirement_delivered_pct', '#6f95c2', 's', (0, (4, 1.6))),
          ('Correction, all errors', 'correction_all_errors_pct', '#3f8f7b', 'o', '-')]


def main():
    rows = list(csv.DictReader(open(ROOT / 'sec6_refinement/tables/figure5_data.csv')))
    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(3.33, 1.42))
        x = range(len(rows))
        for lab, col, c, m, ls in SERIES:
            ax.plot(x, [float(r[col]) for r in rows], color=c, marker=m, markersize=3.6, linewidth=1.0, linestyle=ls,
                    label=lab, markeredgewidth=0, zorder=3, clip_on=False)
        ax.yaxis.grid(True, color=GRID, linestyle=':', linewidth=.6, zorder=0); ax.set_axisbelow(True)
        ax.set_ylim(0, 100); ax.set_yticks([0, 25, 50, 75, 100]); ax.set_xlim(-.3, len(rows) - .7)
        ax.set_xticks(list(x))
        ax.set_xticklabels([f"{r['listed_decisions']}\n({r['initial_errors']})" for r in rows], fontsize=7,
                           linespacing=1.05)
        ax.tick_params(direction='in', top=True, right=True, length=2.5, width=.5)
        for s in ax.spines.values():
            s.set_linewidth(.6)
        ax.set_ylabel('Rate (%)'); ax.set_xlabel('Listed decisions per run (initial errors)', labelpad=1.5)
        ax.legend(loc='lower left', frameon=False, fontsize=6.8, handlelength=2.4, handletextpad=.5,
                  labelspacing=.15, borderaxespad=.35)
        fig.subplots_adjust(left=.135, right=.985, bottom=.33, top=.96)
        out = ROOT / 'sec6_refinement/figures'
        out.mkdir(parents=True, exist_ok=True)
        fig.savefig(out / 'figure5.pdf')
    print('wrote', out / 'figure5.pdf')


if __name__ == '__main__':
    main()
