#!/usr/bin/env python3
"""Figure 2: average number of decisions per question, grouped by decision type.

Reads sec2_benchmark/tables/figure2_data.json (written by make_sec2.py).
Writes sec2_benchmark/figures/figure2.pdf. Needs matplotlib.

    python sec2_benchmark/scripts/plot_figure2.py
"""
import json, sys
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import paper_style as ps

x = json.load(open(ROOT / 'sec2_benchmark/tables/figure2_data.json'))
val = {b: [r[k] for r in x['values']] for k, b in enumerate(x['benchmarks'])}
types = x['types']
out = ROOT / 'sec2_benchmark/figures'
out.mkdir(parents=True, exist_ok=True)

with plt.rc_context(ps.rc()):
    fig, ax = plt.subplots(figsize=(3.4, 1.5))
    ps.style_axes(ax)
    ax.yaxis.grid(True, color=ps.GRID_COLOR, linestyle=':', linewidth=.5, zorder=0)
    pitch = .26
    offs = ps.bar_offsets(3, pitch)
    for k, b in enumerate(x['benchmarks']):
        ax.bar([i + offs[k] for i in range(8)], val[b], width=pitch, zorder=3, label=b, **ps.bar_kw(k))
    ax.axvline(3.5, color=ps.INK, linewidth=.6, linestyle='--', zorder=4)
    ax.text(1.5, 2.88, 'Data Grounding', ha='center', va='top', fontsize=ps.VALUE_PT + .5)
    ax.text(5.5, 2.88, 'Answer Specification', ha='center', va='top', fontsize=ps.VALUE_PT + .5)
    ax.set_xticks(range(8))
    ax.set_xticklabels(['Calc.' if t == 'Calculation' else t for t in types], fontsize=ps.VALUE_PT + .3)
    ax.set_ylabel('Per question')
    ax.set_ylim(0, 2.9); ax.set_yticks([0, 1, 2]); ax.set_xlim(-.55, 7.55)
    ps.legend_above(ax, x['benchmarks'])
    fig.tight_layout(pad=.4)
    fig.savefig(out / 'figure2.pdf')
    plt.close(fig)
print('wrote', out / 'figure2.pdf')
