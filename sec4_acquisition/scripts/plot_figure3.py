#!/usr/bin/env python3
"""Figure 3: acquisition and tool calls by call budget (Default). One gnuplot multiplot PDF:
shared legend on top, row 1 = acquisition, row 2 = tool calls before Q0, columns BIRD/BEAVER/Spider.

Reads sec4_acquisition/tables/figure3_data.csv (written by make_table4_figure3.py).
Writes sec4_acquisition/figures/figure3.pdf. Needs gnuplot (pdfcairo terminal).

    python sec4_acquisition/scripts/plot_figure3.py
"""
import json, csv, subprocess
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'sec4_acquisition/figures'
OUT.mkdir(parents=True, exist_ok=True)

BENCH = [('bird', 'BIRD'), ('beaver', 'BEAVER'), ('spider2', 'Spider')]
MODELS = [('4o', 'GPT-4o', '#D55E00', 5, '1', 0.0), ('gpt55', 'GPT-5.5', '#009E73', 9, '(7,3,2,3)', -0.05),
          ('sonnet5', 'Sonnet 5', '#CC79A7', 12, '(1.5,3)', 0.05), ('deepseek4', 'DeepSeek', '#333333', 7, '(6,3.5)', 0.0)]
BUD = [5, 10, 20]
import os
PAL = {
 'L0': ['#D55E00', '#009E73', '#CC79A7', '#333333'],   # current (Okabe-Ito)
 'L1': ['#E07B39', '#4F78C4', '#8C8C8C', '#222222'],   # our Fig. 2 / Fig. 5 hues: orange, blue, grey, black
 'L2': ['#E9503E', '#5D85C3', '#3FA987', '#E3A52B'],   # Bodensohn et al. PVLDB 19 Fig. 3-4
 'L3': ['#DD8452', '#4C72B0', '#55A868', '#C44E52'],   # seaborn deep (CoMEM Fig. 6)
 'L4': ['#FF7F0E', '#1F77B4', '#2CA02C', '#D62728'],   # tab10 (GNN-EAB Fig. 7-8)
 'L5': ['#EA4335', '#4285F4', '#34A853', '#FBBC04'],   # Google palette (Long-context NL2SQL Fig. 4)
 'L6': ['#E07B39', '#000000', '#9A9A9A', '#555555'],   # grey + GPT-4o accent, as in Fig. 5
}[os.environ.get('PAL', 'L1')]
MODELS = [(m, ml, PAL[i], pt, dt, off) for i, (m, ml, _c, pt, dt, off) in enumerate(MODELS)]
import csv as _csv
_NAME = {'bird': 'BIRD', 'beaver': 'BEAVER', 'spider2': 'Spider'}
_ML = {m: ml for m, ml, *_ in MODELS}
rows = []
for _r in _csv.DictReader(open(ROOT / 'sec4_acquisition/tables/figure3_data.csv')):
    rows.append(dict(bench=_r['benchmark'], model=_r['model'], budget=int(_r['budget']),
                     acq_pct=float(_r['acquired_pct']), calls_mean=float(_r['calls_mean'])))
R = {(r['bench'], r['model'], r['budget']): r for r in rows}

W, H = 3.33, 2.05            # inches
LM, RM = 0.125, 0.99       # outer margins (fraction)
GAP = 0.03                 # gap between panels (fraction of width)
PW = (RM - LM - 2 * GAP) / 3
ROWS = {'acq': (0.555, 0.825), 'calls': (0.195, 0.465)}   # bottom, top (fraction of height)
LAB = {'acq': 0.855, 'calls': None}                      # y of "(a) BIRD" labels
out = ['set encoding utf8', 'LW = 2', 'PS = 0.55',
       f'set terminal pdfcairo size {W}in,{H}in font "Arial,8" fontscale 0.78 linewidth 1 dashlength 1 enhanced',
       'set output "figure3.pdf"', 'set multiplot']
for kind in ('acq', 'calls'):
    for b, bl in BENCH:
        for m, ml, *_rest in MODELS:
            off = _rest[-1]
            out.append(f'$D_{kind}_{b}_{m} << EOD')
            for i, u in enumerate(BUD):
                r = R[(bl, ml, u)]
                out.append(f'{i + off:.3f} {r["acq_pct"] if kind == "acq" else r["calls_mean"]:.4f}')
            out.append('EOD')
letters = iter('abcdef')
for kind in ('acq', 'calls'):
    bot, top = ROWS[kind]
    for j, (b, bl) in enumerate(BENCH):
        l = LM + j * (PW + GAP); r = l + PW
        out += ['unset key', 'unset label', 'unset ylabel', 'unset xlabel',
                f'set lmargin at screen {l:.4f}', f'set rmargin at screen {r:.4f}',
                f'set bmargin at screen {bot:.4f}', f'set tmargin at screen {top:.4f}',
                'set border lw 1.2', 'set xtics in mirror scale 0.8', 'set ytics in mirror scale 0.8',
                'unset mxtics', 'unset mytics', 'set xrange [-0.3:2.3]', 'set xtics ("5" 0, "10" 1, "20" 2)',
                'set grid ytics lt 0 lw 1 lc rgb "#a0a0a0"']
        if kind == 'acq':
            out += ['set yrange [0:12]', 'set ytics ("0" 0, "4" 4, "8" 8, "12" 12)', 'set xtics ("" 0, "" 1, "" 2)']
            if j == 0: out.append('set ylabel "Acquired (%)" offset 0.2,0')
            else: out.append('set ytics ("" 0, "" 4, "" 8, "" 12)')
        else:
            out += ['set yrange [0:5]', 'set ytics ("0" 0, "2" 2, "4" 4)']
            if j == 0: out.append('set ylabel "Tool calls" offset -0.3,0')
            else: out.append('set ytics ("" 0, "" 2, "" 4)')
        if kind == 'acq':
            out.append(f'set label 1 "{bl}" at screen {(l + r) / 2:.4f}, screen {LAB[kind]:.4f} center font "Arial,9"')
        plots = [f'$D_{kind}_{b}_{m} w lp lw LW dt {dt} pt {pt} ps PS lc rgb "{col}" notitle'
                 for m, ml, col, pt, dt, off in MODELS]
        out.append('plot ' + ', \\\n     '.join(plots))
# shared legend: one row drawn by hand (gnuplot's key gives equal-width columns, which do not fit one row)
CH, SAMP, TGAP, EGAP = 0.0168, 0.050, 0.012, 0.022
wid = [SAMP + TGAP + CH * len(ml) for m, ml, *_ in MODELS]
x0 = (LM + RM) / 2 - (sum(wid) + EGAP * (len(MODELS) - 1)) / 2
out += ['unset label', f'set label 2 "Tool-call budget" at screen {(LM + RM) / 2:.4f}, screen 0.045 center font "Arial,9"',
        'unset xlabel', 'unset ylabel', 'unset grid', 'unset border', 'unset xtics', 'unset ytics', 'unset key',
        'set lmargin at screen 0', 'set rmargin at screen 1', 'set bmargin at screen 0.905', 'set tmargin at screen 1.0',
        'set xrange [0:1]', 'set yrange [0:1]']
plots = []
for k, ((m, ml, col, pt, dt, off), w) in enumerate(zip(MODELS, wid)):
    out.append(f'set label {10 + k} "{ml}" at first {x0 + SAMP + TGAP:.4f}, first 0.5 left font "Arial,8"')
    out += [f'$L{k} << EOD', f'{x0:.4f} 0.5', f'{x0 + SAMP:.4f} 0.5', 'EOD', f'$P{k} << EOD', f'{x0 + SAMP / 2:.4f} 0.5', 'EOD']
    plots += [f'$L{k} w l lw LW dt {dt} lc rgb "{col}" notitle', f'$P{k} w p pt {pt} ps PS lc rgb "{col}" notitle']
    x0 += w + EGAP
out += ['plot ' + ', \\\n     '.join(plots), 'unset multiplot', 'unset output']
gp = OUT / 'figure3.gp'  # gnuplot script, removed after the PDF is written
gp.write_text('\n'.join(out) + '\n')
try:
    subprocess.run(['gnuplot', gp.name], check=True, cwd=OUT)
finally:
    gp.unlink()
print('ok', len(rows))
