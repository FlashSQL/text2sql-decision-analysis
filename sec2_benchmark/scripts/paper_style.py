"""Look of the bar chart in Figure 2: fills, hatches, fonts and legend."""
from matplotlib.patches import Patch

EDGE = '#222222'                     # bar edge and hatch colour
EDGE_W = .6                          # pt
INK = '#000000'                      # text, frame, ticks
GRID_COLOR = '#b0b0b0'
SERIES = [                           # one fill and hatch per benchmark
    {'fill': '#c4c4c4', 'hatch': '///'},   # grey
    {'fill': '#9db3e3', 'hatch': '...'},   # blue
    {'fill': '#f29a4f', 'hatch': 'xxx'},   # orange
]
FONT = 'DejaVu Sans'
TICK_PT = 8
LABEL_PT = 9
LEGEND_PT = 8
VALUE_PT = 6


def bar_offsets(n, pitch):
    """x offsets of n touching bars centred on a group; draw each with width=pitch."""
    return [(k - (n - 1) / 2) * pitch for k in range(n)]


def bar_kw(i):
    """Keyword arguments for ax.bar / Patch for series i."""
    s = SERIES[i]
    return {'facecolor': s['fill'], 'edgecolor': EDGE, 'linewidth': EDGE_W, 'hatch': s['hatch']}


def rc():
    """rcParams for plt.rc_context."""
    return {
        'font.family': FONT,
        'font.size': TICK_PT, 'axes.labelsize': LABEL_PT,
        'xtick.labelsize': TICK_PT, 'ytick.labelsize': TICK_PT,
        'legend.fontsize': LEGEND_PT,
        'axes.linewidth': EDGE_W, 'axes.edgecolor': INK, 'text.color': INK,
        'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK,
        'xtick.direction': 'out', 'ytick.direction': 'out',
        'xtick.major.size': 3, 'ytick.major.size': 3,
        'xtick.major.width': EDGE_W, 'ytick.major.width': EDGE_W,
        'xtick.major.pad': 2, 'ytick.major.pad': 2,
        'hatch.linewidth': EDGE_W, 'hatch.color': EDGE,
        'axes.axisbelow': True,
        'pdf.fonttype': 42, 'ps.fonttype': 42,
        'figure.facecolor': 'white', 'savefig.facecolor': 'white',
    }


def style_axes(ax):
    """Outward ticks on the bottom and left axes, dashed horizontal grid behind the bars."""
    ax.tick_params(axis='both', direction='out', top=False, right=False)
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color=GRID_COLOR, linestyle='--', linewidth=.5, zorder=0)
    ax.xaxis.grid(False)


def legend_above(ax, labels):
    """One-row key above the axes."""
    handles = [Patch(label=t, **bar_kw(i)) for i, t in enumerate(labels)]
    return ax.legend(handles=handles, loc='lower center', bbox_to_anchor=(.5, 1.0), ncol=len(labels),
                     frameon=False, fontsize=LEGEND_PT, handlelength=1.6, handleheight=.9,
                     handletextpad=.4, columnspacing=1.4, borderaxespad=.3)
