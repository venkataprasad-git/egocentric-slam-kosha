"""Shared matplotlib style (reference data-viz palette, light mode, static figures for the PDF)."""
import matplotlib as mpl
import matplotlib.pyplot as plt

SURFACE = '#fcfcfb'
INK, INK2, MUTED, GRID = '#0b0b0b', '#52514e', '#8a8984', '#e4e3df'
SERIES = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#6250d6', '#e34948']
BLUE_SEQ = ['#cde2fb', '#9ec5f4', '#6da7ec', '#3987e5', '#256abf', '#184f95', '#0d366b']
NEUTRAL = '#b9b8b2'


def apply():
    mpl.rcParams.update({
        'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE, 'savefig.facecolor': SURFACE,
        'axes.edgecolor': GRID, 'axes.labelcolor': INK2, 'axes.titlecolor': INK, 'text.color': INK,
        'xtick.color': INK2, 'ytick.color': INK2, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6,
        'axes.spines.top': False, 'axes.spines.right': False, 'axes.prop_cycle': mpl.cycler(color=SERIES),
        'lines.linewidth': 1.6, 'font.size': 8.5, 'axes.titlesize': 9.5, 'axes.titleweight': 'bold',
        'axes.titlelocation': 'left', 'legend.frameon': False, 'legend.fontsize': 8, 'figure.dpi': 150,
        'savefig.dpi': 200, 'savefig.bbox': 'tight'})


def save(fig, name):
    from pathlib import Path
    d = Path(__file__).resolve().parents[2] / 'report' / 'figs'
    d.mkdir(parents=True, exist_ok=True)
    fig.savefig(d / f'{name}.png')
    plt.close(fig)
    return d / f'{name}.png'
