#!/usr/bin/env python3
"""Publication-style polar histograms of pooled ligand torsions.

Edit USER SETTINGS, then run: python -u plot_dihedrals.py

The plotted quantity is probability PER BIN (not probability density).
All torsions use identical angular bins, but by default each panel has its
own radial range; the plotted peaks therefore should not be compared by
visual bar height across panels without reading their probability values.
"""
from pathlib import Path
from datetime import datetime
import math
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

# ================================================================
# USER SETTINGS
# ================================================================
LIGAND = 'p38a_2u'
PHASE = 'water'                  # 'water' / 'protein'
ANALYSIS_ROOT = Path.cwd() / 'dihedral_analysis'
BINS = 60                       # 6 degrees/bin
DPI = 600
DEBUG = True

# Layout: 4 torsions -> exactly 2 rows x 2 columns.
NCOLS = 2
FIGSIZE = (7.2, 7.2)            # inches, overall figure
FONT_FAMILY = 'Arial'           # falls back if unavailable
FONT_SIZE = 12
TITLE_SIZE = 13
SUPTITLE_SIZE = 15
TICK_SIZE = 10

COLORS = {'water': '#87AE73', 'protein': '#8E4585'}

# Radial scales: 'independent' lets each torsion fill its panel;
# 'shared' uses the same 0..max limit for all panels for direct comparison.
RADIAL_SCALE = 'independent'    # 'independent' / 'shared'
RADIAL_TICK_COUNT = 2           # midpoint and maximum only
RADIAL_LABEL_ANGLE = -165       # near 180 degrees, offset to avoid the angular 180 label
RADIAL_TICK_FORMAT = '.3f'      # midpoint and maximum probability per bin

REPEAT_START = 13
REPEAT_END = 24

RUN_TAG = f"rep{REPEAT_START:02d}_{REPEAT_END:02d}"

# Output both raster and vector for publication use.
WRITE_PDF = False
# ================================================================


def log(message, level='INFO'):
    if DEBUG or level != 'DEBUG':
        print(f'[{datetime.now():%Y-%m-%d %H:%M:%S}] [{level}] {message}', flush=True)


def entropy_of_counts(counts):
    total = int(counts.sum())
    if total == 0:
        return np.nan, np.nan, np.nan
    p = counts / total
    nz = p[p > 0]
    shannon = float(-np.sum(nz * np.log(nz)))
    normalized = shannon / np.log(len(counts)) if len(counts) > 1 else 0.0
    return shannon, normalized, float(np.exp(shannon))


def radial_ticks(peak, target=2):
    """Set radial maximum slightly above the observed peak probability."""

    if not np.isfinite(peak) or peak <= 0:
        raise ValueError(f'Invalid histogram peak: {peak}')

    # Round upward in smaller increments
    if peak <= 0.10:
        step = 0.01
    elif peak <= 0.20:
        step = 0.025
    else:
        step = 0.05

    # Provide 3% headroom above the tallest bar
    axis_max = np.ceil((peak * 1.03) / step) * step

    # Display midpoint and maximum radial labels
    ticks = np.array([axis_max / 2, axis_max])

    return ticks, float(axis_max)

def plot_polar(frame, ligand, phase, output, bins, columns):
    color = COLORS[phase]
    ncols = min(NCOLS, len(columns))
    nrows = math.ceil(len(columns) / ncols)
    if len(columns) == 4 and NCOLS == 2:
        log('Layout for 4 dihedrals: 2 x 2')
    else:
        log(f'Layout for {len(columns)} dihedrals: {nrows} x {ncols}')

    plt.rcParams.update({
        'font.size': FONT_SIZE,
        'font.family': [FONT_FAMILY, 'DejaVu Sans'],
        'axes.labelweight': 'bold',
        'axes.titleweight': 'bold',
        'axes.linewidth': 1.2,
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
    })

    fig, axs = plt.subplots(
        nrows, ncols,
        figsize=FIGSIZE if nrows == 2 and ncols == 2 else (4.0*ncols, 4.2*nrows),
        subplot_kw={'projection': 'polar'},
        squeeze=False,
        constrained_layout=True,
    )
    edges = np.linspace(-180.0, 180.0, bins + 1)
    mids = np.deg2rad(0.5 * (edges[1:] + edges[:-1]))
    width = 2 * np.pi / bins
    results = []
    prepared = []
    for name in columns:
        raw = pd.to_numeric(frame[name], errors='coerce').to_numpy(dtype=float)
        clean = raw[np.isfinite(raw)]
        if clean.size == 0:
            raise ValueError(f'{name}: no valid angles')
        angles = (clean + 180.0) % 360.0 - 180.0
        counts, _ = np.histogram(angles, bins=edges)
        masses = counts / counts.sum()
        prepared.append((name, masses))
        S, S_norm, eff = entropy_of_counts(counts)
        results.append({'dihedral': name, 'n_frames': len(angles),
                        'entropy_nats': S, 'normalized_entropy': S_norm,
                        'effective_bins': eff,
                        'peak_bin_probability': masses.max()})
        log(f'{name}: N={len(angles):,}; max bin mass={masses.max():.4f}; '
            f'S={S:.4f}; normalized S={S_norm:.4f}; N_eff={eff:.2f}', 'DEBUG')

    shared_peak = max(float(masses.max()) for _, masses in prepared)
    shared_ticks, shared_limit = radial_ticks(shared_peak, RADIAL_TICK_COUNT)

    for i, (name, masses) in enumerate(prepared):
        ax = axs.flat[i]
        ax.bar(mids, masses, width=width, align='center', color=color,
               edgecolor='none', zorder=2)
        ax.set_title(name.replace('_', ' '), fontsize=TITLE_SIZE,
                     fontweight='bold', pad=20)
        ax.set_thetagrids(
            np.arange(0, 360, 45),
            labels=['0', '45', '90', '135', '180', '-135', '-90', '-45'],
        )
        for label in ax.get_xticklabels():
            label.set_fontsize(TICK_SIZE)
            label.set_fontweight('bold')

        if RADIAL_SCALE == 'shared':
            ticks, limit = shared_ticks, shared_limit
        else:
            ticks, limit = radial_ticks(float(masses.max()), RADIAL_TICK_COUNT)
        ax.set_ylim(0, limit)
        ax.set_rticks(ticks)
        # Radial labels follow the 180-degree spoke; last label is the radial maximum.
        ax.set_rlabel_position(RADIAL_LABEL_ANGLE)
        ax.set_yticklabels([])

        ax.grid(True, color='#B0B0B0', linewidth=0.7, alpha=0.8, zorder=3)
        ax.spines['polar'].set_linewidth(1.2)
        log(f'{name}: radial ticks={list(np.round(ticks, 5))}, limit={limit:.5f}', 'DEBUG')

    for ax in list(axs.flat)[len(columns):]:
        ax.set_visible(False)
    fig.suptitle(f'{phase.capitalize()}', fontweight='bold', fontsize=SUPTITLE_SIZE, y=1.09)
    fig.savefig(output, dpi=DPI, bbox_inches='tight')
    log(f'Saved {output}')
    if WRITE_PDF:
        pdf_path = output.with_suffix('.pdf')
        fig.savefig(pdf_path, bbox_inches='tight')
        log(f'Saved {pdf_path}')
    plt.close(fig)
    return pd.DataFrame(results)


def main():
    start = time.monotonic()
    if PHASE not in COLORS:
        raise ValueError(f'Invalid PHASE: {PHASE}')
    if RADIAL_SCALE not in ('independent', 'shared'):
        raise ValueError('RADIAL_SCALE must be independent or shared')
    if not (2 <= BINS <= 360):
        raise ValueError('BINS must be between 2 and 360')
    source = ANALYSIS_ROOT / LIGAND / PHASE
    csv_path = source / f'dihedrals_{RUN_TAG}.csv'
    log(f'Reading {csv_path}')
    if not csv_path.is_file():
        raise FileNotFoundError(csv_path)
    frame = pd.read_csv(csv_path)
    columns = [c for c in frame.columns if c not in ('replica', 'time_ps')]
    if not columns:
        raise ValueError('No named dihedral columns found')
    log(f'Loaded {len(frame):,} frames; {len(columns)} dihedrals: {columns}')
    out = source / f'polar_dihedrals_{RUN_TAG}.png'
    summary = plot_polar(frame, LIGAND, PHASE, out, BINS, columns)
    summary_file = source / f'torsional_entropy_{RUN_TAG}.csv'
    summary.to_csv(summary_file, index=False)
    log(f'Saved {summary_file}; completed in {time.monotonic()-start:.1f}s')

if __name__ == '__main__':
    main()

