"""Composition of k-means clusters (k=16 by default) for one model (status: exploratory).

Defaults to VGG19 L1 Gram; pass --model/--label/--suffix/--only-class for another model.

Writes three slide PNGs to the eval `slides/` dir: per-cluster classifier-class composition,
per-cluster video composition (how concentrated each cluster is in a few videos), and
per-cluster composition by individual animal (R1-R6 residents, I1-I6 intruders).
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cuttle_patterns.config import load_config
from cuttle_patterns.eval.build_manifest import build_eval_manifest
from cuttle_patterns.metadata import attach_individual_column

MODEL = 'vgg19_1_448_gram_k64_taper'
CLASSIFIER = '2026-11-07_classifier_model'
DIR_OUT = Path('/media/mattw/CUTTLE/results/eval/slides')
INK = '#191919'
INK_2 = '#666666'
GRID = '#e6e6e6'

# fixed class order and categorical hues
CLASS_COLORS = {
    'Dark aggression': '#257de0',
    'Leopard': '#f47230',
    'Pale aggression': '#00b894',
    'Yellow-brown': '#f2a600',
    'White': '#ee7fac',
}
# one hue, light to dark, for video-rank buckets
VIDEO_BUCKETS = [
    ('top-1 video', 0, 1, '#08306b'),
    ('videos 2-5', 1, 5, '#2171b5'),
    ('videos 6-20', 5, 20, '#6baed6'),
    ('all other videos', 20, None, '#c6dbef'),
]


def individual_colors() -> dict[str, str]:
    """One light-to-dark ramp per role: blues for residents, oranges for intruders."""
    steps = np.linspace(0.3, 0.95, 6)
    colors = {}
    for prefix, cmap in (('R', plt.cm.Blues), ('I', plt.cm.Oranges)):
        for idx, step in enumerate(steps, start=1):
            colors[f'{prefix}{idx}'] = matplotlib_hex(cmap(step))
    return colors


def matplotlib_hex(rgba: tuple) -> str:
    """Convert an RGBA tuple to a hex string."""
    return '#{:02x}{:02x}{:02x}'.format(*(int(255 * v) for v in rgba[:3]))


def load_frames(model: str, k: int) -> pd.DataFrame:
    """Join k-means clusters with classifier class labels, one row per frame."""
    config = load_config()
    clusters = pd.read_parquet(
        config.results_dir / 'beast_models' / model / 'clusters' / f'kmeans_k{k}.parquet',
    )
    manifest = build_eval_manifest(config.results_dir, CLASSIFIER)
    frames = clusters.merge(
        manifest[['video_name', 'frame_number', 'predicted_pattern']],
        on=['video_name', 'frame_number'],
        how='left',
        validate='one_to_one',
    )
    if frames['predicted_pattern'].isna().any():
        raise ValueError('some frames have no classifier label')
    return attach_individual_column(frames)


def style(ax: plt.Axes) -> None:
    """Apply a minimal, recessive axis style."""
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=11)
    ax.grid(axis='y', color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def stacked_bars(
    ax: plt.Axes,
    frac: pd.DataFrame,
    colors: dict[str, str],
    order_cluster: list[int],
) -> None:
    """Draw 100% stacked vertical bars, one per cluster, with a 2px surface gap."""
    bottom = np.zeros(len(order_cluster))
    for col, color in colors.items():
        vals = frac.loc[order_cluster, col].to_numpy()
        ax.bar(
            range(len(order_cluster)), vals, bottom=bottom, color=color, width=0.72,
            edgecolor='white', linewidth=1.0, label=col,
        )
        bottom += vals


def finish(
    ax: plt.Axes,
    fig: plt.Figure,
    order_cluster: list[int],
    counts: pd.Series,
    title: str,
    subtitle: str,
    fname: str,
    ncol_legend: int = 5,
) -> None:
    """Add axes text, legend, title; save."""
    ax.set_xticks(range(len(order_cluster)))
    ax.set_xticklabels(
        [f'{c}\n{counts[c] / 1000:.1f}k' for c in order_cluster], fontsize=10, color=INK,
    )
    ax.set_xlabel('cluster  (frames, thousands)', fontsize=12, color=INK)
    ax.set_ylabel('fraction of cluster frames', fontsize=12, color=INK)
    ax.set_ylim(0, 1)
    ax.set_title(title, loc='left', fontsize=17, color=INK, fontweight='bold', pad=26)
    ax.text(0.0, 1.02, subtitle, transform=ax.transAxes, fontsize=11, color=INK_2)
    ax.legend(
        loc='upper center', bbox_to_anchor=(0.5, -0.17), ncol=ncol_legend, frameon=False, fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(DIR_OUT / fname, facecolor='white')
    plt.close(fig)


def main(model: str, label: str, suffix: str, only_class: bool, k: int) -> None:
    """Write the class, video and individual composition figures for one model."""
    DIR_OUT.mkdir(exist_ok=True)
    frames = load_frames(model, k)
    counts = frames['cluster'].value_counts()

    # class composition; clusters ordered by dominant class, then purity
    frac_class = pd.crosstab(frames['cluster'], frames['predicted_pattern'], normalize='index')
    frac_class = frac_class[list(CLASS_COLORS)]
    dominant = frac_class.idxmax(axis=1).map(list(CLASS_COLORS).index)
    order = sorted(frac_class.index, key=lambda c: (dominant[c], -frac_class.loc[c].max()))
    fig, ax = plt.subplots(figsize=(11 if k <= 16 else 16, 6), dpi=200)
    stacked_bars(ax, frac_class, CLASS_COLORS, order)
    style(ax)
    finish(
        ax, fig, order, counts, f'Class composition of {label} clusters (k={k})',
        'share of each cluster by classifier-predicted pattern class', f'cluster_class_composition{suffix}.png',
    )

    if only_class:
        return

    # video composition: share of cluster frames from its top-ranked videos
    per_video = frames.groupby(['cluster', 'video_name']).size()
    rows = {}
    for cluster, series in per_video.groupby(level='cluster'):
        ranked = series.sort_values(ascending=False).to_numpy() / series.sum()
        rows[cluster] = {
            name: ranked[lo:hi].sum() for name, lo, hi, _ in VIDEO_BUCKETS
        }
    frac_video = pd.DataFrame(rows).T
    colors_video = {name: color for name, _, _, color in VIDEO_BUCKETS}
    fig, ax = plt.subplots(figsize=(11 if k <= 16 else 16, 6), dpi=200)
    stacked_bars(ax, frac_video, colors_video, order)
    style(ax)
    finish(
        ax, fig, order, counts, f'Video composition of {label} clusters (k={k})',
        'share of each cluster from its largest videos (132 videos total; same cluster order)',
        f'cluster_video_composition{suffix}.png',
    )
    # composition by individual animal
    colors_ind = individual_colors()
    frac_ind = pd.crosstab(frames['cluster'], frames['individual'], normalize='index')
    frac_ind = frac_ind[list(colors_ind)]
    fig, ax = plt.subplots(figsize=(11 if k <= 16 else 16, 6), dpi=200)
    stacked_bars(ax, frac_ind, colors_ind, order)
    style(ax)
    finish(
        ax, fig, order, counts, f'Individual composition of {label} clusters (k={k})',
        'share of each cluster by animal: residents R1-R6 (blue), intruders I1-I6 (orange)',
        f'cluster_individual_composition{suffix}.png', ncol_legend=12,
    )
    print(frac_ind.round(3))
    print(frac_video.round(3).assign(n_videos=frames.groupby('cluster').video_name.nunique()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default=MODEL)
    parser.add_argument('--label', default='VGG19 L1 Gram')
    parser.add_argument('--suffix', default='', help='appended to output file stems')
    parser.add_argument('--k', type=int, default=16)
    parser.add_argument('--only-class', action='store_true')
    args = parser.parse_args()
    main(args.model, args.label, args.suffix, args.only_class, args.k)
