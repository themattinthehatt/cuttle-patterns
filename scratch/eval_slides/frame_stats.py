"""Counts of the beast frame pool by individual, tank, day, class, video (status: exploratory).

Writes slide PNGs to the eval `slides/` dir. The pool is the 132,000-frame eval set (132
videos); class labels come from the classifier used elsewhere in these slides.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cuttle_patterns.config import load_config
from cuttle_patterns.eval.build_manifest import build_eval_manifest
from cuttle_patterns.metadata import attach_individual_column

MODEL = 'vgg19_1_448_gram_k64_taper'  # only used for its frame table (same pool for all models)
CLASSIFIER = '2026-11-07_classifier_model'
DIR_OUT = Path('/media/mattw/CUTTLE/results/eval/slides')
INK = '#191919'
INK_2 = '#666666'
GRID = '#e6e6e6'
NEUTRAL = '#5b6b7f'
RESIDENT = '#257de0'
INTRUDER = '#f47230'
CLASS_COLORS = {
    'Dark aggression': '#257de0',
    'Leopard': '#f47230',
    'Pale aggression': '#00b894',
    'Yellow-brown': '#f2a600',
    'White': '#ee7fac',
}


def load_frames() -> pd.DataFrame:
    """Return one row per frame with day, tank, role, individual and class label."""
    config = load_config()
    frames = pd.read_parquet(
        config.results_dir / 'beast_models' / MODEL / 'clusters' / 'kmeans_k16.parquet',
    )
    manifest = build_eval_manifest(config.results_dir, CLASSIFIER)
    frames = frames.merge(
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


def save(ax: plt.Axes, fig: plt.Figure, title: str, subtitle: str, fname: str) -> None:
    """Add title and subtitle, save, close."""
    ax.set_title(title, loc='left', fontsize=17, color=INK, fontweight='bold', pad=26)
    ax.text(0.0, 1.02, subtitle, transform=ax.transAxes, fontsize=11, color=INK_2)
    fig.tight_layout()
    fig.savefig(DIR_OUT / fname, facecolor='white')
    plt.close(fig)


def count_bars(
    counts: pd.Series,
    colors: list[str],
    xlabel: str,
    title: str,
    subtitle: str,
    fname: str,
    legend: dict[str, str] | None = None,
    width: float = 8,
) -> None:
    """Vertical bar chart of frame counts with value labels on top of each bar."""
    fig, ax = plt.subplots(figsize=(width, 4.8))
    style(ax)
    x = np.arange(len(counts))
    ax.bar(x, counts.to_numpy(), color=colors, width=0.7)
    for xi, val in zip(x, counts.to_numpy()):
        ax.text(xi, val + counts.max() * 0.015, f'{val:,}', ha='center', fontsize=10, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels([str(i) for i in counts.index], fontsize=11, color=INK)
    ax.set_xlabel(xlabel, fontsize=12, color=INK)
    ax.set_ylabel('frames', fontsize=12, color=INK)
    ax.set_ylim(0, counts.max() * 1.12)
    ax.yaxis.set_major_formatter(lambda v, _: f'{int(v):,}')
    if legend:
        handles = [plt.Rectangle((0, 0), 1, 1, color=c, label=n) for n, c in legend.items()]
        ax.legend(handles=handles, loc='upper right', frameon=False, fontsize=11)
    save(ax, fig, title, subtitle, fname)


def main() -> None:
    """Write all frame-count figures."""
    DIR_OUT.mkdir(exist_ok=True)
    frames = load_frames()
    total = len(frames)
    n_videos = frames['video_name'].nunique()
    sub = f'{total:,} frames from {n_videos} videos'

    order_ind = [f'{p}{i}' for p in 'RI' for i in range(1, 7)]
    by_ind = frames.groupby('individual').size().reindex(order_ind)
    count_bars(
        by_ind, [RESIDENT if i[0] == 'R' else INTRUDER for i in order_ind], 'individual',
        'Frames per individual', sub, 'frames_per_individual.png',
        legend={'Resident': RESIDENT, 'Intruder': INTRUDER}, width=9,
    )
    count_bars(
        frames.groupby('tank').size(), [NEUTRAL] * 6, 'tank',
        'Frames per tank', sub, 'frames_per_tank.png', width=7,
    )
    by_day = frames.groupby('day').size()
    count_bars(
        by_day, [NEUTRAL] * len(by_day), 'day',
        'Frames per day', sub, 'frames_per_day.png', width=10,
    )
    by_class = frames['predicted_pattern'].value_counts()
    count_bars(
        by_class, [CLASS_COLORS[c] for c in by_class.index], 'supervised class',
        'Frames per supervised class', sub, 'frames_per_class.png', width=8,
    )

    # frames per video histogram
    per_video = frames.groupby('video_name').size()
    fig, ax = plt.subplots(figsize=(8, 4.8))
    style(ax)
    ax.hist(per_video, bins=24, color=NEUTRAL, edgecolor='white', linewidth=1.0)
    ax.axvline(per_video.median(), color=INK, linewidth=1.2, linestyle='--')
    ax.text(
        per_video.median(), ax.get_ylim()[1] * 0.97, f'  median {int(per_video.median()):,}',
        fontsize=10, color=INK, va='top',
    )
    ax.set_xlabel('frames in video', fontsize=12, color=INK)
    ax.set_ylabel('videos', fontsize=12, color=INK)
    save(
        ax, fig, 'Frames per video',
        f'{n_videos} videos, {per_video.min():,}-{per_video.max():,} frames each',
        'frames_per_video.png',
    )

    # class mix per individual
    mix = pd.crosstab(frames['individual'], frames['predicted_pattern'], normalize='index')
    mix = mix.reindex(order_ind)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    style(ax)
    bottom = np.zeros(len(mix))
    for cls, color in CLASS_COLORS.items():
        ax.bar(
            range(len(mix)), mix[cls].to_numpy(), bottom=bottom, color=color, width=0.72,
            edgecolor='white', linewidth=1.0, label=cls,
        )
        bottom += mix[cls].to_numpy()
    ax.set_xticks(range(len(mix)))
    ax.set_xticklabels(order_ind, fontsize=11, color=INK)
    ax.set_xlabel('individual', fontsize=12, color=INK)
    ax.set_ylabel('fraction of individual frames', fontsize=12, color=INK)
    ax.set_ylim(0, 1)
    ax.legend(
        loc='upper center', bbox_to_anchor=(0.5, -0.17), ncol=5, frameon=False, fontsize=11,
    )
    save(ax, fig, 'Class mix per individual', sub, 'class_mix_per_individual.png')


if __name__ == '__main__':
    main()
