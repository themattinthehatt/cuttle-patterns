"""Slide figures from the eval scoreboard (status: exploratory).

Reads metrics.json from the eval results dir and writes slide-ready PNGs to a `slides/`
subdirectory next to it. Nothing existing is modified.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt

DIR_EVAL = Path('/media/mattw/CUTTLE/results/eval')
DIR_OUT = DIR_EVAL / 'slides'

# one hue per embedder family (fixed order from the reference palette)
FAMILIES = {
    'DINOv3 (frozen)': ('#257de0', 'dinov3'),
    'VGG-19 (frozen)': ('#f47230', 'vgg19'),
    'AE (trained)': ('#00b894', 'resnet'),
    'MSPS-VAE (trained)': ('#6a4ce2', 'msps'),
}
# embedders left out of the slides
EXCLUDE = {'msps-vae-mask_d16_z_all'}
INK = '#191919'
INK_2 = '#666666'
GRID = '#e6e6e6'

LABELS = {
    'dinov3_vitb16_224_cls': 'DINOv3 CLS',
    'dinov3_vitb16_224_meanpatch_taper': 'DINOv3 mean-patch',
    'dinov3_vitb16_224_gram_k64_taper': 'DINOv3 Gram',
    'vgg19_1_448_gram_k64_taper': 'VGG19 L1 Gram',
    'vgg19_5_448_gram_k64_taper': 'VGG19 L5 Gram',
    'vgg19_12345_448_gram_k28_taper': 'VGG19 L1-5 Gram',
    'resnet-18_d16': 'ResNet-18',
    'msps-vae-mask_d16_z_u': 'MSPS-VAE z_u',
    'msps-vae-mask_d16_z_b': 'MSPS-VAE z_b',
    'msps-vae-mask_d16_z_all': 'MSPS-VAE z_all',
}

# manual label offsets (points) to avoid collisions in the scatter
OFFSETS = {
    'dinov3_vitb16_224_cls': (-10, -17),
    'dinov3_vitb16_224_meanpatch_taper': (-10, -3),
    'dinov3_vitb16_224_gram_k64_taper': (8, 2),
    'vgg19_1_448_gram_k64_taper': (8, -4),
    'vgg19_5_448_gram_k64_taper': (10, -8),
    'vgg19_12345_448_gram_k28_taper': (-10, -4),
    'resnet-18_d16': (8, 0),
    'msps-vae-mask_d16_z_u': (8, -4),
    'msps-vae-mask_d16_z_b': (8, 0),
    'msps-vae-mask_d16_z_all': (8, 0),
}


def family_color(name: str) -> str:
    """Return the family colour for an embedder name."""
    for color, key in FAMILIES.values():
        if name.startswith(key):
            return color
    raise ValueError(f'unknown family for {name}')


def style(ax: plt.Axes) -> None:
    """Apply a minimal, recessive axis style."""
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=12)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def legend_handles() -> list:
    """Build family legend handles."""
    return [
        plt.Line2D([], [], marker='o', ls='', color=c, markersize=9, label=n)
        for n, (c, _) in FAMILIES.items()
    ]


def fig_scatter(rows: list[dict]) -> None:
    """Class AMI vs within-class video AMI scatter."""
    fig, ax = plt.subplots(figsize=(10, 6), dpi=200)
    for row in rows:
        name = row['embedder']
        ax.errorbar(
            row['ami_cluster_class_mean'],
            row['ami_cluster_video_within_class_mean'],
            xerr=row['ami_cluster_class_std'],
            yerr=row['ami_cluster_video_within_class_std'],
            fmt='o',
            color=family_color(name),
            markersize=10,
            markeredgecolor='white',
            markeredgewidth=1.5,
            elinewidth=1.5,
        )
        ax.annotate(
            LABELS[name],
            (row['ami_cluster_class_mean'], row['ami_cluster_video_within_class_mean']),
            xytext=OFFSETS[name],
            textcoords='offset points',
            ha='right' if OFFSETS[name][0] < 0 else 'left',
            fontsize=11,
            color=INK,
        )
    style(ax)
    ax.set_xlim(0.12, 0.40)
    ax.set_ylim(0.1, 0.72)
    ax.set_xlabel('Cluster agreement with behavior class (AMI)  →  better', fontsize=13, color=INK)
    ax.set_ylabel('Cluster agreement with video ID (AMI)  ↓  better', fontsize=13, color=INK)
    ax.invert_yaxis()
    ax.set_title(
        'Class signal vs video leakage', loc='left', fontsize=17, color=INK, fontweight='bold',
        pad=26,
    )
    ax.text(
        0.0, 1.02, 'top-right is best; error bars = std across clustering seeds',
        transform=ax.transAxes, fontsize=11, color=INK_2, va='bottom',
    )
    ax.legend(handles=legend_handles(), loc='lower right', frameon=False, fontsize=11)
    fig.tight_layout()
    fig.savefig(DIR_OUT / 'class_vs_video_ami.png', facecolor='white')
    plt.close(fig)


def fig_bars(rows: list[dict], key: str, title: str, subtitle: str, fname: str,
             xlim: tuple[float, float], err_key: str | None = None,
             lower_better: bool = False) -> None:
    """Horizontal bar chart for one metric, sorted descending."""
    # best at the top: barh plots the last row highest
    rows = sorted(rows, key=lambda r: r[key], reverse=lower_better)
    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=200)
    ys = range(len(rows))
    ax.barh(
        list(ys),
        [r[key] for r in rows],
        xerr=[r[err_key] for r in rows] if err_key else None,
        color=[family_color(r['embedder']) for r in rows],
        height=0.62,
        error_kw={'ecolor': INK_2, 'elinewidth': 1.2, 'capsize': 3},
    )
    for y, r in zip(ys, rows):
        ax.text(
            r[key] + (r[err_key] if err_key else 0) + (xlim[1] - xlim[0]) * 0.012, y,
            f'{r[key]:.3f}', va='center', fontsize=11, color=INK,
        )
    ax.set_yticks(list(ys))
    ax.set_yticklabels([LABELS[r['embedder']] for r in rows], fontsize=12, color=INK)
    style(ax)
    ax.grid(axis='y', visible=False)
    ax.set_xlim(*xlim)
    ax.set_title(title, loc='left', fontsize=17, color=INK, fontweight='bold', pad=26)
    ax.text(0.0, 1.02, subtitle, transform=ax.transAxes, fontsize=11, color=INK_2)
    loc_legend = 'upper right' if lower_better else 'lower right'
    ax.legend(handles=legend_handles(), loc=loc_legend, frameon=False, fontsize=11)
    fig.tight_layout()
    fig.savefig(DIR_OUT / fname, facecolor='white')
    plt.close(fig)


def main() -> None:
    """Write all slide figures."""
    DIR_OUT.mkdir(exist_ok=True)
    rows = json.loads((DIR_EVAL / 'metrics.json').read_text())
    rows = [r for r in rows if r['embedder'] not in EXCLUDE]
    fig_scatter(rows)
    fig_bars(
        rows, 'cross_video_knn_accuracy', 'Class decodable across videos (kNN accuracy)',
        'neighbors drawn from other videos only; higher is better', 'cross_video_knn.png',
        (0.0, 0.9),
    )
    fig_bars(
        rows, 'ami_cluster_class_mean', 'Clusters recover behavior class (AMI)',
        'higher is better; error bars = std across clustering seeds', 'ami_class.png',
        (0.0, 0.38), 'ami_cluster_class_std',
    )
    fig_bars(
        rows, 'ami_cluster_video_within_class_mean',
        'Clusters track video identity (AMI, within class)',
        'lower is better; error bars = std across clustering seeds', 'ami_video.png',
        (0.0, 0.75), 'ami_cluster_video_within_class_std', lower_better=True,
    )


if __name__ == '__main__':
    main()
