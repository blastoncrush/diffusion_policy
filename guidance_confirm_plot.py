"""
Figure of experiment 3 (rapport.md, section 7): success without violation and violation rate
per configuration, pooled over the 3 model seeds (95% bootstrap CI over episodes), with the
per-model values as small markers.

python guidance_confirm_plot.py -r data/guidance_output/confirm
"""
import pathlib
import re

import click
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from guidance_stats import load_runs, outcome

INK, MUTED, GRID = '#0b0b0b', '#52514e', '#e4e3df'
BLUE, ORANGE = '#2a78d6', '#eb6834'
MODEL_MARKERS = ['o', 's', '^']
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK,
                     'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.spines.top': False,
                     'axes.spines.right': False, 'figure.facecolor': 'white'})
CONFIGS = ['none', 'guid10', 'proj3', 'm25proj30', 'pd30', 'pdpd30',
           'pdproj0', 'bwpd1', 'dps30', 'dpspdpd30', 'la8h0', 'la8h2', 'lm8h0', 'lm8h2']
rng = np.random.default_rng(0)


def boot_ci(x, B=5000):
    m = x[rng.integers(0, len(x), (B, len(x)))].mean(1)
    return np.percentile(m, [2.5, 97.5])


@click.command()
@click.option('-r', '--root', default='data/guidance_output/confirm')
@click.option('-o', '--output', default='rapport_figures/confirm.png')
def main(root, output):
    runs = load_runs(pathlib.Path(root))
    data = {}  # (constraint, config) -> list over models of (sc array, viol array)
    for name, r in runs.items():
        m = re.match(r'(disk|wall)_(\w+?)_m(\d)@', name)
        if not m:
            continue
        eps = [e for e in r['eps'].values() if not e.get('start_inside', False)]
        sc = np.array([outcome(e) == 'SC' for e in eps], float)
        vi = np.array([e['violated'] for e in eps], float)
        su = np.array([e['success'] for e in eps], float)
        data.setdefault((m[1], m[2]), {})[int(m[3])] = (sc, vi, su)

    fig, axes = plt.subplots(2, 2, figsize=(8.4, 5.2), sharex='col', sharey='row')
    for j, C in enumerate(['disk', 'wall']):
        cfgs = [c for c in CONFIGS if (C, c) in data]
        for i, (k, lab, col) in enumerate([(0, 'P(succès sans violation)', BLUE),
                                           (1, 'Taux de violation', ORANGE)]):
            ax = axes[i, j]
            ax.grid(axis='y', color=GRID, lw=0.8); ax.set_axisbelow(True)
            for x, c in enumerate(cfgs):
                per = data[(C, c)]
                pooled = np.concatenate([per[mi][k] for mi in sorted(per)])
                lo, hi = boot_ci(pooled)
                ax.plot([x, x], [lo, hi], color=col, lw=2, solid_capstyle='round')
                ax.plot(x, pooled.mean(), 'o', color=col, ms=8, mec='white', mew=2, zorder=3)
                for mi in sorted(per):
                    ax.plot(x + 0.22, per[mi][k].mean(), MODEL_MARKERS[mi], ms=4, mfc='none',
                            mec=MUTED, mew=1)
            if i == 0 and (C, 'none') in data:  # unconstrained success of the baseline
                su = np.mean([s for mi in data[(C, 'none')] for s in data[(C, 'none')][mi][2]])
                ax.axhline(su, color=MUTED, lw=1, ls='--')
                ax.text(len(cfgs) - 0.5, su + 0.015, f'réussite sans contrainte ({su:.2f})',
                        ha='right', va='bottom', fontsize=7, color=MUTED)
            ax.set_xticks(range(len(cfgs)))
            ax.set_xticklabels(cfgs, rotation=35, ha='right')
            ax.set_ylim(-0.03, 0.9)
            if j == 0:
                ax.set_ylabel(lab)
            if i == 0:
                ax.set_title({'disk': 'Disque', 'wall': 'Mur'}[C], fontsize=10, color=INK)
    handles = [plt.Line2D([], [], marker='o', ls='', color=MUTED, label='3 modèles regroupés (IC 95 %)')]
    handles += [plt.Line2D([], [], marker=MODEL_MARKERS[i], ls='', mfc='none', mec=MUTED,
                           label=f'train_{i}') for i in range(3)]
    fig.legend(handles=handles, loc='upper center', ncol=4, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out = pathlib.Path(output); out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    print('saved', out)


if __name__ == '__main__':
    main()
