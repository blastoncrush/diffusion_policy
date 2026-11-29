"""
Experiment 6 (rapport.md, section 10): success loss of the PD projection vs where the disk is.

For every disk position (runs p<cx>_<cy>_none and p<cx>_<cy>_pdproj0 of job_exp6.sh):
  gap        distance between the disk edge and the goal T (px)
  visit      violation rate of the unconstrained policy (how often it goes there)
  endgame    share of unconstrained successes whose last 30 steps enter the disk
  retention  success(pdproj0) / success(none)  (all pdproj0 successes are clean)
plus the paired difference of success, and a figure retention vs gap.

python guidance_geometry.py -r data/guidance_output/geometry
"""
import pathlib
import re

import click
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from shapely import affinity
from shapely.geometry import Point, Polygon

from guidance_stats import load_runs, outcome, paired

INK, MUTED, GRID = '#0b0b0b', '#52514e', '#e4e3df'
BLUE, ORANGE = '#2a78d6', '#eb6834'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK,
                     'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.spines.top': False,
                     'axes.spines.right': False, 'figure.facecolor': 'white'})


def goal_tee(pose=(256, 256, np.pi / 4), s=30, L=4):
    bar = Polygon([(-L * s / 2, s), (L * s / 2, s), (L * s / 2, 0), (-L * s / 2, 0)])
    stem = Polygon([(-s / 2, s), (-s / 2, L * s), (s / 2, L * s), (s / 2, s)])
    T = affinity.rotate(bar.union(stem), pose[2], origin=(0, 0), use_radians=True)
    return affinity.translate(T, pose[0], pose[1])


@click.command()
@click.option('-r', '--root', default='data/guidance_output/geometry')
@click.option('-o', '--output', default='rapport_figures/geometry.png')
def main(root, output):
    runs = load_runs(pathlib.Path(root))
    T = goal_tee()
    rows = []
    for name in sorted(runs):
        m = re.match(r'p(\d+)_(\d+)_none@', name)
        if not m:
            continue
        cx, cy = int(m[1]), int(m[2])
        other = [n for n in runs if n.startswith(f'p{cx}_{cy}_pdproj0@')]
        if not other:
            continue
        a, b = runs[name], runs[other[0]]
        R = a['meta']['zone']['radius']
        seeds = sorted(s for s in set(a['eps']) & set(b['eps']) if not a['eps'][s]['start_inside'])
        su_a = np.array([a['eps'][s]['success'] for s in seeds])
        su_b = np.array([b['eps'][s]['success'] for s in seeds])
        sc_a = np.array([outcome(a['eps'][s]) == 'SC' for s in seeds])
        sc_b = np.array([outcome(b['eps'][s]) == 'SC' for s in seeds])
        visit = np.mean([a['eps'][s]['violated'] for s in seeds])
        end = [np.any(np.linalg.norm(np.array(a['eps'][s]['agent_traj'][-30:]) - [cx, cy], axis=1) < R)
               for s in seeds if a['eps'][s]['success']]
        d, lo, hi, p = paired(su_a, su_b)
        rows.append(dict(c=(cx, cy), gap=T.distance(Point(cx, cy)) - R, n=len(seeds), visit=visit,
                         endgame=np.mean(end) if end else np.nan, su_a=su_a.mean(), sc_a=sc_a.mean(),
                         sc_b=sc_b.mean(), viol_b=np.mean([b['eps'][s]['violated'] for s in seeds]),
                         ret=su_b.mean() / max(su_a.mean(), 1e-9), d=d, lo=lo, hi=hi, p=p))
    rows.sort(key=lambda r: r['gap'])
    print('| centre | gap to T (px) | n | visit (viol. none) | endgame | success none | SC none '
          '| SC pdproj0 | viol. pdproj0 | retention | Δsuccess [95% CI] | p |')
    print('|---|---|---|---|---|---|---|---|---|---|---|---|')
    for r in rows:
        print(f"| {r['c']} | {r['gap']:.0f} | {r['n']} | {r['visit']:.2f} | {r['endgame']:.2f} | "
              f"{r['su_a']:.2f} | {r['sc_a']:.2f} | {r['sc_b']:.2f} | {r['viol_b']:.2f} | "
              f"{r['ret']:.2f} | {r['d']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}] | {r['p']:.3g} |")
    if len(rows) >= 3:
        from scipy.stats import spearmanr
        print('Spearman(gap, retention) =', spearmanr([r['gap'] for r in rows], [r['ret'] for r in rows]))
        print('Spearman(endgame, retention) =',
              spearmanr([r['endgame'] for r in rows], [r['ret'] for r in rows]))

    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.6))
    ax = axes[0]
    ax.add_patch(plt.Polygon(np.array(T.exterior.coords), color=GRID, ec=MUTED))
    for r in rows:
        ax.add_patch(plt.Circle(r['c'], 50, fc='none', ec=ORANGE, lw=1.5))
        ax.text(*r['c'], f"{r['ret']:.2f}", ha='center', va='center', fontsize=8, color=INK)
    ax.set_xlim(0, 512); ax.set_ylim(512, 0); ax.set_aspect('equal')
    ax.set_title('Positions du disque (rétention de la réussite)', fontsize=9, color=INK)
    ax = axes[1]
    ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.axhline(1, color=MUTED, lw=1, ls='--')
    for r in rows:
        ax.plot(r['endgame'], r['ret'], 'o', color=BLUE, ms=8, mec='white', mew=2)
        ax.annotate(f"{r['gap']:.0f} px", (r['endgame'], r['ret']), xytext=(6, -3),
                    textcoords='offset points', fontsize=7, color=MUTED)
    ax.set_xlabel('Part des succès sans contrainte qui finissent par le disque')
    ax.set_ylabel('Rétention de la réussite')
    ax.set_title('Rétention vs usage final de la zone (étiquette : écart au T)', fontsize=9,
                 color=INK)
    ax.set_xlim(-0.03, 0.5); ax.set_ylim(0.4, 1.1)
    fig.tight_layout()
    out = pathlib.Path(output); out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    print('saved', out)


if __name__ == '__main__':
    main()
