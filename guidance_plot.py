"""
Figures for guidance_experiment.py.
python guidance_plot.py -i data/guidance_output/results.json --lam_show 30
"""
import json
import pathlib

import click
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

BLUE, ORANGE, INK, MUTED, GRID = '#2a78d6', '#eb6834', '#0b0b0b', '#52514e', '#e4e3df'
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK,
                     'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.spines.top': False,
                     'axes.spines.right': False, 'figure.facecolor': 'white'})


def tee_polygons(x, y, angle, scale=30, length=4):
    v1 = np.array([(-length*scale/2, scale), (length*scale/2, scale), (length*scale/2, 0), (-length*scale/2, 0)])
    v2 = np.array([(-scale/2, scale), (-scale/2, length*scale), (scale/2, length*scale), (scale/2, scale)])
    R = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    return [v @ R.T + np.array([x, y]) for v in (v1, v2)]


def draw_scene(ax, zone):
    for poly in tee_polygons(256, 256, np.pi/4):
        ax.fill(*poly.T, color='#9ccc65', alpha=0.35, lw=0)
    if zone.get('type', 'disk') == 'disk':
        c = zone['center']
        ax.add_patch(plt.Circle(c, zone['radius'], color=ORANGE, alpha=0.18, lw=0))
        ax.add_patch(plt.Circle(c, zone['radius'], fill=False, ec=ORANGE, lw=1.5))
        ax.text(c[0], c[1], 'zone\ninterdite', ha='center', va='center', fontsize=8, color=INK)
    else:
        (x0, y0), (x1, y1) = zone['p0'], zone['p1']
        u = np.array([x1 - x0, y1 - y0]); u = u / np.linalg.norm(u)
        nrm = np.array([-u[1], u[0]]) * zone['thickness'] / 2
        rect = np.array([[x0, y0] + nrm, [x1, y1] + nrm, [x1, y1] - nrm, [x0, y0] - nrm])
        ax.fill(*rect.T, color=ORANGE, alpha=0.35, lw=0)
        ax.plot(*np.vstack([rect, rect[:1]]).T, color=ORANGE, lw=1.2)
        ax.text((x0 + x1) / 2 + 12, (y0 + y1) / 2 - 12, 'mur virtuel', fontsize=8, color=INK,
                rotation=-np.degrees(np.arctan2(y1 - y0, x1 - x0)), ha='left', va='bottom')
    ax.set_xlim(0, 512); ax.set_ylim(512, 0)  # image convention: y down
    ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True); s.set_color(GRID)


@click.command()
@click.option('-i', '--input', 'inp', default='data/guidance_output/disk')
@click.option('--lam_show', default=None, type=float, help='lambda shown against lambda=0 in the rollout figure')
@click.option('--n_traj', default=8, type=int)
def main(inp, lam_show, n_traj):
    # inp: a results.json, or a directory of chunk_*/results.json to merge
    p = pathlib.Path(inp)
    files = sorted(p.glob('chunk_*/results.json')) if p.is_dir() else [p]
    out = p if p.is_dir() else p.parent
    zone, runs = None, {}
    for f in files:
        r = json.load(open(f))
        zone = r['zone']
        for l, v in r['runs'].items():
            runs.setdefault(l, {'episodes': []})['episodes'] += v['episodes']
    for v in runs.values():
        e = sorted(v['episodes'], key=lambda e: e['seed'])
        v['episodes'] = e
        v['summary'] = dict(success_rate=np.mean([x['success'] for x in e]),
                            mean_score=np.mean([x['max_reward'] for x in e]),
                            violation_rate=np.mean([x['violated'] for x in e]),
                            frac_time_inside=np.mean([x['frac_inside'] for x in e]))
    # keep only lambdas with complete data
    nmax = max(len(v['episodes']) for v in runs.values())
    runs = {l: v for l, v in runs.items() if len(v['episodes']) == nmax}
    for l in sorted(runs, key=float):
        print(f"lambda={float(l):g}  " + "  ".join(f"{k}={x:.3f}" for k, x in runs[l]['summary'].items()))
    lams = sorted(runs, key=float)
    S = {k: [runs[l]['summary'][k] for l in lams] for k in runs[lams[0]]['summary']}
    n = len(runs[lams[0]]['episodes'])

    # --- Figure 1: success / violation vs lambda (categorical x: lambdas are ~log spaced)
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    x = np.arange(len(lams))
    ax.grid(axis='y', color=GRID, lw=0.8); ax.set_axisbelow(True)
    for key, col, lab in [('success_rate', BLUE, 'Taux de réussite'),
                          ('violation_rate', ORANGE, 'Taux de violation')]:
        y = np.array(S[key])
        ax.plot(x, y, color=col, lw=2, marker='o', ms=7, mec='white', mew=1.5, label=lab)
        ax.annotate(lab, (x[-1], y[-1]), xytext=(8, 0), textcoords='offset points',
                    va='center', color=INK, fontsize=9)
    ax.plot(x, S['mean_score'], color=BLUE, lw=1.2, ls='--', label='Score moyen (couverture)')
    ax.set_xticks(x, [f'{float(l):g}' for l in lams])
    ax.set_xlabel('Échelle de guidance λ'); ax.set_ylabel(f'Fraction des épisodes (n={n})')
    ax.set_ylim(-0.03, 1.03); ax.set_xlim(-0.3, len(lams) - 0.3 + 1.2)
    ax.legend(frameon=False, loc='center left', fontsize=8)
    fig.tight_layout(); fig.savefig(out / 'guidance_vs_lambda.png', dpi=200)

    # --- Figure 2: rollouts lambda=0 vs lambda=lam_show, on episodes that violated at lambda=0
    if lam_show is None:
        lam_show = float(lams[-1])
    key_show = min(lams, key=lambda l: abs(float(l) - lam_show))
    base = runs[lams[0]]['episodes']
    pick = [i for i, e in enumerate(base) if e['violated']][:n_traj]
    fig, axes = plt.subplots(1, 2, figsize=(8, 4.2))
    for ax, l in zip(axes, [lams[0], key_show]):
        draw_scene(ax, zone)
        eps = runs[l]['episodes']
        for i in pick:
            p = np.array(eps[i]['agent_traj'])
            col = ORANGE if eps[i]['violated'] else BLUE
            ax.plot(p[:, 0], p[:, 1], color=col, lw=1.2, alpha=0.85)
            ax.plot(*p[0], 'o', color=col, ms=4)
        s = runs[l]['summary']
        ax.set_title(f"λ = {float(l):g}   réussite {s['success_rate']:.0%} · violation {s['violation_rate']:.0%}",
                     fontsize=9, color=INK)
    fig.text(0.5, 0.02, f'Trajectoires de l\'agent ({len(pick)} graines violant la zone à λ=0). '
             'Orange : traverse la zone ; bleu : la contourne. Vert : cible T.',
             ha='center', fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.05, 1, 1)); fig.savefig(out / 'guidance_rollouts.png', dpi=200)
    print('saved to', out)


if __name__ == '__main__':
    main()
