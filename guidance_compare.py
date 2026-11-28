"""
Compare guidance variants (guidance only / larger margin / final projection / best-of-K).
Each variant directory holds chunk_*/results.json produced by guidance_experiment.py.

python guidance_compare.py -r data/guidance_output --constraint disk
  -> looks for data/guidance_output/disk{,_m25,_proj,_m25_proj,_bok16}/chunk_*/results.json
  -> writes data/guidance_output/compare_disk.png and prints a table.
"""
import json
import pathlib

import click
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

INK, MUTED, GRID = '#0b0b0b', '#52514e', '#e4e3df'
# (suffix, label, color, marker) -- fixed categorical order, validated palette
VARIANTS = [('', 'Guidance (marge 15)', '#2a78d6', 'o'),
            ('_m25', 'Guidance, marge 25', '#eb6834', 's'),
            ('_proj', 'Guidance + projection', '#1baf7a', '^'),
            ('_m25_proj', 'Marge 25 + projection', '#eda100', 'D'),
            ('_bok16', 'Guidance + best-of-16', '#e87ba4', 'v')]
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK,
                     'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.spines.top': False,
                     'axes.spines.right': False, 'figure.facecolor': 'white'})


def starts_inside(p0, zone):
    p0 = np.asarray(p0, float)
    if zone['type'] == 'disk':
        return bool(np.linalg.norm(p0 - zone['center']) < zone['radius'])
    a, b = np.asarray(zone['p0'], float), np.asarray(zone['p1'], float)
    L = np.linalg.norm(b - a); u = (b - a) / L; n = np.array([-u[1], u[0]])
    s, h = (p0 - a) @ u, (p0 - a) @ n
    return bool(0 <= s <= L and abs(h) < zone['thickness'] / 2)


def load(d):
    runs = {}
    for f in sorted(pathlib.Path(d).glob('chunk_*/results.json')):
        r = json.load(open(f))
        for l, v in r['runs'].items():
            for e in v['episodes']:
                # older results have no 'start_inside': recompute from the first position
                e.setdefault('start_inside', starts_inside(e['agent_traj'][0], r['zone']))
            runs.setdefault(float(l), []).extend(v['episodes'])
    if not runs:
        return None
    nmax = max(len(e) for e in runs.values())
    return {l: e for l, e in sorted(runs.items()) if len(e) == nmax}  # complete lambdas only


def metrics(eps):
    feas = [e for e in eps if not e.get('start_inside', False)]
    ok = np.array([e['success'] and not e['violated'] for e in feas], float)
    viol = np.array([e['violated'] for e in feas], float)
    succ = np.array([e['success'] for e in feas], float)
    n = len(feas)
    se = lambda x: np.sqrt(x.mean() * (1 - x.mean()) / n)
    return dict(n=n, ok=ok.mean(), ok_se=se(ok), viol=viol.mean(), succ=succ.mean(),
                score=np.mean([e['max_reward'] for e in feas]))


@click.command()
@click.option('-r', '--root', default='data/guidance_output')
@click.option('--constraint', type=click.Choice(['disk', 'wall']), default='disk')
def main(root, constraint):
    root = pathlib.Path(root)
    data = []
    for suf, lab, col, mk in VARIANTS:
        runs = load(root / f'{constraint}{suf}')
        if runs is None:
            continue
        data.append((lab, col, mk, {l: metrics(e) for l, e in runs.items()}))
    if not data:
        raise SystemExit(f'no results under {root}/{constraint}*')

    print(f'{constraint}: success without violation (feasible starts only), mean ± s.e.')
    print(f"{'variant':<24}{'lambda':>7}{'n':>5}{'succ&noviol':>16}{'violation':>11}{'success':>9}{'score':>8}")
    for lab, _, _, M in data:
        for l, m in M.items():
            print(f"{lab:<24}{l:>7g}{m['n']:>5}{m['ok']:>10.2f} ± {m['ok_se']:.2f}"
                  f"{m['viol']:>11.2f}{m['succ']:>9.2f}{m['score']:>8.3f}")

    lams = sorted({l for *_, M in data for l in M})
    xpos = {l: i for i, l in enumerate(lams)}  # lambdas are ~log spaced: categorical x
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

    # left: success without violation vs lambda
    ax1.grid(axis='y', color=GRID, lw=0.8); ax1.set_axisbelow(True)
    for lab, col, mk, M in data:
        x = np.array([xpos[l] for l in M]); y = np.array([m['ok'] for m in M.values()])
        e = np.array([m['ok_se'] for m in M.values()])
        ax1.fill_between(x, y - e, y + e, color=col, alpha=0.12, lw=0)
        ax1.plot(x, y, color=col, lw=2, marker=mk, ms=7, mec='white', mew=1.5, label=lab)
    ax1.set_xticks(range(len(lams)), [f'{l:g}' for l in lams])
    ax1.set_xlabel('Échelle de guidance λ')
    ax1.set_ylabel('Réussite sans violation')
    ax1.set_ylim(0, 1)
    ax1.legend(frameon=False, fontsize=8, loc='upper left')

    # right: trade-off violation vs success, one curve per variant (points = lambdas)
    ax2.grid(color=GRID, lw=0.8); ax2.set_axisbelow(True)
    for lab, col, mk, M in data:
        v = [m['viol'] for m in M.values()]; s = [m['succ'] for m in M.values()]
        ax2.plot(v, s, color=col, lw=1.5, marker=mk, ms=7, mec='white', mew=1.5)
        for l, vi, si in zip(M, v, s):
            if l in (min(M), max(M)):
                ax2.annotate(f'λ={l:g}', (vi, si), xytext=(5, 4), textcoords='offset points',
                             fontsize=7, color=MUTED)
    ax2.set_xlabel('Taux de violation (← mieux)')
    ax2.set_ylabel('Taux de réussite (↑ mieux)')
    ax2.set_xlim(-0.02, 1); ax2.set_ylim(0, 1)
    title = {'disk': 'Zone interdite (disque)', 'wall': 'Mur virtuel'}[constraint]
    fig.suptitle(f'{title} : comparaison des variantes (n = {data[0][3][lams[0]]["n"]} '
                 'épisodes faisables par point, bande = ±1 e.s.)', fontsize=10, color=INK)
    fig.tight_layout()
    out = root / f'compare_{constraint}.png'
    fig.savefig(out, dpi=200)
    print('saved', out)


if __name__ == '__main__':
    main()
