"""
Analysis of experiment 2 (job_replan.sh): replanning frequency x PD-aware guidance.
python guidance_replan.py -r data/guidance_output/replan
  -> prints a table and writes replan/replan_disk.png
"""
import json
import pathlib

import click
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

INK, MUTED, GRID = '#0b0b0b', '#52514e', '#e4e3df'
TAS = [8, 4, 2]
# (config dir, lambda, label, color, marker) -- fixed categorical order, validated palette
SERIES = [('none', 0.0, 'Sans guidance', '#2a78d6', 'o'),
          ('proj', 0.0, 'Projection seule', '#eb6834', 's'),
          ('proj', 30.0, 'Guidance λ=30 + proj.', '#1baf7a', '^'),
          ('pd', 10.0, 'Guidance PD λ=10 + proj.', '#eda100', 'D'),
          ('pd', 30.0, 'Guidance PD λ=30 + proj.', '#e87ba4', 'v')]
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK,
                     'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.spines.top': False,
                     'axes.spines.right': False, 'figure.facecolor': 'white'})


def load(d):
    runs = {}
    for f in sorted(pathlib.Path(d).glob('chunk_*/results.json')):
        for l, v in json.load(open(f))['runs'].items():
            runs.setdefault(float(l), []).extend(v['episodes'])
    if not runs:
        return {}
    nmax = max(len(e) for e in runs.values())
    return {l: e for l, e in runs.items() if len(e) == nmax}


def metrics(eps):
    feas = [e for e in eps if not e['start_inside']]
    n = len(feas)
    f = lambda key: np.array([key(e) for e in feas], float)
    ok = f(lambda e: e['success'] and not e['violated'])
    return dict(n=n, ok=ok.mean(), ok_se=np.sqrt(ok.mean() * (1 - ok.mean()) / n),
                viol=f(lambda e: e['violated']).mean(), succ=f(lambda e: e['success']).mean(),
                cmd=f(lambda e: e['cmd_violated']).mean(),
                track=f(lambda e: e['violated'] and not e['cmd_violated']).mean())


@click.command()
@click.option('-r', '--root', default='data/guidance_output/replan')
def main(root):
    root = pathlib.Path(root)
    print('success without violation / violation decomposition (feasible starts only)')
    print(f"{'run':<22}{'lambda':>7}{'n':>5}{'succ&noviol':>16}{'viol':>7}{'cmd':>7}"
          f"{'track':>7}{'succ':>7}")
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        for l, eps in sorted(load(d).items()):
            m = metrics(eps)
            print(f"{d.name:<22}{l:>7g}{m['n']:>5}{m['ok']:>10.2f} ± {m['ok_se']:.2f}"
                  f"{m['viol']:>7.2f}{m['cmd']:>7.2f}{m['track']:>7.2f}{m['succ']:>7.2f}")
    print('viol = agent entered the zone; cmd = the commanded actions themselves entered it;'
          ' track = violation while no command did (PD tracking only)')

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    panels = [('ok', 'Réussite sans violation'), ('viol', 'Taux de violation'),
              ('track', 'Violations dues au seul suivi PD')]
    for ax, (key, ylab) in zip(axes, panels):
        ax.grid(axis='y', color=GRID, lw=0.8); ax.set_axisbelow(True)
        for cfg, lam, lab, col, mk in SERIES:
            xs, ys = [], []
            for i, ta in enumerate(TAS):
                runs = load(root / f'disk_{cfg}_ta{ta}')
                if lam in runs:
                    xs.append(i); ys.append(metrics(runs[lam])[key])
            if xs:
                ax.plot(xs, ys, color=col, lw=2, marker=mk, ms=7, mec='white', mew=1.5, label=lab)
        ax.set_xticks(range(len(TAS)), [str(t) for t in TAS])
        ax.set_xlabel('Actions exécutées avant replanification')
        ax.set_ylabel(ylab)
        ax.set_ylim(0, 1)
    axes[0].legend(frameon=False, fontsize=8, loc='upper left')
    fig.suptitle('Disque : fréquence de replanification × guidance consciente du suivi PD',
                 fontsize=10, color=INK)
    fig.tight_layout()
    out = root / 'replan_disk.png'
    fig.savefig(out, dpi=200)
    print('saved', out)


if __name__ == '__main__':
    main()
