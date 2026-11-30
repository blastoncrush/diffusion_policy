"""
Hesitation metric (experiment 14): share of the steps an episode spends hesitating near the
constraint. A window of 16 steps is a hesitation if the agent travels more than 80 px but
its net displacement is under 30 % of that, the block moves less than 8 px, and the agent
comes within 45 px of the forbidden region. Episodes are replayed exactly to get the block.

python hesitation.py -r data/guidance_output/exp14
"""
import glob
import json
import pathlib
from collections import defaultdict

import click
import numpy as np

from guidance_figures import replay

W = 16


def zone_dist(p, z):
    """Distance of each point to the forbidden region (0 inside)."""
    if z['type'] == 'multi':
        return np.min([zone_dist(p, q) for q in z['parts']], 0)
    if z['type'] == 'disk':
        return np.maximum(np.linalg.norm(p - np.array(z['center']), axis=1) - z['radius'], 0)
    if z['type'] == 'frame':
        lo, hi = np.array(z['lo']), np.array(z['hi'])
        return np.minimum(p - lo, hi - p).min(1).clip(min=0)
    p0, p1 = np.array(z['p0'], float), np.array(z['p1'], float); d = p1 - p0
    s = np.clip(((p - p0) @ d) / (d @ d), 0, 1)
    return np.maximum(np.linalg.norm(p - (p0 + s[:, None] * d), axis=1) - z['thickness'] / 2, 0)


def hesitation_share(ep, zone):
    B, P = replay(ep['seed'], ep['action_traj'])
    n = len(P) - 1
    hes = np.zeros(max(n, 1), bool)
    dz = zone_dist(P, zone)
    for s in range(0, n - W + 1, 4):
        seg = P[s:s + W + 1]
        L = np.linalg.norm(np.diff(seg, axis=0), axis=1).sum()
        D = np.linalg.norm(seg[-1] - seg[0])
        bm = np.linalg.norm(B[s + W, :2] - B[s, :2]) + 30 * abs(B[s + W, 2] - B[s, 2])
        if L > 80 and D < 0.3 * L and bm < 8 and dz[s:s + W + 1].min() < 45:
            hes[s:s + W] = True
    return float(hes.mean()), n


@click.command()
@click.option('-r', '--root', required=True)
def main(root):
    runs = defaultdict(list)  # config (model index stripped) -> rows
    for f in sorted(glob.glob(str(pathlib.Path(root) / '**' / 'chunk_*' / 'results.json'), recursive=True)):
        run = pathlib.Path(f).parent.parent.name
        cfg = run.rsplit('_m', 1)[0]
        r = json.load(open(f))
        for e in r['runs']['0.0']['episodes']:
            if e['start_inside']:
                continue
            h, n = hesitation_share(e, r['zone'])
            ok = e['success'] and not e['violated']
            runs[cfg].append((ok, e['success'], h, n, e.get('n_trig', 0)))
    print('| run | n | P(SC) | hesitation, successes | hesitation, failures | failures > 20 % | '
          'steps to success | triggers / episode |')
    print('|---|---|---|---|---|---|---|---|')
    for cfg, rows in sorted(runs.items()):
        a = np.array(rows, float)
        sc, fail = a[:, 0] == 1, a[:, 1] == 0
        f = lambda m, c: f'{a[m, c].mean():.3f}' if m.any() else '-'
        print(f'| `{cfg}` | {len(a)} | {sc.mean():.2f} | {f(sc, 2)} | {f(fail, 2)} | '
              f'{np.mean(a[fail, 2] > 0.2) if fail.any() else 0:.2f} | {f(sc, 3)} | {a[:, 4].mean():.1f} |')


if __name__ == '__main__':
    main()
