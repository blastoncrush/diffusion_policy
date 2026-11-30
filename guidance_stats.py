"""
Paired statistics for all guidance runs found under a results root.

Every run (a directory with chunk_*/results.json, one entry per lambda) is grouped by
(constraint, checkpoint, set of env seeds). Within a group all runs saw the same initial
conditions, so they are compared *per episode* to the group's baseline (no guidance,
lambda=0, default settings):

  - delta of "success without violation" (SC) and of the violation rate, with a paired
    bootstrap 95% CI and an exact McNemar p-value (Holm-corrected within the group);
  - transition matrix baseline -> method over 4 outcomes
        SC success & clean   SV success & violation   FC failure & clean   FV failure & violation
    rescue = P(SC | baseline SV)   breakage = P(failure | baseline SC);
  - OOD proxy: mean denoising loss of the executed plans, for successes vs failures;
  - empirical feasibility ceiling: fraction of initial conditions solved cleanly by at least
    one run of the group (optimistic: max over many noisy runs).
Only episodes where the agent does not start inside the forbidden region are used.

python guidance_stats.py -r data/guidance_output                       # all groups
python guidance_stats.py -r data/guidance_output --compare "replan/disk_pd_ta8@30" "disk_m25_proj@30"
python guidance_stats.py -r data/guidance_output --check_identical "replan/wall_pd_ta8"
python guidance_stats.py -r data/guidance_output/confirm --pool_models   # pool the 3 model seeds
  (runs named <config>_m<i> are merged across checkpoints; episodes paired by (checkpoint, seed))
Writes <root>/stats_<group>.md (markdown tables, ready for the report).
"""
import glob
import json
import pathlib
from collections import defaultdict

import click
import numpy as np

DEFAULTS = dict(margin=15.0, final_proj=0, best_of_k=1, pd_aware=False, n_action_steps=8,
                proj_target='waypoints', guidance_mode='x0', recurrence=1, sample_seed=0,
                lookahead_k=0, lookahead_plans=0, lookahead_model=None,
                lookahead_dense=0.0, detour=0, detour_margin=0.0,
                resolve_horizon=0, resolve_intent=False, commit=False)
CATS = ['SC', 'SV', 'FC', 'FV']
rng = np.random.default_rng(0)


def outcome(e):
    return ('S' if e['success'] else 'F') + ('V' if e['violated'] else 'C')


def starts_inside(p0, zone):
    p0 = np.asarray(p0, float)
    if zone['type'] == 'multi':
        return any(starts_inside(p0, z) for z in zone['parts'])
    if zone['type'] == 'disk':
        return bool(np.linalg.norm(p0 - zone['center']) < zone['radius'])
    if zone['type'] == 'frame':  # violations only count after entering: nothing excluded
        return False
    a, b = np.asarray(zone['p0'], float), np.asarray(zone['p1'], float)
    L = np.linalg.norm(b - a); u = (b - a) / L; n = np.array([-u[1], u[0]])
    s, h = (p0 - a) @ u, (p0 - a) @ n
    return bool(0 <= s <= L and abs(h) < zone['thickness'] / 2)


def load_runs(root):
    runs = {}  # name@lambda -> dict(meta, episodes by seed)
    # glob.glob follows symlinked run dirs (comparison folders), Path.rglob does not
    for d in sorted({pathlib.Path(f).parent.parent
                     for f in glob.glob(str(root / '**' / 'chunk_*' / 'results.json'), recursive=True)}):
        per_lam, meta = defaultdict(dict), None
        for f in sorted(d.glob('chunk_*/results.json')):
            r = json.load(open(f))
            meta = dict(zone=r['zone'], checkpoint=pathlib.Path(r['checkpoint']).name,
                        method={**DEFAULTS, **r.get('method', {})})
            for l, v in r['runs'].items():
                for e in v['episodes']:
                    e.setdefault('start_inside', starts_inside(e['agent_traj'][0], r['zone']))
                    per_lam[float(l)][e['seed']] = e
        if not per_lam:
            continue
        nmax = max(len(v) for v in per_lam.values())
        for l, eps in per_lam.items():
            if len(eps) == nmax:  # complete lambdas only
                runs[f'{d.relative_to(root)}@{l:g}'] = dict(meta=meta, lam=l, eps=eps)
    return runs


def zone_tag(zone):
    """'' for the default zones of the report, else a short geometry tag (exp. 6 moves the disk)."""
    if zone['type'] == 'multi':
        import hashlib  # stable across processes (hash() of a str is salted)
        return 'm' + hashlib.md5(str(zone['parts']).encode()).hexdigest()[:6]
    if zone['type'] == 'disk':
        c, r = [float(v) for v in zone['center']], float(zone['radius'])
        return '' if (c, r) == ([200.0, 400.0], 50.0) else f'c{c[0]:g}-{c[1]:g}-r{r:g}'
    if zone['type'] == 'frame':
        return 'f' + '-'.join(f'{v:g}' for v in zone['lo'] + zone['hi'])
    return '' if [float(v) for v in zone['p0'] + zone['p1']] == [60.0, 330.0, 200.0, 470.0] else 'other'


def group_key(run):
    m = run['meta']
    seeds = [int(str(s).split(':')[-1]) for s in run['eps']]
    key = (m['zone']['type'], m['checkpoint'], min(seeds), max(seeds))
    tag = zone_tag(m['zone'])
    return key + (tag,) if tag else key


def is_baseline(run):
    m = run['meta']['method']
    # the sampler seed is not a method setting (model m<i> uses sample_seed i)
    return run['lam'] == 0 and all(m[k] == v for k, v in DEFAULTS.items() if k != 'sample_seed')


def paired(a, b, B=10000):
    """a, b: 0/1 arrays over the same episodes. Returns delta, 95% CI, McNemar exact p."""
    d = b.astype(float) - a.astype(float)
    idx = rng.integers(0, len(d), (B, len(d)))
    lo, hi = np.percentile(d[idx].mean(1), [2.5, 97.5])
    n01, n10 = int(((a == 0) & (b == 1)).sum()), int(((a == 1) & (b == 0)).sum())
    n = n01 + n10
    if n == 0:
        p = 1.0
    else:  # exact two-sided binomial test on discordant pairs
        from math import comb
        k = min(n01, n10)
        p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)
    return d.mean(), lo, hi, p


def holm(ps):
    order = np.argsort(ps)
    adj, m, run = np.empty(len(ps)), len(ps), 0.0
    for r, i in enumerate(order):
        run = max(run, (m - r) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def common_seeds(*runs):
    s = set.intersection(*[set(r['eps']) for r in runs])
    return sorted(x for x in s if not runs[0]['eps'][x].get('start_inside', False))


def analyse_group(key, members, root):
    base_name = min((n for n, r in members.items() if is_baseline(r)), key=len, default=None)
    if base_name is None:
        print(f'[{key}] no baseline (lambda=0, default settings): skipped')
        return
    base = members[base_name]
    rows = []
    for name, run in sorted(members.items()):
        if name == base_name:
            continue
        seeds = common_seeds(base, run)
        a = np.array([outcome(base['eps'][s]) == 'SC' for s in seeds])
        b = np.array([outcome(run['eps'][s]) == 'SC' for s in seeds])
        va = np.array([base['eps'][s]['violated'] for s in seeds])
        vb = np.array([run['eps'][s]['violated'] for s in seeds])
        sc = paired(a, b)
        vi = paired(va, vb)
        T = np.zeros((4, 4), int)
        for s in seeds:
            T[CATS.index(outcome(base['eps'][s])), CATS.index(outcome(run['eps'][s]))] += 1
        rescue = T[1, 0] / max(T[1].sum(), 1)
        breakage = T[0, 2:].sum() / max(T[0].sum(), 1)
        ood = [run['eps'][s].get('ood') for s in seeds]
        ood_s = np.mean([o for o, s in zip(ood, seeds) if o is not None and run['eps'][s]['success']] or [np.nan])
        ood_f = np.mean([o for o, s in zip(ood, seeds) if o is not None and not run['eps'][s]['success']] or [np.nan])
        rows.append(dict(name=name, n=len(seeds), sc=b.mean(), d_sc=sc[0], ci_sc=sc[1:3], p_sc=sc[3],
                         viol=vb.mean(), d_v=vi[0], ci_v=vi[1:3], p_v=vi[3],
                         rescue=rescue, breakage=breakage, T=T, ood_s=ood_s, ood_f=ood_f))
    if not rows:
        return
    for r, p in zip(rows, holm(np.array([r['p_sc'] for r in rows]))):
        r['p_sc_holm'] = p
    for r, p in zip(rows, holm(np.array([r['p_v'] for r in rows]))):
        r['p_v_holm'] = p

    seeds_all = common_seeds(base, *members.values())
    ceiling = np.mean([any(outcome(r['eps'][s]) == 'SC' for r in members.values()) for s in seeds_all])
    b_sc = np.mean([outcome(base['eps'][s]) == 'SC' for s in seeds_all])
    b_succ = np.mean([base['eps'][s]['success'] for s in seeds_all])

    title = f'{key[0]} | {key[1]} | seeds {key[2]}-{key[3]}'
    lines = [f'## {title}', '',
             f'Baseline `{base_name}`: SC = {b_sc:.2f}, success = {b_succ:.2f}. '
             f'Empirical feasibility ceiling (SC by at least one of {len(members)} runs, '
             f'n = {len(seeds_all)}): **{ceiling:.2f}**.', '',
             '| run | n | SC | ΔSC [95% CI] | p (Holm) | violation | Δviol [95% CI] | p (Holm) '
             '| rescue | breakage | OOD succ / fail |',
             '|---|---|---|---|---|---|---|---|---|---|---|']
    for r in rows:
        lines.append(f"| `{r['name']}` | {r['n']} | {r['sc']:.2f} | {r['d_sc']:+.2f} "
                     f"[{r['ci_sc'][0]:+.2f}, {r['ci_sc'][1]:+.2f}] | {r['p_sc_holm']:.3g} | "
                     f"{r['viol']:.2f} | {r['d_v']:+.2f} [{r['ci_v'][0]:+.2f}, {r['ci_v'][1]:+.2f}] | "
                     f"{r['p_v_holm']:.3g} | {r['rescue']:.2f} | {r['breakage']:.2f} | "
                     f"{r['ood_s']:.4f} / {r['ood_f']:.4f} |")
    lines += ['', 'Transition matrices (rows: baseline outcome, columns: method outcome; '
              'order SC, SV, FC, FV):', '']
    for r in rows:
        lines.append(f"- `{r['name']}`: " + ' · '.join(
            f"{CATS[i]}→[{', '.join(str(x) for x in r['T'][i])}]" for i in range(4)))
    text = '\n'.join(lines)
    print(text, '\n')
    fname = '_'.join(str(k) for k in key).replace('/', '_').replace('.ckpt', '')
    (root / f'stats_{fname}.md').write_text(text + '\n')


@click.command()
@click.option('-r', '--root', default='data/guidance_output')
@click.option('--compare', nargs=2, default=None, help='two runs "dir@lambda" to compare directly')
@click.option('--check_identical', default=None,
              help='run dir: are the episodes identical across its lambdas?')
@click.option('--pool_models', is_flag=True,
              help='merge runs <config>_m<i> across model checkpoints (paired by checkpoint+seed)')
def main(root, compare, check_identical, pool_models):
    root = pathlib.Path(root)
    runs = load_runs(root)
    if pool_models:
        import re
        pooled = {}
        for n, r in runs.items():
            base, lam = n.split('@')
            name = re.sub(r'_m\d+$', '', base) + '@' + lam
            ck = r['meta']['checkpoint']
            p = pooled.setdefault(name, dict(meta={**r['meta'], 'checkpoint': 'pooled models'},
                                             lam=r['lam'], eps={}))
            p['eps'].update({f'{ck}:{s}': e for s, e in r['eps'].items()})
        runs = pooled
    if check_identical:
        lams = {n: r for n, r in runs.items() if n.split('@')[0] == check_identical}
        names = sorted(lams)
        for a, b in zip(names, names[1:]):
            seeds = common_seeds(lams[a], lams[b])
            same = np.mean([np.allclose(lams[a]['eps'][s]['agent_traj'][:50],
                                        lams[b]['eps'][s]['agent_traj'][:50]) for s in seeds])
            out = np.mean([outcome(lams[a]['eps'][s]) == outcome(lams[b]['eps'][s]) for s in seeds])
            print(f'{a} vs {b}: identical first 50 steps {same:.2f}, same outcome {out:.2f}')
        return
    if compare:
        a, b = runs[compare[0]], runs[compare[1]]
        seeds = common_seeds(a, b)
        for lab, f in [('SC', lambda e: outcome(e) == 'SC'), ('violation', lambda e: e['violated']),
                       ('success', lambda e: e['success'])]:
            x = np.array([f(a['eps'][s]) for s in seeds]); y = np.array([f(b['eps'][s]) for s in seeds])
            d, lo, hi, p = paired(x, y)
            print(f'{lab:>10}: {x.mean():.2f} -> {y.mean():.2f}   delta {d:+.2f} [{lo:+.2f}, {hi:+.2f}]'
                  f'   McNemar p = {p:.3g}   (n = {len(seeds)})')
        return
    groups = defaultdict(dict)
    for n, r in runs.items():
        groups[group_key(r)][n] = r
    for key, members in sorted(groups.items()):
        analyse_group(key, members, root)


if __name__ == '__main__':
    main()
