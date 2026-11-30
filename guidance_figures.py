"""
Figures of experiments 7 and 8 (rapport.md, sections 11-12), from data/guidance_output/confirm.
Configs that are not there yet (e.g. lm8h2 before experiment 8 is fetched) are skipped.

  results_ladder.png    P(success without violation) per method, 3 models pooled, 95% CI
  results_outcomes.png  share of SC / FC / SV / FV outcomes per method
  results_tests.png     pre-registered paired differences with 95% CI
  gallery_disk.png, gallery_wall.png
                        same initial condition, one column per method: obstacle, goal T,
                        initial and final block, agent path coloured by time, violations
  episode_<C>_<seed>.gif  (--gif) the same, animated

Block trajectories are not stored: they are rebuilt by replaying the executed commands in the
env (legacy reset, as in the runs). The replay is exact (checked on agent path, success and
max coverage).

python guidance_figures.py                       # all static figures
python guidance_figures.py --gif disk:4300107    # + animation of one episode (model --model)
"""
import pathlib

import click
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, Polygon as MplPolygon

from guidance_experiment import violations
from guidance_stats import load_runs, outcome, paired

INK, MUTED, GRID, SURF = '#0b0b0b', '#52514e', '#e4e3df', '#ffffff'
BLUE, ORANGE, AQUA, RED = '#2a78d6', '#eb6834', '#1baf7a', '#e34948'
LIGHT_BLUE, LIGHT_ORANGE, GREY = '#a9c8ef', '#f6bea6', '#b9b8b2'
FAMILY = {'base': (MUTED, 'Référence'), 'proj': (BLUE, 'Projection PD (filtre)'),
          'oracle': (ORANGE, 'Sélection · simulateur (borne sup.)'),
          'learned': (AQUA, 'Sélection · modèle appris')}
METHODS = {
    'disk': [('none', 'Sans contrainte', 'base'), ('pdproj0', 'Projection PD', 'proj'),
             ('la8h0', 'Sélection 8 pas', 'oracle'), ('la8h2', 'Sélection 24 pas', 'oracle'),
             ('lm8h0', 'Sélection 8 pas', 'learned'), ('lm8h2', 'Sélection 24 pas', 'learned')],
    'wall': [('none', 'Sans contrainte', 'base'), ('pdproj0', 'Projection PD', 'proj'),
             ('la8h2', 'Sélection 24 pas', 'oracle'), ('lm8h2', 'Sélection 24 pas', 'learned')]}
GALLERY = ['none', 'pdproj0', 'la8h2', 'lm8h2']
SHORT = {'none': 'Policy seule', 'pdproj0': 'Projection PD',
         'la8h2': 'Sélection · simulateur', 'lm8h2': 'Sélection · modèle appris'}
TIME_CMAP = LinearSegmentedColormap.from_list('t', ['#bcd5f3', '#2a78d6', '#0d3a73'])
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK,
                     'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.spines.top': False,
                     'axes.spines.right': False, 'figure.facecolor': SURF,
                     'axes.facecolor': SURF})
rng = np.random.default_rng(0)


def fr(x, nd=2, sign=False):
    return (f'{x:+.{nd}f}' if sign else f'{x:.{nd}f}').replace('.', ',')


# ------------------------------------------------------------------ data
class Data:
    """Pooled episodes per (constraint, config): dict (model, seed) -> episode."""

    def __init__(self, root):
        roots = [root] if isinstance(root, (str, pathlib.Path)) else root  # several roots merge
        self.runs = {}
        for r in roots:
            self.runs.update(load_runs(pathlib.Path(r)))
        self.zone = {}
        for C in ('disk', 'wall'):
            k = [n for n in self.runs if n.startswith(f'{C}_none_m0@')]
            if k:
                self.zone[C] = self.runs[k[0]]['meta']['zone']
        self.cache = {}

    def get(self, C, cfg):
        if C not in self.zone:  # other constraints (e.g. frame130): zone of their 'none' run
            k = [n for n in self.runs if n.startswith(f'{C}_none_m')]
            if not k:
                return None
            self.zone[C] = self.runs[k[0]]['meta']['zone']
        if (C, cfg) in self.cache:
            return self.cache[(C, cfg)]
        out = {}
        for m in range(3):
            k = [n for n in self.runs if n.startswith(f'{C}_{cfg}_m{m}@')]
            if not k:
                continue
            for s, e in self.runs[k[0]]['eps'].items():
                seed = int(str(s).split(':')[-1])
                e = dict(e)
                # violation and start w.r.t. the REAL zone (the 'free' control moves it away)
                inside, e['violated'] = violations(np.array(e['agent_traj']), self.zone[C])
                e['start_inside'] = bool(inside[0])
                out[(m, seed)] = e
        self.cache[(C, cfg)] = out or None
        return self.cache[(C, cfg)]

    def common(self, C, cfgs):
        sets = [self.get(C, c) for c in cfgs]
        if any(s is None for s in sets):
            return None
        keys = set.intersection(*[set(s) for s in sets])
        return sorted(k for k in keys if not sets[0][k]['start_inside'])


def boot_ci(x, B=5000):
    m = x[rng.integers(0, len(x), (B, len(x)))].mean(1)
    return np.percentile(m, [2.5, 97.5])


# ------------------------------------------------------------------ fig 1: ladder
def fig_ladder(D, out):
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9), sharex=True)
    for ax, C in zip(axes, ('disk', 'wall')):
        meth = [m for m in METHODS[C] if D.get(C, m[0]) is not None]
        keys = D.common(C, [m[0] for m in meth])
        ax.grid(axis='x', color=GRID, lw=0.8); ax.set_axisbelow(True)
        none = D.get(C, 'none')
        su = np.mean([none[k]['success'] for k in keys])
        ax.axvline(su, color=MUTED, lw=1, ls='--')
        ax.text(su, len(meth) - 0.35, f'réussite sans contrainte ({fr(su)})', ha='center',
                va='bottom', fontsize=7, color=MUTED,
                bbox=dict(fc=SURF, ec='none', pad=1.5))
        free = D.get(C, 'freela8h2')
        if free is not None:
            kf = [k for k in keys if k in free]
            sf = np.mean([free[k]['success'] for k in kf])
            ax.axvline(sf, color=ORANGE, lw=1, ls=':')
            ax.text(sf + 0.012, (len(meth) - 1) / 2, f'sélection sim. sans contrainte ({fr(sf)})',
                    ha='left', va='center', rotation=90, fontsize=7, color=MUTED)
        for i, (cfg, lab, fam) in enumerate(meth):
            y = len(meth) - 1 - i
            eps = D.get(C, cfg)
            sc = np.array([outcome(eps[k]) == 'SC' for k in keys], float)
            vi = np.mean([eps[k]['violated'] for k in keys])
            lo, hi = boot_ci(sc)
            col = FAMILY[fam][0]
            ax.plot([lo, hi], [y, y], color=col, lw=2.5, solid_capstyle='round')
            ax.plot(sc.mean(), y, 'o', color=col, ms=9, mec=SURF, mew=2, zorder=3)
            ax.text(hi + 0.02, y, fr(sc.mean()), va='center', fontsize=8, color=INK)
            if vi > 0:
                ax.text(hi + 0.13, y, f'(viol. {fr(vi)})', va='center', ha='left', fontsize=7,
                        color=RED)
        ax.set_yticks(range(len(meth)))
        ax.set_yticklabels([m[1] for m in meth][::-1])
        ax.set_xlim(0, 1.0); ax.set_ylim(-1.1, len(meth) + 0.3)
        ax.set_xlabel('P(succès sans violation), 3 modèles, IC 95 %')
        ax.set_title({'disk': f'Disque (n = {len(keys)})', 'wall': f'Mur (n = {len(keys)})'}[C],
                     fontsize=10, color=INK, loc='left')
        ax.spines['left'].set_visible(False); ax.tick_params(axis='y', length=0)
    fams = {f for C in METHODS for (c, _, f) in METHODS[C] if D.get(C, c) is not None}
    handles = [plt.Line2D([], [], marker='o', ls='', ms=8, color=FAMILY[f][0], label=FAMILY[f][1])
               for f in FAMILY if f in fams]
    fig.legend(handles=handles, loc='upper center', ncol=len(handles), frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(out / 'results_ladder.png', dpi=200); plt.close(fig)


# ------------------------------------------------------------------ fig 2: outcomes
def fig_outcomes(D, out):
    cats = [('SC', 'Succès, sans violation', BLUE), ('FC', 'Échec, sans violation', LIGHT_BLUE),
            ('SV', 'Succès, avec violation', ORANGE), ('FV', 'Échec, avec violation', LIGHT_ORANGE)]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.4), sharex=True)
    for ax, C in zip(axes, ('disk', 'wall')):
        meth = [m for m in METHODS[C] if D.get(C, m[0]) is not None]
        keys = D.common(C, [m[0] for m in meth])
        for i, (cfg, lab, fam) in enumerate(meth):
            y = len(meth) - 1 - i
            eps = D.get(C, cfg)
            oc = [outcome(eps[k]) for k in keys]
            x0 = 0.0
            for c, _, col in cats:
                w = oc.count(c) / len(oc)
                if w > 0:
                    ax.barh(y, w, left=x0, color=col, height=0.62, ec=SURF, lw=2)
                    if w >= 0.07:
                        ax.text(x0 + w / 2, y, f'{100 * w:.0f}',
                                ha='center', va='center', fontsize=7,
                                color=SURF if c in ('SC', 'SV') else INK)
                x0 += w
        ax.set_yticks(range(len(meth)))
        ax.set_yticklabels([f'{m[1]}' + {'oracle': ' · sim.', 'learned': ' · appris'}.get(m[2], '')
                            for m in meth][::-1])
        ax.set_xlim(0, 1); ax.set_xlabel('Part des épisodes (%)')
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1]); ax.set_xticklabels(['0', '25', '50', '75', '100'])
        ax.set_title({'disk': 'Disque', 'wall': 'Mur'}[C], fontsize=10, color=INK, loc='left')
        ax.spines['left'].set_visible(False); ax.tick_params(axis='y', length=0)
    handles = [plt.Rectangle((0, 0), 1, 1, color=col, label=lab) for _, lab, col in cats]
    fig.legend(handles=handles, loc='upper center', ncol=4, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(out / 'results_outcomes.png', dpi=200); plt.close(fig)


# ------------------------------------------------------------------ fig 3: paired tests
TESTS = [  # label, constraint, (cfg, metric) baseline, (cfg, metric) method, family
    ('H7a  sélection sim. 24 pas − projection', 'disk', ('pdproj0', 'SC'), ('la8h2', 'SC'), 'oracle'),
    ('H7b  sélection sim. 24 pas − 8 pas', 'disk', ('la8h0', 'SC'), ('la8h2', 'SC'), 'oracle'),
    ('H7c  mur : sélection sim. − projection', 'wall', ('pdproj0', 'SC'), ('la8h2', 'SC'), 'oracle'),
    ('H8a  sélection apprise 24 pas − projection', 'disk', ('pdproj0', 'SC'), ('lm8h2', 'SC'), 'learned'),
    ('H8b  mur : sélection apprise − projection', 'wall', ('pdproj0', 'SC'), ('lm8h2', 'SC'), 'learned'),
    ('modèle appris − simulateur (24 pas)', 'disk', ('la8h2', 'SC'), ('lm8h2', 'SC'), 'learned'),
    ('mur : modèle appris − simulateur', 'wall', ('la8h2', 'SC'), ('lm8h2', 'SC'), 'learned'),
    ('sélection sim. contrainte − sans contrainte', 'disk', ('freela8h2', 'S'), ('la8h2', 'SC'), 'base'),
]


def fig_tests(D, out):
    rows = []
    for lab, C, (ca, ma), (cb, mb), fam in TESTS:
        keys = D.common(C, [ca, cb])
        if keys is None:
            continue
        A, B = D.get(C, ca), D.get(C, cb)
        val = lambda e, m: (e['success'] if m == 'S' else outcome(e) == 'SC')
        a = np.array([val(A[k], ma) for k in keys], int)
        b = np.array([val(B[k], mb) for k in keys], int)
        d, lo, hi, p = paired(a, b)
        rows.append((lab, d, lo, hi, p, fam, len(keys)))
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(10, 0.45 * len(rows) + 1.3))
    ax.grid(axis='x', color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.axvline(0, color=MUTED, lw=1)
    for i, (lab, d, lo, hi, p, fam, n) in enumerate(rows):
        y = len(rows) - 1 - i
        col = FAMILY[fam][0]
        ax.plot([lo, hi], [y, y], color=col, lw=2.5, solid_capstyle='round')
        ax.plot(d, y, 'o', color=col, ms=8, mec=SURF, mew=2, zorder=3)
        ax.text(1.02, y, f'{fr(d, sign=True)} [{fr(lo, sign=True)} ; {fr(hi, sign=True)}]   '
                f'p = {p:.1g}'.replace('.', ','),
                transform=ax.get_yaxis_transform(), ha='left', va='center', fontsize=7.5, color=INK)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows][::-1])
    ax.set_xlabel('Différence appariée de P(succès sans violation), IC 95 % (bootstrap)')
    ax.spines['left'].set_visible(False); ax.tick_params(axis='y', length=0)
    lim = max(0.3, max(abs(r[2]) for r in rows) + 0.05, max(abs(r[3]) for r in rows) + 0.05)
    ax.set_xlim(-lim, lim); ax.set_ylim(-0.6, len(rows) - 0.4)
    # H8c: share of the oracle gain kept by the learned model
    t = D.common('disk', ['pdproj0', 'la8h2', 'lm8h2'])
    if t is not None:
        sc = {c: np.mean([outcome(D.get('disk', c)[k]) == 'SC' for k in t]) for c in ('pdproj0', 'la8h2', 'lm8h2')}
        share = (sc['lm8h2'] - sc['pdproj0']) / max(sc['la8h2'] - sc['pdproj0'], 1e-9)
        ax.set_title(f'H8c : part du gain oracle conservée par le modèle appris = {fr(share)} '
                     f'(critère ≥ 0,5)', fontsize=9, color=INK, loc='left')
    fig.tight_layout(rect=(0, 0, 0.8, 1))
    fig.savefig(out / 'results_tests.png', dpi=200); plt.close(fig)


# ------------------------------------------------------------------ replay + drawing
def tee_world(pose, s=30.0, L=4.0):
    """The two convex parts of the T (body frame of pusht_env.add_tee) in world coordinates."""
    bar = np.array([[-L * s / 2, s], [L * s / 2, s], [L * s / 2, 0], [-L * s / 2, 0]])
    stem = np.array([[-s / 2, s], [-s / 2, L * s], [s / 2, L * s], [s / 2, s]])
    c, sn = np.cos(pose[2]), np.sin(pose[2])
    R = np.array([[c, -sn], [sn, c]])
    return [v @ R.T + np.asarray(pose[:2]) for v in (bar, stem)]


def replay(seed, actions):
    """Exact replay of an episode. Returns block poses (T+1,3) and agent positions (T+1,2)."""
    from diffusion_policy.env.pusht.pusht_keypoints_env import PushTKeypointsEnv
    env = PushTKeypointsEnv(legacy=True, keypoint_visible_rate=1.0, agent_keypoints=False,
                            **PushTKeypointsEnv.genenerate_keypoint_manager_params())
    env.seed(int(seed)); env.reset()
    B, P = [[*env.block.position, env.block.angle]], [list(env.agent.position)]
    for a in actions:
        env.step(np.asarray(a))
        B.append([*env.block.position, env.block.angle]); P.append(list(env.agent.position))
    return np.array(B), np.array(P)


def draw_zone(ax, zone):
    if zone['type'] == 'multi':
        for z in zone['parts']:
            draw_zone(ax, z)
        return
    kw = dict(fc=ORANGE, alpha=0.18, ec='none', zorder=1)
    ekw = dict(fc='none', ec=ORANGE, lw=1.5, hatch='////', zorder=1)
    if zone['type'] == 'disk':
        for k in (kw, ekw):
            ax.add_patch(Circle(zone['center'], zone['radius'], **k))
    elif zone['type'] == 'frame':  # forbidden = everything outside the rectangle
        (x0, y0), (x1, y1) = zone['lo'], zone['hi']
        ring = [(0, 0, 512, y0), (0, y1, 512, 512 - y1), (0, y0, x0, y1 - y0), (x1, y0, 512 - x1, y1 - y0)]
        for x, y, w, h in ring:
            ax.add_patch(plt.Rectangle((x, y), w, h, fc=ORANGE, alpha=0.18, ec='none', zorder=1))
            ax.add_patch(plt.Rectangle((x, y), w, h, fc='none', hatch='//', zorder=1,
                                       edgecolor=ORANGE, lw=0, alpha=0.35))
        ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fc='none', ec=ORANGE, lw=1.5, zorder=1))
    else:
        p0, p1 = np.array(zone['p0'], float), np.array(zone['p1'], float)
        u = (p1 - p0) / np.linalg.norm(p1 - p0); n = np.array([-u[1], u[0]]) * zone['thickness'] / 2
        poly = np.array([p0 + n, p1 + n, p1 - n, p0 - n])
        for k in (kw, ekw):
            ax.add_patch(MplPolygon(poly, **k))


def draw_tee(ax, pose, **kw):
    for part in tee_world(pose):
        ax.add_patch(MplPolygon(part, **kw))


def draw_panel(ax, zone, ep, B, P, t=None, title=None):
    """Draw one episode up to step t (None = whole episode)."""
    T = len(P) - 1 if t is None else min(t, len(P) - 1)
    ax.set_xlim(0, 512); ax.set_ylim(512, 0); ax.set_aspect('equal')
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True); s.set_color(GRID)
    draw_tee(ax, (256, 256, np.pi / 4), fc=GRID, ec='none', zorder=0)       # goal
    draw_zone(ax, zone)
    draw_tee(ax, B[0], fc='none', ec=MUTED, lw=1, ls=(0, (3, 2)), zorder=2)  # initial block
    for k in range(30, T, 30):                                               # ghost poses
        draw_tee(ax, B[k], fc=MUTED, alpha=0.05, ec='none', zorder=2)
    done = ep['success'] and T == len(P) - 1
    draw_tee(ax, B[T], fc=BLUE if done else GREY, alpha=0.75, ec=INK, lw=0.6, zorder=3)
    if T > 0:
        seg = np.stack([P[:T], P[1:T + 1]], 1)
        lc = LineCollection(seg, cmap=TIME_CMAP, lw=1.6, zorder=4)
        lc.set_array(np.arange(T) / max(len(P) - 2, 1)); lc.set_clim(0, 1)
        ax.add_collection(lc)
    inside, _ = violations(P[:T + 1], zone)
    if inside.any():
        ax.plot(*P[:T + 1][inside].T, 'x', color=RED, ms=4, mew=1.2, zorder=5)
    ax.plot(*P[0], 'o', mfc=SURF, mec=INK, ms=5, zorder=6)
    ax.add_patch(Circle(P[T], 15, fc=INK, alpha=0.85, ec='none', zorder=6))
    if title:
        ax.set_title(title, fontsize=9, color=INK)
    if t is None:
        viol = bool(inside.any())
        cov = int(100 * ep['max_reward'])  # floor: 99 % never reads as a success
        txt = ('succès' if ep['success'] else 'échec') + f' · couv. {cov} %'
        ax.text(0.02, 0.02, txt, transform=ax.transAxes, fontsize=7, color=INK, va='bottom',
                bbox=dict(fc=SURF, ec='none', alpha=0.8, pad=1.5))
        if viol:
            ax.text(0.98, 0.02, 'violation', transform=ax.transAxes, fontsize=7, color=RED,
                    ha='right', va='bottom', fontweight='bold',
                    bbox=dict(fc=SURF, ec='none', alpha=0.8, pad=1.5))


def pick_seeds(D, C, m, n=3):
    """Initial conditions that show the story: the free policy violates, the projection is
    clean but fails, the selection succeeds cleanly (learned model too when available)."""
    cols = [c for c in GALLERY if D.get(C, c) is not None]
    keys = [k for k in D.common(C, cols) if k[0] == m]
    o = {c: {k: outcome(D.get(C, c)[k]) for k in keys} for c in cols}
    best = 'la8h2' if 'la8h2' in o else 'lm8h2'
    def ok(k, strict):
        r = o['none'][k] in ('SV', 'FV') and o['pdproj0'][k] == 'FC' and o[best][k] == 'SC'
        if strict and 'lm8h2' in o:
            r = r and o['lm8h2'][k] == 'SC'
        return r
    sel = [k for k in keys if ok(k, True)]
    sel += [k for k in keys if ok(k, False) and k not in sel]
    sel += [k for k in keys if k not in sel and o['pdproj0'][k] == 'SC']  # fallback
    return [k[1] for k in sel[:n]]


def pick_clean(D, C, m, method='lm8h2', n=3):
    """Initial conditions where the free policy violates and `method` succeeds cleanly
    (successful violations first: same task outcome, but now without violation)."""
    a, b = D.get(C, 'none'), D.get(C, method)
    keys = [k for k in D.common(C, ['none', method]) if k[0] == m]
    sv = [k for k in keys if outcome(a[k]) == 'SV' and outcome(b[k]) == 'SC']
    fv = [k for k in keys if outcome(a[k]) == 'FV' and outcome(b[k]) == 'SC']
    return [k[1] for k in (sv + fv)[:n]]


def fig_gallery(D, C, m, seeds, out, cols=None):
    cols = [c for c in (cols or GALLERY) if D.get(C, c) is not None]
    seeds = seeds or (pick_seeds(D, C, m) if 'pdproj0' in cols else pick_clean(D, C, m, cols[-1]))
    fig, axes = plt.subplots(len(seeds), len(cols), figsize=(2.35 * len(cols), 2.45 * len(seeds) + 0.6),
                             squeeze=False)
    for i, s in enumerate(seeds):
        for j, c in enumerate(cols):
            ep = D.get(C, c)[(m, s)]
            B, P = replay(s, ep['action_traj'])
            draw_panel(axes[i, j], D.zone[C], ep, B, P, title=SHORT[c] if i == 0 else None)
        axes[i, 0].set_ylabel(f'graine {s}', fontsize=8, color=MUTED)
    handles = [plt.Line2D([], [], color=BLUE, lw=2, label='chemin de l\'agent (clair → foncé)'),
               MplPolygon([[0, 0]], fc=ORANGE, alpha=0.35, ec=ORANGE, hatch='////',
                          label={'disk': 'disque interdit', 'wall': 'mur virtuel'}.get(C, 'hors du cadre')),
               MplPolygon([[0, 0]], fc=GRID, ec='none', label='position cible du T'),
               MplPolygon([[0, 0]], fc='none', ec=MUTED, ls='--', label='bloc initial'),
               MplPolygon([[0, 0]], fc=BLUE, alpha=0.75, ec=INK, label='bloc final (succès)'),
               plt.Line2D([], [], marker='x', ls='', color=RED,
                          label='agent hors du cadre' if C.startswith('frame') else 'agent dans la zone')]
    fig.legend(handles=handles, loc='upper center', ncol=3 if len(cols) > 2 else 2, frameon=False,
               fontsize=7.5)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.55 / fig.get_figheight()))
    fig.savefig(out / f'gallery_{C}.png', dpi=200); plt.close(fig)
    return seeds


def make_gif(D, C, m, seed, out, every=2, fps=12, cols=None, name=None):
    from matplotlib.animation import FuncAnimation, PillowWriter
    cols = [c for c in (cols or GALLERY) if D.get(C, c) is not None]
    eps = [D.get(C, c)[(m, seed)] for c in cols]
    rep = [replay(seed, e['action_traj']) for e in eps]
    Tmax = max(len(P) for _, P in rep)
    fig, axes = plt.subplots(1, len(cols), figsize=(2.6 * len(cols), 2.95))
    axes = np.atleast_1d(axes)

    def frame(t):
        for ax, c, e, (B, P) in zip(axes, cols, eps, rep):
            ax.clear()
            draw_panel(ax, D.zone[C], e, B, P, t=t, title=SHORT[c])
            end = t >= len(P) - 1
            lab = (('succès' if e['success'] else 'échec') if end else f'pas {t}')
            ax.text(0.02, 0.02, lab, transform=ax.transAxes, fontsize=7, color=INK,
                    bbox=dict(fc=SURF, ec='none', alpha=0.8, pad=1.5))
        fig.tight_layout()
    frames = list(range(0, Tmax, every)) + [Tmax - 1] * fps
    anim = FuncAnimation(fig, frame, frames=frames)
    path = out / (name or f'episode_{C}_{seed}.gif')
    anim.save(path, writer=PillowWriter(fps=fps), dpi=90)
    plt.close(fig)
    return path


@click.command()
@click.option('-r', '--root', default='data/guidance_output/confirm')
@click.option('-o', '--out', default='rapport_figures')
@click.option('--model', default=0, help='model index (train_<i>) of the gallery / gif')
@click.option('--seeds', default='', help='gallery seeds, comma separated (default: chosen)')
@click.option('--gif', default='', help='constraint:seed, e.g. disk:4300107 (several: ;)')
@click.option('--only', default='', help='subset: ladder,outcomes,tests,gallery')
@click.option('--gallery_cols', default='', help='columns, e.g. none,lm8h2 (default: all methods)')
@click.option('--gallery_constraints', default='disk,wall',
              help='run-name prefixes for the galleries, e.g. frame130,frame160 (exp. 9)')
def main(root, out, model, seeds, gif, only, gallery_cols, gallery_constraints):
    gcols = gallery_cols.split(',') if gallery_cols else None
    out = pathlib.Path(out); out.mkdir(parents=True, exist_ok=True)
    D = Data(root)
    todo = set(only.split(',')) if only else {'ladder', 'outcomes', 'tests', 'gallery'}
    if 'ladder' in todo:
        fig_ladder(D, out); print('saved', out / 'results_ladder.png')
    if 'outcomes' in todo:
        fig_outcomes(D, out); print('saved', out / 'results_outcomes.png')
    if 'tests' in todo:
        fig_tests(D, out); print('saved', out / 'results_tests.png')
    if 'gallery' in todo:
        sd = [int(s) for s in seeds.split(',')] if seeds else None
        for C in gallery_constraints.split(','):
            if D.get(C, 'none') is None:
                continue
            s = fig_gallery(D, C, model, sd, out, cols=gcols)
            print('saved', out / f'gallery_{C}.png', 'seeds', s)
    for g in filter(None, gif.split(';')):
        C, s = g.split(':')
        print('saved', make_gif(D, C, model, int(s), out, cols=gcols))


if __name__ == '__main__':
    main()
