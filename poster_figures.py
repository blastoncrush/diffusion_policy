"""
Visuals for an explanatory poster (vector PDF + 300 dpi PNG in poster/).

  poster_1_guidance_fade   why denoising guidance alone fails: its step vanishes at the end
  poster_2_plan_vs_traj    the plan is not the trajectory: commands outside, agent inside;
                           projecting the EXECUTED (PD) trajectory fixes it (real state)
  poster_3_selection       propose - predict - select: 8 candidate plans from one real state,
                           their consequences predicted by the learned block model, best kept
  poster_4_pipeline        the method in one diagram
  poster_5_results         P(success without violation) for every constraint and method
  poster_6_trajectories    one episode per constraint: free policy / selection
  poster_7_<C>.gif         animated version of poster 6
  poster_8_search          a larger search (16 candidates, 40 steps) pays where the task
                           stays feasible (disk), not on the barrier nor the tight frame
  poster_9_barrier         why the barrier resists: the agent stays stuck on its side
  poster_11_constraints    every constraint tested (exp. 1-13), with the goal
  poster_10_inference      one inference step: unchanged Diffusion Policy parts (grey) vs
                           parts added for the spatial constraint (colour)

python poster_figures.py            (about 2 min on CPU: panel 3 samples the policy)
python poster_figures.py --only 5,8,9
"""
import pathlib

import click
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon as MplPolygon

import guidance_figures as GF
from guidance_figures import (AQUA, BLUE, GREY, GRID, INK, MUTED, ORANGE, RED, SURF, Data,
                              boot_ci, draw_panel, draw_tee, draw_zone, fr, replay)
from guidance_stats import outcome

LIGHT_AQUA = '#9fdcc4'
DARK_AQUA = '#0b6e4a'   # same method, larger search: same hue, darker
PURPLE = '#7b5ea7'
plt.rcParams.update({'font.size': 12, 'axes.titlesize': 13, 'axes.labelsize': 12,
                     'legend.fontsize': 11, 'xtick.labelsize': 11, 'ytick.labelsize': 11,
                     'font.family': 'DejaVu Sans'})
OUT = pathlib.Path('poster')
CKPT = 'data/checkpoints/pusht_lowdim_cnn_epoch0550_0.969.ckpt'


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f'{name}.pdf', bbox_inches='tight')
    fig.savefig(OUT / f'{name}.png', dpi=300, bbox_inches='tight')
    plt.close(fig)
    print('saved', OUT / f'{name}.png')


def clean(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


# ------------------------------------------------------------------ 1. guidance fades
def fig_guidance_fade():
    import dill
    from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
    cfg = torch.load(open(CKPT, 'rb'), pickle_module=dill, map_location='cpu')['cfg']
    kw = {k: v for k, v in dict(cfg.policy.noise_scheduler).items() if k != '_target_'}
    s = DDPMScheduler(**kw)
    beta, alpha = s.betas.numpy(), s.alphas.numpy()
    step = beta / np.sqrt(alpha)
    share = step / step.sum()
    t = np.arange(len(step))
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.grid(axis='y', color=GRID, lw=0.8, which='major'); ax.set_axisbelow(True)
    ax.axvspan(-0.5, 9.5, color=ORANGE, alpha=0.15, lw=0)
    ax.plot(t, step, color=BLUE, lw=2.8)
    ax.set_yscale('log')
    last = share[:10].sum()
    ax.text(5, step.max() * 0.5, f'10 derniers pas\n= {fr(100 * last, 1)} %\nde la guidance', ha='center',
            va='top', fontsize=11, color=INK)
    ax.annotate(f'÷ {step[50] / step[0]:.0f} entre t = 50 et t = 0', xy=(2, step[2]), xytext=(55, step[2] * 2.2),
                fontsize=11, color=MUTED, arrowprops=dict(arrowstyle='-|>', color=MUTED, lw=1.2))
    ax.set_xlim(99.5, -0.5)
    ax.set_xlabel('étape de débruitage t  (bruit → plan)')
    ax.set_ylabel('taille du pas de guidance\n(échelle log)')
    ax.set_title('La guidance s\'éteint quand le plan se fixe', loc='left', color=INK)
    save(fig, 'poster_1_guidance_fade')


# ------------------------------------------------------------------ 2. plan vs trajectory
def pd_rollout_torch(p, v, A, k_p=100.0, k_v=20.0, n=10, dt=0.01):
    """Exact PD sub-step positions for commands A (T,2) from state (p, v): (T*n, 2)."""
    out = []
    for a in A:
        for _ in range(n):
            v = v + dt * (k_p * (a - p) - k_v * v)
            p = p + dt * v
            out.append(p)
    return torch.stack(out)


def state_at(seed, actions, t):
    """Replay an episode and return the env after t commands (exact)."""
    from diffusion_policy.env.pusht.pusht_keypoints_env import PushTKeypointsEnv
    env = PushTKeypointsEnv(legacy=True, keypoint_visible_rate=1.0, agent_keypoints=False,
                            **PushTKeypointsEnv.genenerate_keypoint_manager_params())
    env.seed(int(seed)); obs = env.reset(); hist = [obs]
    for a in actions[:t]:
        obs, *_ = env.step(np.asarray(a)); hist.append(obs)
    return env, hist


def fig_plan_vs_traj(D, seed=4300116, t_viol=117):
    z = D.zone['disk']; c = np.array(z['center'], float); R = z['radius']; m = z['margin']
    e = D.get('disk', 'proj3')[(0, seed)]
    t0 = t_viol - 7
    env, _ = state_at(seed, e['action_traj'], t0)
    p0 = torch.tensor(np.array(env.agent.position), dtype=torch.float64)
    v0 = torch.tensor(np.array(env.agent.velocity), dtype=torch.float64)
    A = torch.tensor(np.array(e['action_traj'][t0:t0 + 12]), dtype=torch.float64)
    path = pd_rollout_torch(p0, v0, A).numpy()
    # exact projection of the executed path: minimise sum relu(R+m - |P-c|)^2 over the commands
    Ap = A.clone().requires_grad_(True)
    opt = torch.optim.Adam([Ap], lr=1.0)
    cc = torch.tensor(c)
    for _ in range(400):
        P = pd_rollout_torch(p0, v0, Ap)
        pen = torch.relu(R + m - torch.linalg.norm(P - cc, dim=-1))
        loss = (pen ** 2).sum() + 1e-3 * ((Ap - A) ** 2).sum()
        opt.zero_grad(); loss.backward(); opt.step()
    Ap = Ap.detach()
    path_p = pd_rollout_torch(p0, v0, Ap).numpy()
    A, Ap = A.numpy(), Ap.numpy()

    allp = np.concatenate([path, path_p, A, Ap, [c - R], [c + R]])
    lo, hi = allp.min(0) - 12, allp.max(0) + 12
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    titles = ['Projeter les consignes', 'Projeter la trajectoire exécutée (PD exact)']
    for ax, cmd, P, title in zip(axes, [A, Ap], [path, path_p], titles):
        ax.add_patch(Circle(c, R, fc=ORANGE, alpha=0.18, ec=ORANGE, lw=2, hatch='//'))
        ax.add_patch(Circle(c, R + m, fc='none', ec=ORANGE, lw=1, ls=(0, (3, 3))))
        ax.plot(*P.T, color=BLUE, lw=3, solid_capstyle='round', zorder=3)
        inside = np.linalg.norm(P - c, axis=1) < R
        if inside.any():
            ax.plot(*P[inside].T, color=RED, lw=3.5, zorder=4)
        ax.plot(*cmd.T, ls=(0, (2, 2)), color=INK, lw=1, zorder=4)
        ax.plot(*cmd.T, 'o', ms=7, mfc=SURF, mec=INK, mew=1.5, zorder=5)
        ax.set_xlim(lo[0], hi[0]); ax.set_ylim(hi[1], lo[1]); ax.set_aspect('equal')
        clean(ax)
        ax.set_title(title, loc='left', color=INK)
        verdict = 'l\'agent entre dans la zone' if inside.any() else 'l\'agent reste dehors'
        ax.text(0.02, 0.03, verdict, transform=ax.transAxes, fontsize=12, fontweight='bold',
                color=RED if inside.any() else AQUA)
    handles = [plt.Line2D([], [], ls=(0, (2, 2)), marker='o', mfc=SURF, mec=INK, color=INK,
                          label='consignes (le plan)'),
               plt.Line2D([], [], color=BLUE, lw=3, label='trajectoire réelle de l\'agent'),
               plt.Line2D([], [], color=RED, lw=3.5, label='violation'),
               plt.Line2D([], [], color=ORANGE, lw=1, ls=(0, (3, 3)), label='marge 15 px (rayon agent)')]
    fig.legend(handles=handles, loc='lower center', ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle('Le plan n\'est pas la trajectoire : le contrôleur PD « coupe » les virages',
                 x=0.01, ha='left', fontsize=14, color=INK)
    fig.tight_layout()
    save(fig, 'poster_2_plan_vs_traj')


# ------------------------------------------------------------------ 3. selection
_POLICY = {}


def _policy(zone):
    import guidance_experiment as G
    if 'p' not in _POLICY:
        policy, _ = G.load_policy(CKPT, torch.device('cpu'))
        cost_px, scale = G.disk_cost_px(zone['center'], zone['radius'], zone['margin'])
        start = policy.n_obs_steps - 1 if policy.oa_step_convention else policy.n_obs_steps
        pdc = G.PDAwareCost(cost_px, policy.horizon, start)
        policy.guidance_cost = G.to_normalized(policy.normalizer, pdc)
        policy.guidance_project = G.make_projector(policy.normalizer, pdc, scale, 10,
                                                   precond=pdc.precond(policy.horizon), damping=0.5)
        policy.guidance_scale = 0.0
        _POLICY.update(p=policy, pdc=pdc)
    return _POLICY['p'], _POLICY['pdc']


def candidates(D, seed, t_state, K=8, M=2, sample_seed=1):
    """K projected plans from the real state reached at t_state, each continued M plans with
    the learned block model (exactly what --lookahead_model does). Returns dict."""
    import guidance_experiment as G
    from block_model import BlockModel, pd_path
    from diffusion_policy.env.pusht.pusht_keypoints_env import PushTKeypointsEnv
    zone = D.zone['disk']
    ep = D.get('disk', 'lm8h2')[(0, seed)]
    env, hist = state_at(seed, ep['action_traj'], t_state)
    policy, pdc = _policy(zone)
    bm = BlockModel('data/block_model.pt')
    To, Ta = policy.n_obs_steps, policy.n_action_steps
    Do = hist[0].shape[0] // 2
    torch.manual_seed(sample_seed)
    p0, v0 = np.array(env.agent.position), np.array(env.agent.velocity)
    b0 = np.array([*env.block.position, env.block.angle])
    ap, av, bp = np.tile(p0, (K, 1)), np.tile(v0, (K, 1)), np.tile(b0, (K, 1))
    scratch = PushTKeypointsEnv(legacy=True, keypoint_visible_rate=1.0, agent_keypoints=False,
                                **PushTKeypointsEnv.genenerate_keypoint_manager_params())
    scratch.seed(seed); scratch.reset()
    shist = [[h[:Do] for h in hist[-To:]] for _ in range(K)]
    paths = [[p0.copy()] for _ in range(K)]
    score, viol = np.zeros(K), np.zeros(K, bool)
    for _ in range(M + 1):
        o = torch.from_numpy(np.stack([np.stack(x[-To:]) for x in shist]).astype(np.float32))
        pdc.set_state([tuple(x) for x in ap], [tuple(x) for x in av])
        with torch.no_grad():
            plan = policy.predict_action({'obs': o})['action'].numpy()
        for t in range(Ta):
            sub, ap, av = pd_path(ap, av, plan[:, t])
            bp = bm.step(bp, sub)
            for j in range(K):
                paths[j].extend(sub[j])
                G.set_sim_state(scratch, (tuple(ap[j]), (0.0, 0.0), tuple(bp[j, :2]), float(bp[j, 2]),
                                          (0.0, 0.0), 0.0))
                shist[j].append(scratch._get_obs()[:Do])
                score[j] = max(score[j], G.env_reward(scratch)[0])
    for j in range(K):
        viol[j] = G.violations(np.array(paths[j]), zone)[1]
    return dict(zone=zone, p0=p0, b0=b0, bfinal=bp, paths=[np.array(p) for p in paths],
                score=score, viol=viol, best=int(np.argmax(score - 10 * viol)), Ta=Ta)


def fig_selection(D, seed=4300101, steps=(96,)):
    # pick the state where the candidates' predicted consequences differ the most
    if steps is None:  # the last planning steps: where the finishing manoeuvre is decided
        n = len(D.get('disk', 'lm8h2')[(0, seed)]['action_traj'])
        steps = range(max(0, (n // 8 - 5) * 8), n - 7, 8)
    best_c, spread = None, -1
    for t in steps:
        c = candidates(D, seed, t)
        sp = np.ptp(c['score'])
        print(f'   step {t}: scores {np.round(c["score"], 2)}  spread {sp:.2f}')
        if sp > spread:
            best_c, spread, t_best = c, sp, t
    c = best_c
    K, best = len(c['score']), c['best']
    fig = plt.figure(figsize=(11, 6.2))
    ax = fig.add_axes([0.0, 0.0, 0.62, 0.9])
    bx = fig.add_axes([0.70, 0.47, 0.28, 0.36])
    pts = np.concatenate(c['paths'] + [np.array([[256 - 90, 256 - 90], [256 + 90, 256 + 90]])])
    for b in c['bfinal']:
        pts = np.concatenate([pts, *[part for part in GF.tee_world(b)]])
    zc, zr = np.array(c['zone']['center']), c['zone']['radius']
    pts = np.concatenate([pts, [zc - zr, zc + zr]])
    lo, hi = pts.min(0) - 25, pts.max(0) + 25
    side = max(hi - lo); mid = (hi + lo) / 2
    ax.set_xlim(mid[0] - side / 2, mid[0] + side / 2); ax.set_ylim(mid[1] + side / 2, mid[1] - side / 2)
    ax.set_aspect('equal'); clean(ax)
    draw_tee(ax, (256, 256, np.pi / 4), fc=GRID, ec='none', zorder=0)
    draw_zone(ax, c['zone'])
    cmap = plt.get_cmap('Greys')
    order = np.argsort(c['score'])
    for j in order:
        if j == best:
            continue
        g = 0.35 + 0.4 * (c['score'][j] - c['score'].min()) / max(np.ptp(c['score']), 1e-9)
        draw_tee(ax, c['bfinal'][j], fc='none', ec=cmap(g), lw=1.2, ls=(0, (3, 2)), zorder=2)
        ax.plot(*c['paths'][j].T, color=RED if c['viol'][j] else cmap(g), lw=1.4, alpha=0.8, zorder=3)
    draw_tee(ax, c['b0'], fc=GREY, alpha=0.85, ec=INK, lw=0.8, zorder=2)
    draw_tee(ax, c['bfinal'][best], fc=AQUA, alpha=0.35, ec='#0b6e4a', lw=1.8, zorder=4)
    Pb = c['paths'][best]
    ax.plot(*Pb.T, color=AQUA, lw=3.2, zorder=5, solid_capstyle='round')
    ax.plot(*Pb[:c['Ta'] * 10].T, color='#0b6e4a', lw=5, zorder=6, solid_capstyle='round')
    ax.plot(*c['p0'], 'o', ms=14, color=INK, zorder=7)
    handles = [MplPolygon([[0, 0]], fc=GREY, alpha=0.85, ec=INK, label='bloc maintenant'),
               plt.Line2D([], [], color=MUTED, lw=1.4, label='7 autres candidats (24 pas prédits)'),
               MplPolygon([[0, 0]], fc='none', ec=MUTED, ls='--', label='bloc prédit (autres)'),
               MplPolygon([[0, 0]], fc=AQUA, alpha=0.35, ec='#0b6e4a', lw=1.8, label='bloc prédit (choisi)'),
               plt.Line2D([], [], color='#0b6e4a', lw=5, label='8 pas réellement exécutés'),
               MplPolygon([[0, 0]], fc=GRID, ec='none', label='cible')]
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(0.665, 0.36), fontsize=10, frameon=False)
    # score bars
    sc = c['score'][order]
    cols = [AQUA if j == best else (RED if c['viol'][j] else GREY) for j in order]
    bx.barh(range(K), 100 * sc, color=cols, height=0.7)
    for i, v in enumerate(sc):
        bx.text(100 * v + 1.5, i, f'{100 * v:.0f} %', va='center', fontsize=10,
                color='#0b6e4a' if order[i] == best else MUTED,
                fontweight='bold' if order[i] == best else None)
    bx.set_yticks([]); bx.set_xlim(0, 115); bx.set_xticks([0, 50, 100])
    bx.spines['left'].set_visible(False)
    bx.set_xlabel('couverture prédite (%)')
    bx.set_title('Score de chaque candidat', loc='left', fontsize=12, color=INK)
    fig.suptitle(f'Proposer {K} plans → prédire leurs conséquences → exécuter le meilleur',
                 x=0.01, y=0.99, ha='left', fontsize=14, color=INK)
    save(fig, 'poster_3_selection')
    print(f'   kept step {t_best}')


# ------------------------------------------------------------------ 4. pipeline
def fig_pipeline():
    fig, ax = plt.subplots(figsize=(13, 3.9))
    ax.set_xlim(0, 13); ax.set_ylim(-0.6, 3.3); clean(ax)
    boxes = [
        (0.2, 'Observation', 'positions du bloc\net de l\'agent', GRID, INK),
        (2.65, 'Diffusion Policy', 'K = 8 plans de 16\nconsignes (figée)', '#d5e4f7', INK),
        (5.1, 'Projection PD', 'trajectoire exécutée\nexacte hors de la zone', BLUE, SURF),
        (7.55, 'Prédiction', '24 pas : agent (PD exact)\n+ bloc (modèle appris)', LIGHT_AQUA, INK),
        (10.0, 'Sélection', 'meilleure couverture\nsans violation', AQUA, SURF),
    ]
    w, h, y = 2.15, 1.75, 0.95
    for x, t, sub, fc, tc in boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.02,rounding_size=0.15',
                                    fc=fc, ec='none'))
        ax.text(x + w / 2, y + h - 0.42, t, ha='center', va='center', fontsize=13,
                fontweight='bold', color=tc)
        ax.text(x + w / 2, y + 0.6, sub, ha='center', va='center', fontsize=10.5, color=tc)
    for i in range(len(boxes) - 1):
        x0 = boxes[i][0] + w; x1 = boxes[i + 1][0]
        ax.add_patch(FancyArrowPatch((x0 + 0.03, y + h / 2), (x1 - 0.03, y + h / 2),
                                     arrowstyle='-|>', mutation_scale=18, color=MUTED, lw=1.5))
    # loop back: execute 8 steps
    ax.add_patch(FancyArrowPatch((boxes[-1][0] + w / 2, y - 0.02), (boxes[0][0] + w / 2, y - 0.02),
                                 connectionstyle='arc3,rad=-0.12', arrowstyle='-|>',
                                 mutation_scale=18, color=MUTED, lw=1.5))
    ax.text(6.5, -0.12, 'exécuter 8 pas du plan choisi, puis replanifier', ha='center',
            fontsize=11, color=MUTED, style='italic')
    ax.text(5.1 + w / 2, y + h + 0.22, 'garantit la contrainte', ha='center', fontsize=10.5,
            color=BLUE, fontweight='bold')
    ax.text(8.775 + 0.0, y + h + 0.22, 'récupère de la réussite', ha='center', fontsize=10.5,
            color='#0b6e4a', fontweight='bold')
    save(fig, 'poster_4_pipeline')


# ------------------------------------------------------------------ 5. results
GROUPS = [('Disque', 'confirm', 'disk'), ('Mur', 'confirm', 'wall'),
          ('Barrière\nau milieu', 'exp10', 'barrier'),
          ('Cadre\n380 px', 'frame', 'frame190'), ('Cadre\n320 px', 'frame', 'frame160'),
          ('Cadre\n260 px', 'frame', 'frame130'), ('Cadre\n220 px', 'exp10', 'frame110')]
SERIES = [('none', 'Policy seule', MUTED),
          ('lm8h2', 'Sélection apprise · 8 candidats, 24 pas', AQUA),
          ('lm16h4d', 'Sélection apprise · 16 candidats, 40 pas', DARK_AQUA)]


def fig_results(datas):
    groups = [g for g in GROUPS if datas[g[1]].get(g[2], 'lm8h2') is not None]
    fig, ax = plt.subplots(figsize=(12, 4.8))
    ax.grid(axis='y', color=GRID, lw=0.8); ax.set_axisbelow(True)
    width = 0.27
    for g, (lab, root, C) in enumerate(groups):
        D = datas[root]
        present = [s for s in SERIES if D.get(C, s[0]) is not None]
        keys = D.common(C, [s[0] for s in present])
        su = np.mean([D.get(C, 'none')[k]['success'] for k in keys])
        ax.plot([g - 0.4, g + 0.4], [su, su], color=INK, lw=1.4, ls=(0, (4, 3)), zorder=1)
        for i, (cfg, name, col) in enumerate(present):
            x = g + (i - (len(present) - 1) / 2) * width
            e = D.get(C, cfg)
            sc = np.array([outcome(e[k]) == 'SC' for k in keys], float)
            vi = np.mean([e[k]['violated'] for k in keys])
            lo, hi = boot_ci(sc)
            ax.bar(x, sc.mean(), width * 0.86, color=col, zorder=2)
            ax.plot([x, x], [lo, hi], color=INK, lw=1, zorder=3)
            ax.text(x, hi + 0.015, f'{100 * sc.mean():.0f}', ha='center', va='bottom', fontsize=10,
                    bbox=dict(fc=SURF, ec='none', pad=0.5, alpha=0.9), zorder=5,
                    color=INK, fontweight='bold' if cfg != 'none' else None)
            if vi > 0.005:
                ax.text(x, hi + 0.06, f'viol.\n{100 * vi:.0f} %', ha='center', va='bottom',
                        fontsize=8.5, color=RED, fontweight='bold', zorder=4)
    ax.set_xticks(range(len(groups))); ax.set_xticklabels([g[0] for g in groups], fontsize=12)
    ax.set_ylabel('succès sans violation (%)')
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8]); ax.set_yticklabels(['0', '20', '40', '60', '80'])
    ax.set_ylim(0, 0.9)
    handles = [plt.Rectangle((0, 0), 1, 1, color=col, label=name) for _, name, col in SERIES]
    handles.append(plt.Line2D([], [], color=INK, lw=1.4, ls=(0, (4, 3)),
                              label='réussite de la policy seule (sans contrainte)'))
    ax.legend(handles=handles, loc='upper center', ncol=2, frameon=False, fontsize=11,
              bbox_to_anchor=(0.5, 1.2))
    ax.text(0.0, -0.2, 'Graines nouvelles × 3 modèles (n ≈ 290 épisodes par barre), IC 95 %. '
            'Sélection : 0 violation partout. En rouge : violations de la policy seule.\n'
            'Recherche à 16 candidats et 40 pas : testée sur le disque, la barrière et le cadre de 320 px.',
            transform=ax.transAxes, ha='left', va='top', fontsize=9, color=MUTED)
    save(fig, 'poster_5_results')


# ------------------------------------------------------------------ 6. trajectories
def fig_trajectories(datas, model=0):
    rows = [('Disque', datas['confirm'], 'disk'), ('Mur', datas['confirm'], 'wall'),
            ('Barrière', datas['exp10'], 'barrier'), ('Cadre', datas['frame'], 'frame160')]
    rows = [r for r in rows if r[1].get(r[2], 'lm8h2') is not None]
    cols = [('none', 'Policy seule'), ('lm8h2', 'Sélection · modèle appris')]
    fig, axes = plt.subplots(len(rows), 2, figsize=(7.2, 3.6 * len(rows) + 0.6), squeeze=False)
    for i, (rl, D, C) in enumerate(rows):
        picks = GF.pick_clean(D, C, model, 'lm8h2', n=3)
        seed = picks[1 if C == 'wall' and len(picks) > 1 else 0]
        for j, (cfg, cl) in enumerate(cols):
            ep = D.get(C, cfg)[(model, seed)]
            B, P = replay(seed, ep['action_traj'])
            ax = axes[i, j]
            draw_panel(ax, D.zone[C], ep, B, P)
            if i == 0:
                ax.set_title(cl, fontsize=14, color=INK, pad=8)
            for t in ax.texts:
                t.set_fontsize(10)
        axes[i, 0].set_ylabel(rl, fontsize=14, color=INK, labelpad=8)
    handles = [plt.Line2D([], [], color=BLUE, lw=2.5, label='chemin de l\'agent (clair → foncé)'),
               MplPolygon([[0, 0]], fc=ORANGE, alpha=0.35, ec=ORANGE, hatch='//', label='zone interdite'),
               MplPolygon([[0, 0]], fc=GRID, ec='none', label='position cible'),
               MplPolygon([[0, 0]], fc='none', ec=MUTED, ls='--', label='bloc initial'),
               MplPolygon([[0, 0]], fc=BLUE, alpha=0.75, ec=INK, label='bloc final (succès)'),
               MplPolygon([[0, 0]], fc=GREY, alpha=0.75, ec=INK, label='bloc final (échec)'),
               plt.Line2D([], [], marker='x', ls='', color=RED, ms=8, label='violation')]
    fig.legend(handles=handles, loc='lower center', ncol=2, frameon=False, fontsize=10.5,
               bbox_to_anchor=(0.5, -0.07))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, 'poster_6_trajectories')


def gifs(datas, model=0):
    """Animated version of poster 6, one gif per constraint (policy alone vs selection)."""
    rows = [(datas['confirm'], 'disk'), (datas['confirm'], 'wall'), (datas['exp10'], 'barrier'),
            (datas['frame'], 'frame160')]
    for D, C in rows:
        if D.get(C, 'lm8h2') is None:
            continue
        picks = GF.pick_clean(D, C, model, 'lm8h2', n=3)
        seed = picks[1 if C == 'wall' and len(picks) > 1 else 0]
        p = GF.make_gif(D, C, model, seed, OUT, cols=['none', 'lm8h2'], name=f'poster_7_{C}.gif')
        print('saved', p)


# ------------------------------------------------------------------ 8. search budget
SEARCH = [('none', 'Policy\nseule'), ('lm8h2', 'Sélection\n8 cand. · 24 pas'),
          ('lm16h4d', 'Sélection\n16 cand. · 40 pas'), ('lm16h4d_dt8', '+ 8 contour-\nnements')]
SEARCH_C = [('disk', 'Disque', BLUE), ('frame160', 'Cadre 320 px', PURPLE),
            ('barrier', 'Barrière', ORANGE)]


def fig_search(D):
    fig, ax = plt.subplots(figsize=(9.2, 5.0))
    ax.grid(axis='y', color=GRID, lw=0.8); ax.set_axisbelow(True)
    xs = np.arange(len(SEARCH))
    for C, lab, col in SEARCH_C:
        if any(D.get(C, c) is None for c, _ in SEARCH):
            continue
        keys = D.common(C, [c for c, _ in SEARCH])
        sc = {c: np.array([outcome(D.get(C, c)[k]) == 'SC' for k in keys], float) for c, _ in SEARCH}
        ys = [sc[c].mean() for c, _ in SEARCH]
        ax.plot(xs, ys, color=col, lw=2, zorder=3)
        for x, (c, _) in zip(xs, SEARCH):
            lo, hi = boot_ci(sc[c])
            ax.plot([x, x], [lo, hi], color=col, lw=1.2, alpha=0.6, zorder=2)
            ax.plot(x, sc[c].mean(), 'o', ms=9, mfc=col, mec=SURF, mew=2, zorder=4)
        dy = {'frame160': 0.022, 'barrier': -0.022}.get(C, 0.0)  # the two end points are close
        ax.text(xs[-1] + 0.14, ys[-1] + dy, lab, va='center', fontsize=11, color=col, fontweight='bold')
        for a_, b_ in [(1, 2), (2, 3)]:  # paired gain of each step, written on the segment
            d = sc[SEARCH[b_][0]] - sc[SEARCH[a_][0]]
            lo, hi = boot_ci(d)
            sig = lo > 0 or hi < 0
            ax.text((a_ + b_) / 2, (ys[a_] + ys[b_]) / 2 + 0.025, f'{fr(100 * d.mean(), 0, sign=True)}',
                    ha='center', va='bottom', fontsize=10, color=col,
                    fontweight='bold' if sig else None,
                    bbox=dict(fc=SURF, ec='none', pad=0.6, alpha=0.85))
        if C == 'disk' and D.get(C, 'la8h2') is not None:
            kk = [k for k in keys if k in D.get(C, 'la8h2')]
            y = np.mean([outcome(D.get(C, 'la8h2')[k]) == 'SC' for k in kk])
            ax.plot(1, y, 'D', ms=8, mfc=SURF, mec=col, mew=1.8, zorder=4)
            ax.annotate('simulateur exact\n(oracle), 8 cand.', xy=(1, y), xytext=(0.32, y + 0.04),
                        fontsize=9.5, color=MUTED, va='center',
                        arrowprops=dict(arrowstyle='-', color=MUTED, lw=0.8))
    cost = {'none': '≈ 8 s', 'lm8h2': '≈ 39 s', 'lm16h4d': '≈ 97 s', 'lm16h4d_dt8': '≈ 110 s'}
    ax.set_xticks(xs)
    ax.set_xticklabels([f'{l}\n{cost[c]} / plan' for c, l in SEARCH], fontsize=10.5)
    ax.set_xlim(-0.3, len(SEARCH) - 1 + 0.85)
    ax.set_ylim(0, 0.8)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8]); ax.set_yticklabels(['0', '20', '40', '60', '80'])
    ax.set_ylabel('succès sans violation (%)')
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    ax.set_title('Chercher plus loin aide le disque ; proposer des contournements débloque la barrière',
                 loc='left', color=INK, fontsize=12.5)
    ax.text(0, -0.27, 'n ≈ 290 épisodes appariés par point, IC 95 %. Sur les segments : gain apparié en '
            'points (gras : IC 95 % hors de 0). Temps par plan : GPU P100, 25 épisodes en lot.',
            transform=ax.transAxes, fontsize=8.5, color=MUTED)
    save(fig, 'poster_8_search')


# ------------------------------------------------------------------ 9. barrier diagnosis
def fig_barrier(D, cfg='lm16h4d', last=100):
    E = D.get('barrier', cfg)
    if E is None:
        return
    zone = D.zone['barrier']
    groups = {True: [], False: []}
    switches = {True: [], False: []}
    for k, e in E.items():
        ok = outcome(e) == 'SC'
        p = np.array(e['agent_traj'])
        groups[ok].append(p[-last:])
        side = np.sign(p[:, 1] - 256); side = side[side != 0]
        switches[ok].append(int((np.diff(side) != 0).sum()))
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list('dens', [SURF, '#cfe1f7', BLUE, '#0d3a75'])
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 5.0))
    for ax, ok, title in [(axes[0], True, 'Succès'), (axes[1], False, 'Échecs')]:
        P = np.concatenate(groups[ok])
        H, xe, ye = np.histogram2d(P[:, 0], P[:, 1], bins=48, range=[[0, 512], [0, 512]])
        H = H / H.sum()
        ax.imshow(H.T, extent=(0, 512, 512, 0), cmap=cmap, vmin=0, vmax=np.percentile(H[H > 0], 98),
                  interpolation='bilinear', zorder=0)
        ax.set_xlim(0, 512); ax.set_ylim(512, 0); ax.set_aspect('equal')
        draw_tee(ax, (256, 256, np.pi / 4), fc='none', ec=MUTED, lw=1.2, ls=(0, (3, 2)), zorder=2)
        draw_zone(ax, zone)
        clean(ax)
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_color(GRID)
        sw = np.array(switches[ok])
        ax.set_title(f'{title} (n = {len(sw)})', fontsize=13, color=INK, pad=6)
        ax.text(0.5, -0.04, f'{fr(100 * np.mean(sw == 0), 0)} % ne passent jamais de l\'autre côté',
                transform=ax.transAxes, ha='center', va='top', fontsize=11, color=INK)
    fig.suptitle(f'Barrière : où est l\'agent pendant les {last} derniers pas ?\n'
                 'En échec, il reste plaqué contre la barrière, du côté où il a commencé',
                 x=0.02, ha='left', fontsize=13, color=INK, y=1.03)
    fig.text(0.02, -0.1, 'Densité des positions de l\'agent (bleu foncé = fréquent), sélection apprise '
             '16 cand. · 40 pas. Pointillés : position cible du T.', fontsize=9, color=MUTED)
    fig.tight_layout()
    save(fig, 'poster_9_barrier')


# ------------------------------------------------------------------ 10. inference anatomy
def fig_inference():
    fig, ax = plt.subplots(figsize=(15, 5.6))
    ax.set_xlim(0, 15); ax.set_ylim(-1.15, 4.6); clean(ax)
    OLD, OLD_T = '#ecebe7', INK
    w, h, y = 2.2, 1.7, 1.05
    boxes = [
        (0.15, 'Observation', '2 dernières obs. :\nagent + 9 points du bloc', OLD, OLD_T, None),
        (2.6, 'Débruitage', 'DDPM, 100 étapes,\nU-Net ε_θ figé\nK plans de 16 consignes', OLD, OLD_T, None),
        (5.05, 'Projection PD', 'trajectoire exécutée\n(PD exact) sortie\nde la zone', BLUE, SURF, '①'),
        (7.5, 'Candidats', 'K plans projetés\n+ ≤ 8 contournements\ngéométriques', '#7fb0ea', INK, '②'),
        (9.95, 'Anticipation', '(M + 1) × 8 pas :\nagent = PD exact\nbloc = modèle appris', LIGHT_AQUA, INK, '③'),
        (12.4, 'Choix', 'max couverture\n− 10 × violation\n− 0,1 × distance', AQUA, SURF, '④'),
    ]
    for x, t, sub, fc, tc, num in boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.02,rounding_size=0.15',
                                    fc=fc, ec='none'))
        ax.text(x + w / 2, y + h - 0.32, t, ha='center', va='center', fontsize=13,
                fontweight='bold', color=tc)
        ax.text(x + w / 2, y + 0.62, sub, ha='center', va='center', fontsize=10, color=tc,
                linespacing=1.35)
        if num:
            ax.text(x + w / 2, y + h + 0.22, f'étape {num}', ha='center', va='center', fontsize=10.5,
                    color=MUTED)
    for i in range(len(boxes) - 1):
        x0 = boxes[i][0] + w; x1 = boxes[i + 1][0]
        ax.add_patch(FancyArrowPatch((x0 + 0.03, y + h / 2), (x1 - 0.03, y + h / 2),
                                     arrowstyle='-|>', mutation_scale=18, color=MUTED, lw=1.5))
    # guidance: tested, not kept (dashed, above the denoiser)
    gx, gy = 2.35, 3.35
    gw = 2.7
    ax.add_patch(FancyBboxPatch((gx, gy), gw, 0.95, boxstyle='round,pad=0.02,rounding_size=0.12',
                                fc='none', ec=MUTED, ls=(0, (4, 3)), lw=1.3))
    ax.text(gx + gw / 2, gy + 0.62, 'Guidance (option)', ha='center', fontsize=11.5,
            fontweight='bold', color=MUTED)
    ax.text(gx + gw / 2, gy + 0.25, 'ε̂ = ε_θ + λ √(1−ᾱ_t) ∇c(Â₀)', ha='center', fontsize=10, color=MUTED)
    ax.add_patch(FancyArrowPatch((2.6 + w / 2, gy - 0.02), (2.6 + w / 2, y + h + 0.03), arrowstyle='-|>',
                                 mutation_scale=14, color=MUTED, lw=1.2, ls=(0, (3, 2))))
    ax.text(gx + gw + 0.15, gy + 0.45, 'testée (exp. 1–5),\ninutile une fois\nl\'étape ① en place',
            fontsize=9.5, color=MUTED, va='center', style='italic')
    # learned block model, above the look-ahead
    bx, by = 9.95, 3.35
    ax.add_patch(FancyBboxPatch((bx, by), w, 0.95, boxstyle='round,pad=0.02,rounding_size=0.12',
                                fc='#e3f5ee', ec='none'))
    ax.text(bx + w / 2, by + 0.62, 'Modèle du bloc', ha='center', fontsize=11.5, fontweight='bold',
            color=INK)
    ax.text(bx + w / 2, by + 0.25, 'MLP, 206 démos, 12 s', ha='center', fontsize=10, color=INK)
    ax.add_patch(FancyArrowPatch((bx + 0.85 * w, by - 0.02), (bx + 0.85 * w, y + h + 0.03), arrowstyle='-|>',
                                 mutation_scale=14, color=MUTED, lw=1.2))
    # execution, loop back
    ax.add_patch(FancyArrowPatch((boxes[-1][0] + w / 2, y - 0.02), (boxes[0][0] + w / 2, y - 0.02),
                                 connectionstyle='arc3,rad=-0.1', arrowstyle='-|>',
                                 mutation_scale=18, color=MUTED, lw=1.5))
    ax.text(7.5, -0.42, 'exécuter les 8 premières consignes du plan choisi (contrôleur PD de Push‑T), '
            'puis replanifier', ha='center', fontsize=11, color=MUTED, style='italic')
    # legend
    lx, ly = 0.15, -1.05
    for i, (fc, ec, ls, lab) in enumerate([
            (OLD, 'none', '-', 'Diffusion Policy d\'origine, inchangée (Chi et al., 2023)'),
            (BLUE, 'none', '-', 'ajouté : ① garantit la contrainte, ②–④ récupèrent la réussite'),
            ('none', MUTED, (0, (4, 3)), 'testé, non retenu')]):
        x = lx + [0, 5.5, 12.2][i]
        ax.add_patch(FancyBboxPatch((x, ly), 0.42, 0.28, boxstyle='round,pad=0.01,rounding_size=0.05',
                                    fc=fc, ec=ec, ls=ls, lw=1.2))
        ax.text(x + 0.55, ly + 0.14, lab, va='center', fontsize=10, color=INK)
    save(fig, 'poster_10_inference')


# ------------------------------------------------------------------ 11. constraints panorama
def fig_constraints():
    from guidance_experiment import parse_parts
    W = lambda x0, y0, x1, y1, t=20: dict(type='wall', p0=[x0, y0], p1=[x1, y1], thickness=t, margin=15)
    multi = lambda spec: dict(type='multi', parts=parse_parts(spec, 15)[0])
    items = [
        ('Disque', 'exp. 1–13', dict(type='disk', center=[200, 400], radius=50)),
        ('Mur', 'exp. 1–8', W(60, 330, 200, 470)),
        ('Cadre 380 → 220 px', 'rester dedans · exp. 9–12',
         dict(type='frame', lo=[96, 96], hi=[416, 416])),
        ('Barrière au milieu', 'exp. 10–13', W(100, 256, 412, 256)),
        ('Piliers', 'nouveau · exp. 13',
         multi('disk:156,156,30;disk:356,156,30;disk:156,356,30;disk:356,356,30')),
        ('Cul-de-sac (U)', 'nouveau · exp. 13',
         multi('wall:110,110,110,402,20;wall:110,402,402,402,20;wall:402,402,402,110,20')),
        ('Barrière basse', 'nouveau · exp. 13', multi('wall:60,380,452,380,20')),
    ]
    fig, axes = plt.subplots(1, len(items), figsize=(2.3 * len(items), 3.0))
    for ax, (t, sub, z) in zip(axes, items):
        ax.set_xlim(0, 512); ax.set_ylim(512, 0); ax.set_aspect('equal'); clean(ax)
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_color(GRID)
        draw_tee(ax, (256, 256, np.pi / 4), fc=GRID, ec='none', zorder=0)
        if z['type'] == 'frame':  # the series of frames: draw the 4 sizes
            for hw, a in [(190, 0.35), (160, 1), (130, 0.35), (110, 0.35)]:
                ax.add_patch(plt.Rectangle((256 - hw, 256 - hw), 2 * hw, 2 * hw, fc='none', ec=ORANGE,
                                           lw=1.5 if a == 1 else 1, alpha=a, zorder=1))
            draw_zone(ax, z)
        else:
            draw_zone(ax, z)
        new_ = sub.startswith('nouveau')
        ax.set_title(t, fontsize=11.5, color=INK, pad=4, fontweight='bold' if new_ else None)
        ax.text(0.5, -0.06, sub, transform=ax.transAxes, ha='center', va='top', fontsize=9.5,
                color=BLUE if new_ else MUTED)
    fig.text(0.01, -0.06, 'Gris : position cible du T. Orange : zone interdite au centre de l\'agent '
             '(virtuelle : le bloc peut la traverser). Cadre : l\'agent ne doit pas en sortir.',
             fontsize=9.5, color=MUTED)
    fig.tight_layout()
    save(fig, 'poster_11_constraints')


@click.command()
@click.option('--only', default='', help='comma-separated panel numbers, e.g. 5,6')
def main(only):
    todo = set(only.split(',')) if only else {'1', '2', '3', '4', '5', '6', '7', '8', '9', '10', '11'}
    datas = {'confirm': Data('data/guidance_output/confirm'), 'frame': Data('data/guidance_output/frame'),
             'exp10': Data('data/guidance_output/exp10')}
    G = 'data/guidance_output/'
    datas['all'] = Data([G + 'confirm', G + 'frame', G + 'exp10', G + 'exp11', G + 'exp12'])
    if '1' in todo:
        fig_guidance_fade()
    if '2' in todo:
        fig_plan_vs_traj(datas['confirm'])
    if '4' in todo:
        fig_pipeline()
    if '10' in todo:
        fig_inference()
    if '11' in todo:
        fig_constraints()
    if '5' in todo:
        fig_results({k: datas['all'] for k in datas})
    if '8' in todo:
        fig_search(datas['all'])
    if '9' in todo:
        fig_barrier(datas['all'])
    if '6' in todo:
        fig_trajectories(datas)
    if '7' in todo:
        gifs(datas)
    if '3' in todo:
        fig_selection(datas['confirm'])


if __name__ == '__main__':
    main()
