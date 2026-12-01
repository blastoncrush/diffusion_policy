"""
The three poster figures (300 dpi PNG in poster/).

  poster_1_inference     one inference step: unchanged Diffusion Policy parts (grey) vs
                         parts added for the spatial constraint (colour)
  poster_2_results       P(success without violation) for every constraint and method
  poster_3_trajectories  same initial condition: policy alone vs final method
  poster_4_mechanisms    PD projection (raw plan vs projected) and geometric detours

python poster_figures.py
python poster_figures.py --only 2
"""
import pathlib

import click
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon as MplPolygon

import guidance_figures as GF
from guidance_figures import (AQUA, BLUE, GREY, GRID, INK, MUTED, ORANGE, RED, SURF, Data,
                              boot_ci, draw_panel, draw_tee, draw_zone, fr, replay)
from guidance_stats import outcome

GF.TXT = dict(success='success', failure='failure', cov='coverage', violation='violation', pct='%')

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
    fig.savefig(OUT / f'{name}.png', dpi=300, bbox_inches='tight')
    plt.close(fig)
    print('saved', OUT / f'{name}.png')


def clean(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


# ------------------------------------------------------------------ 1. inference
def fig_inference():
    fig, ax = plt.subplots(figsize=(15, 5.6))
    ax.set_xlim(0, 15); ax.set_ylim(-1.15, 4.6); clean(ax)
    OLD, OLD_T = '#ecebe7', INK
    w, h, y = 2.2, 1.7, 1.05
    boxes = [
        (0.15, 'Observation', 'last 2 obs.:\nagent + 9 block keypoints', OLD, OLD_T, None),
        (2.6, 'Denoising', 'DDPM, 100 steps,\nfrozen U-Net ε_θ\nK plans of 16 commands', OLD, OLD_T, None),
        (5.05, 'PD projection', 'executed trajectory\n(exact PD) pushed\nout of the zone', BLUE, SURF, '①'),
        (7.5, 'Candidates', 'K projected plans\n+ ≤ 8 geometric\ndetours', '#7fb0ea', INK, '②'),
        (9.95, 'Look-ahead', '(M + 1) × 8 steps:\nagent = exact PD\nblock = learned model', LIGHT_AQUA, INK, '③'),
        (12.4, 'Selection', 'max coverage\n− 10 × violation\n− 0.1 × distance', AQUA, SURF, '④'),
    ]
    for x, t, sub, fc, tc, num in boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.02,rounding_size=0.15',
                                    fc=fc, ec='none'))
        ax.text(x + w / 2, y + h - 0.32, t, ha='center', va='center', fontsize=13,
                fontweight='bold', color=tc)
        ax.text(x + w / 2, y + 0.62, sub, ha='center', va='center', fontsize=10, color=tc,
                linespacing=1.35)
        if num:
            ax.text(x + w / 2, y + h + 0.22, f'step {num}', ha='center', va='center', fontsize=10.5,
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
    ax.text(gx + gw / 2, gy + 0.62, 'Guidance (optional)', ha='center', fontsize=11.5,
            fontweight='bold', color=MUTED)
    ax.text(gx + gw / 2, gy + 0.25, 'ε̂ = ε_θ + λ √(1−ᾱ_t) ∇c(Â₀)', ha='center', fontsize=10, color=MUTED)
    ax.add_patch(FancyArrowPatch((2.6 + w / 2, gy - 0.02), (2.6 + w / 2, y + h + 0.03), arrowstyle='-|>',
                                 mutation_scale=14, color=MUTED, lw=1.2, ls=(0, (3, 2))))
    ax.text(gx + gw + 0.15, gy + 0.45, 'tested; useless\nonce step ①\nis in place',
            fontsize=9.5, color=MUTED, va='center', style='italic')
    # learned block model, above the look-ahead
    bx, by = 9.95, 3.35
    ax.add_patch(FancyBboxPatch((bx, by), w, 0.95, boxstyle='round,pad=0.02,rounding_size=0.12',
                                fc='#e3f5ee', ec='none'))
    ax.text(bx + w / 2, by + 0.62, 'Block model', ha='center', fontsize=11.5, fontweight='bold',
            color=INK)
    ax.text(bx + w / 2, by + 0.25, 'MLP, 206 demos, 12 s', ha='center', fontsize=10, color=INK)
    ax.add_patch(FancyArrowPatch((bx + 0.85 * w, by - 0.02), (bx + 0.85 * w, y + h + 0.03), arrowstyle='-|>',
                                 mutation_scale=14, color=MUTED, lw=1.2))
    # execution, loop back
    ax.add_patch(FancyArrowPatch((boxes[-1][0] + w / 2, y - 0.02), (boxes[0][0] + w / 2, y - 0.02),
                                 connectionstyle='arc3,rad=-0.1', arrowstyle='-|>',
                                 mutation_scale=18, color=MUTED, lw=1.5))
    ax.text(7.5, -0.42, 'execute the first 8 commands of the chosen plan (Push‑T PD controller), '
            'then replan', ha='center', fontsize=11, color=MUTED, style='italic')
    # legend
    lx, ly = 0.15, -1.05
    for i, (fc, ec, ls, lab) in enumerate([
            (OLD, 'none', '-', 'original Diffusion Policy, unchanged (Chi et al., 2023)'),
            (BLUE, 'none', '-', 'added: ① guarantees the constraint, ②–④ recover success'),
            ('none', MUTED, (0, (4, 3)), 'tested, not kept')]):
        x = lx + [0, 5.5, 12.2][i]
        ax.add_patch(FancyBboxPatch((x, ly), 0.42, 0.28, boxstyle='round,pad=0.01,rounding_size=0.05',
                                    fc=fc, ec=ec, ls=ls, lw=1.2))
        ax.text(x + 0.55, ly + 0.14, lab, va='center', fontsize=10, color=INK)
    save(fig, 'poster_1_inference')




# ------------------------------------------------------------------ 2. results
GROUPS = [('Disk', 'disk'), ('Wall', 'wall'), ('Middle\nbarrier', 'barrier'),
          ('Low\nbarrier', 'barrier_low'), ('Pillars', 'pillars'), ('Dead end\n(U)', 'ushape'),
          ('Frame\n380 px', 'frame190'), ('Frame\n320 px', 'frame160')]
SERIES = [('none', 'Policy alone', MUTED),
          ('lm8h2', 'Learned selection · 8 candidates, 24 steps', AQUA),
          ('lm16h4d', 'Learned selection · 16 candidates, 40 steps', DARK_AQUA),
          ('lm16h4d_dt8g', 'Final method · 16 candidates + filtered detours', BLUE)]


def fig_results(D):
    groups = [g for g in GROUPS if D.get(g[1], 'none') is not None
              and any(D.get(g[1], c) is not None for c, _, _ in SERIES[1:])]
    fig, ax = plt.subplots(figsize=(13, 4.9))
    ax.grid(axis='y', color=GRID, lw=0.8); ax.set_axisbelow(True)
    width = 0.2
    for g, (lab, C) in enumerate(groups):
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
            ax.text(x, hi + 0.015, f'{100 * sc.mean():.0f}', ha='center', va='bottom', fontsize=9,
                    bbox=dict(fc=SURF, ec='none', pad=0.5, alpha=0.9), zorder=5,
                    color=INK, fontweight='bold' if cfg != 'none' else None)
            if vi > 0.005:
                ax.text(x, hi + 0.06, f'viol.\n{100 * vi:.0f}%', ha='center', va='bottom',
                        fontsize=8.5, color=RED, fontweight='bold', zorder=4)
    ax.set_xticks(range(len(groups))); ax.set_xticklabels([g[0] for g in groups], fontsize=11.5)
    ax.set_ylabel('success without violation (%)')
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8]); ax.set_yticklabels(['0', '20', '40', '60', '80'])
    ax.set_ylim(0, 0.9)
    handles = [plt.Rectangle((0, 0), 1, 1, color=col, label=name) for _, name, col in SERIES]
    handles.append(plt.Line2D([], [], color=INK, lw=1.4, ls=(0, (4, 3)),
                              label='policy alone, no constraint'))
    ax.legend(handles=handles, loc='upper center', ncol=2, frameon=False, fontsize=11,
              bbox_to_anchor=(0.5, 1.2))
    ax.text(0.0, -0.2, 'Unseen seeds × 3 models (n ≈ 290 episodes per bar), 95% CI. '
            'Selection: 0 violations everywhere. Red: violations of the policy alone.\n'
            'Missing bar: variant not tested on this constraint.',
            transform=ax.transAxes, ha='left', va='top', fontsize=9, color=MUTED)
    save(fig, 'poster_2_results')



# ------------------------------------------------------------------ 3. trajectories
FINAL = 'lm16h4d_dt8g'


def fig_trajectories(D, model=0):
    rows = [('Disk', 'disk'), ('Barrier', 'barrier'), ('Low barrier', 'barrier_low')]
    cols = [('none', 'Policy alone'), (FINAL, 'Final method')]
    picked = []
    for rl, C in rows:
        if D.get(C, FINAL) is None:
            continue
        for m in range(3):
            seeds = GF.pick_clean(D, C, m, FINAL, n=1)
            if seeds:
                picked.append((rl, C, m, seeds[0]))
                break
    fig, axes = plt.subplots(len(picked), 2, figsize=(7.2, 3.6 * len(picked) + 0.6), squeeze=False)
    for i, (rl, C, m, seed) in enumerate(picked):
        for j, (cfg, cl) in enumerate(cols):
            ep = D.get(C, cfg)[(m, seed)]
            B, P = replay(seed, ep['action_traj'])
            ax = axes[i, j]
            draw_panel(ax, D.zone[C], ep, B, P)
            if i == 0:
                ax.set_title(cl, fontsize=14, color=INK, pad=8)
            for t in ax.texts:
                t.set_fontsize(10)
        axes[i, 0].set_ylabel(rl, fontsize=14, color=INK, labelpad=8)
    handles = [plt.Line2D([], [], color=BLUE, lw=2.5, label='agent path (light → dark)'),
               MplPolygon([[0, 0]], fc=ORANGE, alpha=0.35, ec=ORANGE, hatch='//', label='forbidden zone'),
               MplPolygon([[0, 0]], fc=GRID, ec='none', label='goal pose'),
               MplPolygon([[0, 0]], fc='none', ec=MUTED, ls='--', label='initial block'),
               MplPolygon([[0, 0]], fc=BLUE, alpha=0.75, ec=INK, label='final block (success)'),
               MplPolygon([[0, 0]], fc=GREY, alpha=0.75, ec=INK, label='final block (failure)'),
               plt.Line2D([], [], marker='x', ls='', color=RED, ms=8, label='violation')]
    fig.legend(handles=handles, loc='lower center', ncol=2, frameon=False, fontsize=10.5,
               bbox_to_anchor=(0.5, -0.07))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, 'poster_3_trajectories')

# ------------------------------------------------------------------ 4. mechanisms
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
    env.seed(int(seed)); env.reset()
    for a in actions[:t]:
        env.step(np.asarray(a))
    return env


def projection_example(D, n_cmd=12):
    """A real state where the free policy enters the disk; its next commands, the executed PD
    path, and the projection of that executed path out of the zone (commands moved least)."""
    from guidance_experiment import violations
    z = D.zone['disk']; c = np.array(z['center'], float); R = z['radius']; m = z['margin']
    E = D.get('disk', 'none')
    for (mdl, seed), e in sorted(E.items()):
        inside, _ = violations(np.array(e['agent_traj']), z)
        idx = np.flatnonzero(inside)
        if len(idx) and idx[0] > 40:
            break
    t0 = int(idx[0]) - 6
    env = state_at(seed, e['action_traj'], t0)
    p0 = torch.tensor(np.array(env.agent.position), dtype=torch.float64)
    v0 = torch.tensor(np.array(env.agent.velocity), dtype=torch.float64)
    A = torch.tensor(np.array(e['action_traj'][t0:t0 + n_cmd]), dtype=torch.float64)
    Ap = A.clone().requires_grad_(True)
    opt = torch.optim.Adam([Ap], lr=1.0)
    cc = torch.tensor(c)
    for _ in range(500):
        P = pd_rollout_torch(p0, v0, Ap)
        pen = torch.relu(R + m - torch.linalg.norm(P - cc, dim=-1))
        loss = (pen ** 2).sum() + 1e-3 * ((Ap - A) ** 2).sum()
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        path, path_p = pd_rollout_torch(p0, v0, A).numpy(), pd_rollout_torch(p0, v0, Ap).numpy()
    return dict(c=c, R=R, m=m, p0=p0.numpy(), A=A.numpy(), Ap=Ap.detach().numpy(),
                path=np.concatenate([p0.numpy()[None], path]),
                path_p=np.concatenate([p0.numpy()[None], path_p]))


def fig_mechanisms(D):
    from detour import BLOCK_R, CENTER, _rot, detour_routes
    ex = projection_example(D)
    c, R, m = ex['c'], ex['R'], ex['m']
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 6.1), gridspec_kw=dict(width_ratios=[1, 1, 1.25]))
    pts = np.concatenate([ex['path'], ex['path_p'], ex['A'], ex['Ap'], [c - R - m], [c + R + m]])
    lo, hi = pts.min(0) - 14, pts.max(0) + 14
    side = max(hi - lo); mid = (hi + lo) / 2
    for k, (ax, cmd, P) in enumerate(zip(axes[:2], [ex['A'], ex['Ap']], [ex['path'], ex['path_p']])):
        ax.add_patch(Circle(c, R, fc=ORANGE, alpha=0.18, ec=ORANGE, lw=2, hatch='//', zorder=1))
        ax.add_patch(Circle(c, R + m, fc='none', ec=ORANGE, lw=1, ls=(0, (3, 3)), zorder=1))
        if k == 1:  # how far each command moved
            for a, b in zip(ex['A'], ex['Ap']):
                if np.linalg.norm(b - a) > 2:
                    ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=10,
                                                 color=MUTED, lw=1, zorder=3))
            ax.plot(*ex['A'].T, 'o', ms=6, mfc='none', mec=GREY, mew=1, zorder=3)
        ax.plot(*P.T, color=BLUE, lw=3, solid_capstyle='round', zorder=4)
        inside = np.linalg.norm(P - c, axis=1) < R + m
        if inside.any():
            Pi = np.where(inside[:, None], P, np.nan)
            ax.plot(*Pi.T, color=RED, lw=3.6, zorder=5)
        ax.plot(*cmd.T, ls=(0, (2, 2)), color=INK, lw=1, zorder=5)
        ax.plot(*cmd.T, 'o', ms=7, mfc=SURF, mec=INK, mew=1.5, zorder=6)
        ax.add_patch(Circle(ex['p0'], 6, fc=INK, ec='none', zorder=7))
        ax.set_xlim(mid[0] - side / 2, mid[0] + side / 2); ax.set_ylim(mid[1] + side / 2, mid[1] - side / 2)
        ax.set_aspect('equal'); clean(ax)
        ok = not inside.any()
        ax.text(0.03, 0.04, 'the agent stays out' if ok else 'the agent enters the zone',
                transform=ax.transAxes, fontsize=12.5, fontweight='bold', color=DARK_AQUA if ok else RED)
    axes[0].set_title('a. Raw plan from the policy:\nthe executed path enters the zone',
                      loc='left', fontsize=13.5, color=INK)
    axes[1].set_title('b. PD projection: move the commands\nuntil the EXECUTED path is clear',
                      loc='left', fontsize=13.5, color=INK)
    axes[1].text(0.03, -0.01, 'min ‖A′ − A‖²  s.t.  P = M·A′ + m_p p₀ + m_v v₀  outside the zone\n'
                 '(Gauss–Newton, exact PD model ⇒ 0 violations)', transform=axes[1].transAxes,
                 fontsize=10, color=MUTED, va='top')
    axes[0].text(0.03, -0.01, '12 commands from the denoiser, unconstrained;\nthe agent follows them through a PD controller',
                 transform=axes[0].transAxes, fontsize=10, color=MUTED, va='top')

    # c. geometric detours on the barrier (illustrative state)
    ax = axes[2]
    D.get('barrier', 'none')  # loads the zone
    z = D.zone['barrier']
    bpose = np.array([300.0, 150.0, 0.6])
    p = np.array([215.0, 300.0])
    routes = detour_routes(p, bpose, z)
    ax.set_xlim(40, 472); ax.set_ylim(420, 20); ax.set_aspect('equal'); clean(ax)
    draw_tee(ax, (256, 256, np.pi / 4), fc=GRID, ec='none', zorder=0)
    draw_zone(ax, z)
    ctr = bpose[:2] + _rot(bpose[2]) @ CENTER
    ax.add_patch(Circle(ctr, BLOCK_R, fc='none', ec=MUTED, lw=1, ls=(0, (2, 3)), zorder=1))
    draw_tee(ax, bpose, fc=GREY, alpha=0.85, ec=INK, lw=0.8, zorder=2)
    targets = [ctr + (BLOCK_R + 5) * np.array([np.cos(a), np.sin(a)])
               for a in np.linspace(0, 2 * np.pi, 8, endpoint=False) + bpose[2]]
    for t in targets:
        ax.plot(*t, 'o', ms=6, mfc=SURF, mec=PURPLE, mew=1.5, zorder=5)
    for r in routes:
        r = np.concatenate([p[None], np.asarray(r)])
        ax.plot(*r.T, color=PURPLE, lw=1.8, alpha=0.75, zorder=3, solid_capstyle='round')
        ax.add_patch(FancyArrowPatch(r[-2], r[-1], arrowstyle='-|>', mutation_scale=12,
                                     color=PURPLE, lw=0, zorder=4))
    ax.add_patch(Circle(p, 15, fc=INK, alpha=0.85, ec='none', zorder=6))
    ax.text(p[0] + 20, p[1] + 22, 'agent', fontsize=11, color=INK, va='center')
    ax.text(ctr[0] + 38, ctr[1] - 82, 'block', fontsize=11, color=INK)
    ax.set_title(f'c. Geometric detours: {len(routes)} routes around the zone\n'
                 'to points around the block, added as candidates', loc='left', fontsize=13.5, color=INK)
    ax.text(0.02, 0.03, 'shortest paths in a visibility graph (zone corners, block disc);\n'
            'kept only if the look-ahead scores them ≥ 0.1 above the best policy plan',
            transform=ax.transAxes, fontsize=9.5, color=MUTED)
    handles = [plt.Line2D([], [], ls=(0, (2, 2)), marker='o', mfc=SURF, mec=INK, color=INK,
                          label='commands (the plan)'),
               plt.Line2D([], [], color=BLUE, lw=3, label='executed agent path (exact PD)'),
               plt.Line2D([], [], color=RED, lw=3.5, label='violation'),
               plt.Line2D([], [], color=ORANGE, lw=1, ls=(0, (3, 3)), label='15 px margin (agent radius)'),
               plt.Line2D([], [], color=PURPLE, lw=1.8, marker='o', mfc=SURF, mec=PURPLE,
                          label='detour route and its target'),
               MplPolygon([[0, 0]], fc=GRID, ec='none', label='goal pose')]
    fig.legend(handles=handles, loc='lower center', ncol=6, frameon=False, fontsize=10.5,
               bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, 'poster_4_mechanisms')


@click.command()
@click.option('--only', default='', help='comma-separated figure numbers, e.g. 2,3')
def main(only):
    todo = set(only.split(',')) if only else {'1', '2', '3', '4'}
    G = 'data/guidance_output/'
    D = Data([G + d for d in ('confirm', 'frame', 'exp10', 'exp11', 'exp12', 'exp13', 'exp15')
              if pathlib.Path(G + d).exists()])
    if '1' in todo:
        fig_inference()
    if '2' in todo:
        fig_results(D)
    if '3' in todo:
        fig_trajectories(D)
    if '4' in todo:
        fig_mechanisms(D)


if __name__ == '__main__':
    main()
