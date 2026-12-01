"""
The three poster figures (300 dpi PNG in poster/).

  poster_1_inference     one inference step: unchanged Diffusion Policy parts (grey) vs
                         parts added for the spatial constraint (colour)
  poster_2_results       P(success without violation) for every constraint and method
  poster_3_trajectories  same initial condition: policy alone vs final method

python poster_figures.py
python poster_figures.py --only 2
"""
import pathlib

import click
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon as MplPolygon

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
    ax.text(gx + gw + 0.15, gy + 0.45, 'testée, inutile\nune fois l\'étape ①\nen place',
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
    save(fig, 'poster_1_inference')




# ------------------------------------------------------------------ 2. results
GROUPS = [('Disque', 'disk'), ('Mur', 'wall'), ('Barrière\nau milieu', 'barrier'),
          ('Barrière\nbasse', 'barrier_low'), ('Piliers', 'pillars'), ('Cul-de-sac\n(U)', 'ushape'),
          ('Cadre\n380 px', 'frame190'), ('Cadre\n320 px', 'frame160'),
          ('Cadre\n260 px', 'frame130'), ('Cadre\n220 px', 'frame110')]
SERIES = [('none', 'Policy seule', MUTED),
          ('lm8h2', 'Sélection apprise · 8 candidats, 24 pas', AQUA),
          ('lm16h4d', 'Sélection apprise · 16 candidats, 40 pas', DARK_AQUA),
          ('lm16h4d_dt8g', 'Méthode finale · 16 candidats + contournements filtrés', BLUE)]


def fig_results(D):
    groups = [g for g in GROUPS if D.get(g[1], 'none') is not None
              and any(D.get(g[1], c) is not None for c, _, _ in SERIES[1:])]
    fig, ax = plt.subplots(figsize=(15, 4.9))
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
                ax.text(x, hi + 0.06, f'viol.\n{100 * vi:.0f} %', ha='center', va='bottom',
                        fontsize=8.5, color=RED, fontweight='bold', zorder=4)
    ax.set_xticks(range(len(groups))); ax.set_xticklabels([g[0] for g in groups], fontsize=11.5)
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
            'Barre absente : variante non testée sur cette contrainte.',
            transform=ax.transAxes, ha='left', va='top', fontsize=9, color=MUTED)
    save(fig, 'poster_2_results')



# ------------------------------------------------------------------ 3. trajectories
FINAL = 'lm16h4d_dt8g'


def fig_trajectories(D, model=0):
    rows = [('Disque', 'disk'), ('Barrière', 'barrier'), ('Barrière basse', 'barrier_low')]
    cols = [('none', 'Policy seule'), (FINAL, 'Méthode finale')]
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
    save(fig, 'poster_3_trajectories')


@click.command()
@click.option('--only', default='', help='comma-separated figure numbers, e.g. 2,3')
def main(only):
    todo = set(only.split(',')) if only else {'1', '2', '3'}
    G = 'data/guidance_output/'
    D = Data([G + d for d in ('confirm', 'frame', 'exp10', 'exp11', 'exp12', 'exp13', 'exp15')
              if pathlib.Path(G + d).exists()])
    if '1' in todo:
        fig_inference()
    if '2' in todo:
        fig_results(D)
    if '3' in todo:
        fig_trajectories(D)


if __name__ == '__main__':
    main()
