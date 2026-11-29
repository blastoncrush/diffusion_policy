"""
Why the guidance 'switches off' at the end of denoising (rapport.md, section 2).

With eps_hat = eps + lambda*sqrt(1-abar_t)*g, the DDPM posterior mean
  mu = (x_t - beta_t/sqrt(1-abar_t) * eps_hat) / sqrt(alpha_t)
is shifted by  -lambda * beta_t / sqrt(alpha_t) * g : the effective guidance step is
proportional to beta_t, which is tiny at the last steps of the cosine schedule.
(Equivalently, x0_hat moves by lambda*(1-abar_t)/sqrt(abar_t)*g and the posterior mean
weights x0_hat by sqrt(abar_{t-1})*beta_t/(1-abar_t); same product. clip_sample=True can
only shrink it further.)

python guidance_schedule.py -c data/checkpoints/pusht_lowdim_cnn_epoch0550_0.969.ckpt
"""
import pathlib

import click
import dill
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler

INK, MUTED, GRID = '#0b0b0b', '#52514e', '#e4e3df'
BLUE, ORANGE, AQUA = '#2a78d6', '#eb6834', '#1baf7a'
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK,
                     'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.spines.top': False,
                     'axes.spines.right': False, 'figure.facecolor': 'white'})


@click.command()
@click.option('-c', '--checkpoint', default='data/checkpoints/pusht_lowdim_cnn_epoch0550_0.969.ckpt')
@click.option('-o', '--output', default='rapport_figures/guidance_schedule.png')
def main(checkpoint, output):
    cfg = torch.load(open(checkpoint, 'rb'), pickle_module=dill, map_location='cpu')['cfg']
    kw = {k: v for k, v in dict(cfg.policy.noise_scheduler).items() if k != '_target_'}
    s = DDPMScheduler(**kw)
    t = np.arange(kw['num_train_timesteps'])
    beta, alpha, abar = s.betas.numpy(), s.alphas.numpy(), s.alphas_cumprod.numpy()
    mean_shift = beta / np.sqrt(alpha)                 # shift of mu_{t-1} per unit lambda*grad
    eps_factor = np.sqrt(1 - abar)                      # factor written in the formula
    x0_shift = (1 - abar) / np.sqrt(abar)               # shift of x0_hat per unit lambda*grad

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
    for y, col, lab in [(x0_shift, AQUA, 'déplacement de x̂₀  (1−ᾱ_t)/√ᾱ_t'),
                        (eps_factor, ORANGE, 'facteur appliqué à ε  √(1−ᾱ_t)'),
                        (mean_shift, BLUE, 'pas effectif sur x_{t−1}  β_t/√α_t')]:
        ax.plot(t, y, color=col, lw=2, label=lab)
    ax.set_yscale('log')
    ax.invert_xaxis()  # denoising runs from t = 99 to t = 0
    ax.set_xlabel('Pas de diffusion t  (le débruitage va de gauche à droite)')
    ax.set_ylabel('Facteur multiplicatif de λ·∇c')
    ax.legend(frameon=False, fontsize=8, loc='lower left')
    for tt in (0, 9):
        ax.annotate(f'β/√α = {mean_shift[tt]:.1e}', (tt, mean_shift[tt]), xytext=(-8, 10),
                    textcoords='offset points', fontsize=7, color=MUTED, ha='right')
    ax.set_title(f"Schedule {kw['beta_schedule']}, {kw['num_train_timesteps']} pas : "
                 'la guidance s\'éteint en fin de débruitage', fontsize=9, color=INK)
    fig.tight_layout()
    out = pathlib.Path(output); out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    print(f'beta_t/sqrt(alpha_t): t=99 {mean_shift[99]:.3g}, t=50 {mean_shift[50]:.3g}, '
          f't=10 {mean_shift[10]:.3g}, t=0 {mean_shift[0]:.3g}; ratio max/min '
          f'{mean_shift.max() / mean_shift.min():.0f}')
    print(f'last 10 steps carry {mean_shift[:10].sum() / mean_shift.sum():.1%} of the total guidance')
    print('saved', out)


if __name__ == '__main__':
    main()
