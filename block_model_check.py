"""
Experiment 8 sanity check (rapport.md section 12): on the plans of the policy itself, does the
learned block model rank the look-ahead candidates like the simulator does?
At every planning step of a few look-ahead episodes, the K candidates are scored twice with
the SAME plans (same sampler seed): by the simulator and by the learned model. Reports the
top-1 agreement and the regret (simulator score of the model's pick vs of the best pick).
The episode itself follows the simulator's choice.

python block_model_check.py -n 6 --max_steps 120
"""
import click
import numpy as np
import torch

import guidance_experiment as G
from block_model import BlockModel


@click.command()
@click.option('-c', '--checkpoint', default='data/checkpoints/pusht_lowdim_cnn_epoch0550_0.969.ckpt')
@click.option('-m', '--model', default='data/block_model.pt')
@click.option('-n', '--n_episodes', default=6)
@click.option('--max_steps', default=120)
@click.option('-K', default=8)
@click.option('-M', default=2)
@click.option('-d', '--device', default='cpu')
def main(checkpoint, model, n_episodes, max_steps, k, m, device):
    policy, cfg = G.load_policy(checkpoint, torch.device(device))
    zone = dict(type='disk', center=[200., 400.], radius=50., margin=15.)
    cost_px, scale = G.disk_cost_px([200, 400], 50, 15)
    start = policy.n_obs_steps - 1 if policy.oa_step_convention else policy.n_obs_steps
    pd_cost = G.PDAwareCost(cost_px, policy.horizon, start)
    policy.guidance_cost = G.to_normalized(policy.normalizer, pd_cost)
    policy.guidance_project = G.make_projector(policy.normalizer, pd_cost, scale, 10,
                                               precond=pd_cost.precond(policy.horizon), damping=0.5)
    policy.guidance_scale = 0.0
    bm = BlockModel(model)
    orig = G.lookahead_select
    rec = []

    def both(*a, **kw):
        s = np.random.randint(1 << 30)
        torch.manual_seed(s); out_m = orig(*a[:11], bmodel=bm)
        fm = G.lookahead_select.last_final.copy()
        torch.manual_seed(s); out_s = orig(*a[:11])
        fs = G.lookahead_select.last_final.copy()
        for x, y in zip(fs, fm):
            rec.append((x.argmax() == y.argmax(), x.max() - x[y.argmax()], x.max() - x.min(),
                        np.corrcoef(x, y)[0, 1] if x.std() > 0 and y.std() > 0 else np.nan))
        return out_s

    G.lookahead_select = both
    torch.manual_seed(0); np.random.seed(0)
    eps, _ = G.rollout(policy, cfg, list(range(4300100, 4300100 + n_episodes)), max_steps, zone,
                       pd_cost.set_state, lookahead_k=k, lookahead_plans=m)
    r = np.array(rec, float)
    spread = r[:, 2] > 0.02  # steps where the candidates differ at all
    print(f'planning steps {len(r)}, with distinct candidate scores {spread.mean():.2f}')
    print(f'top-1 agreement (distinct steps) {r[spread, 0].mean():.2f}; chance {1 / k:.2f}')
    print(f'regret (sim score of model pick vs best), distinct steps: mean {r[spread, 1].mean():.3f}'
          f' / spread best-worst {r[spread, 2].mean():.3f}  -> recovered '
          f'{1 - r[spread, 1].mean() / r[spread, 2].mean():.2f} of the selection gain')
    print(f'Pearson(sim, model scores) median {np.nanmedian(r[spread, 3]):.2f}')
    print('success', np.mean([e['success'] for e in eps]))


if __name__ == '__main__':
    main()
