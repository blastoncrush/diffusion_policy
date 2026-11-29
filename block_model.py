"""
Learned model of the Push-T block, trained on the demonstration dataset only (experiment 8,
rapport.md section 12). It replaces the privileged simulator of the look-ahead selection
(guidance_experiment.py --lookahead_model).

Why this is a small learning problem:
  * the agent is a KINEMATIC pymunk body driven by a known PD law: its sub-step path is an
    exact function of (position, velocity, action), contacts included (pd_path);
  * space.damping = 0: the block loses all its velocity at every sub-step, it is
    quasi-static. Its motion over one control step depends only on its pose and on the path
    swept by the agent.
So the model is  delta_pose (block frame) = gate * MLP(agent sub-step path in the block frame),
with a geometric contact gate (no contact possible -> exactly zero motion, no drift).
Translation and rotation invariance are built in by the block frame.

Train + evaluate:   python block_model.py -o data/block_model.pt
"""
import pathlib

import click
import numpy as np
import torch
import torch.nn as nn

S, L = 30.0, 4.0
BAR = np.array([[-L * S / 2, 0.0], [L * S / 2, S]])      # (lo, hi) of the bar, block frame
STEM = np.array([[-S / 2, S], [S / 2, L * S]])           # (lo, hi) of the stem
AGENT_R = 15.0
GATE = AGENT_R + 3.0  # contact possible if a sub-step point is closer than this to the T
DEMO = 'data/pusht/pusht_cchi_v7_replay.zarr'


def pd_path(p, v, a, k_p=100.0, k_v=20.0, n=10, dt=0.01):
    """Exact sub-step path of the kinematic agent (pusht_env.py step). p, v, a: (..., 2).
    Returns path (..., n, 2), final p, final v."""
    path = []
    for _ in range(n):
        v = v + dt * (k_p * (a - p) - k_v * v)
        p = p + dt * v
        path.append(p)
    return np.stack(path, -2), p, v


def rot(th):
    c, s = np.cos(th), np.sin(th)
    return np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2)  # (..., 2, 2)


def to_block_frame(path, bpose):
    """path (B, n, 2) world -> block frame (B, n, 2)."""
    R = rot(bpose[:, 2])
    return np.einsum('bji,bnj->bni', R, path - bpose[:, None, :2])


def box_dist(q, box):
    d = np.maximum(np.maximum(box[0] - q, 0), q - box[1])
    return np.linalg.norm(d, axis=-1)


def contact_gate(q):
    """q (B, n, 2) block-frame path -> (B,) True if the agent may touch the T."""
    return np.minimum(box_dist(q, BAR), box_dist(q, STEM)).min(-1) < GATE


class Net(nn.Module):
    def __init__(self, n=10, h=256):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(2 * n, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(),
                               nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 3))
        self.register_buffer('out_scale', torch.ones(3))

    def forward(self, q):  # q: (B, n, 2) block frame, px
        return self.f(q.flatten(1) / 100.0) * self.out_scale


class BlockModel:
    """Inference wrapper: step(bpose (B,3), path (B,n,2) world) -> new bpose (B,3)."""

    def __init__(self, path, device='cpu'):
        ck = torch.load(path, map_location=device)
        self.net = Net().to(device)
        self.net.load_state_dict(ck['state_dict'])
        self.net.eval()
        self.device = device

    @torch.no_grad()
    def step(self, bpose, path):
        bpose = np.asarray(bpose, np.float64)
        q = to_block_frame(path, bpose)
        g = contact_gate(q)
        out = bpose.copy()
        if g.any():
            d = self.net(torch.as_tensor(q[g], dtype=torch.float32, device=self.device)).cpu().numpy()
            R = rot(bpose[g, 2])
            out[g, :2] += np.einsum('bij,bj->bi', R, d[:, :2])
            out[g, 2] += d[:, 2]
        return out


def load_transitions(path=DEMO):
    """Replay the exact PD on every demo episode to recover the agent velocity, then build
    (block-frame path, block-frame delta pose) transitions. Returns dict of arrays + episode id."""
    import zarr
    z = zarr.open(path, 'r')
    st, act = z['data/state'][:].astype(np.float64), z['data/action'][:].astype(np.float64)
    ends = z['meta/episode_ends'][:]
    Q, D, E, B0, B1, PATH, resid = [], [], [], [], [], [], []
    start = 0
    for e, end in enumerate(ends):
        s, a = st[start:end], act[start:end]
        p, v = s[0, :2].copy(), np.zeros(2)
        for t in range(len(s) - 1):
            path, p, v = pd_path(p, v, a[t])
            resid.append(np.linalg.norm(p - s[t + 1, :2]))
            p = s[t + 1, :2].copy()  # re-anchor on the recorded position
            b0, b1 = s[t, 2:], s[t + 1, 2:]
            q = to_block_frame(path[None], b0[None])[0]
            R = rot(np.array([b0[2]]))[0]
            dxy = R.T @ (b1[:2] - b0[:2])
            dth = (b1[2] - b0[2] + np.pi) % (2 * np.pi) - np.pi
            Q.append(q); D.append([dxy[0], dxy[1], dth]); E.append(e)
            B0.append(b0); B1.append(b1); PATH.append(path)
        start = end
    return dict(q=np.array(Q), d=np.array(D), ep=np.array(E), b0=np.array(B0), b1=np.array(B1),
                path=np.array(PATH), pd_resid=np.array(resid), ends=ends)


def kp_err(b_pred, b_true):
    """Mean distance (px) between the 4 corners of the bar + stem tip, predicted vs true."""
    pts = np.array([[-60, 0], [60, 0], [60, 30], [-60, 30], [0, 120]], float)
    def world(b):
        return np.einsum('bij,kj->bki', rot(b[:, 2]), pts) + b[:, None, :2]
    return np.linalg.norm(world(b_pred) - world(b_true), axis=-1).mean(-1)


@click.command()
@click.option('-o', '--output', default='data/block_model.pt')
@click.option('--epochs', default=60)
@click.option('--seed', default=0)
def main(output, epochs, seed):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    T = load_transitions()
    print(f"PD replay residual (px): median {np.median(T['pd_resid']):.3g}, "
          f"p99 {np.percentile(T['pd_resid'], 99):.3g}  (0 = the agent model is exact)")
    g = contact_gate(T['q'])
    moved = np.linalg.norm(T['d'][:, :2], axis=1) + 30 * np.abs(T['d'][:, 2]) > 0.5
    print(f"transitions {len(g)}, gated {g.mean():.2f}, moved {moved.mean():.2f}, "
          f"moved but not gated {np.mean(moved & ~g):.4f} (missed contacts)")
    n_ep = len(T['ends'])
    test_eps = rng.choice(n_ep, n_ep // 10, replace=False)
    te = np.isin(T['ep'], test_eps)
    tr_idx = np.flatnonzero(g & ~te)
    q = torch.tensor(T['q'], dtype=torch.float32)
    d = torch.tensor(T['d'], dtype=torch.float32)
    net = Net()
    net.out_scale.copy_(d[tr_idx].std(0) + 1e-6)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    w = 1.0 / net.out_scale
    for ep in range(epochs):
        perm = tr_idx[rng.permutation(len(tr_idx))]
        tot = 0.0
        for i in range(0, len(perm), 256):
            b = perm[i:i + 256]
            loss = (((net(q[b]) - d[b]) * w) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(b)
        sched.step()
        if ep % 10 == 9 or ep == epochs - 1:
            print(f'epoch {ep + 1}: train loss {tot / len(perm):.4f}')
    out = pathlib.Path(output); out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'state_dict': net.state_dict(), 'test_episodes': test_eps}, out)
    print('saved', out)

    # ---- held-out evaluation: one step and open-loop over 8 / 24 steps -----------------
    model = BlockModel(out)
    idx = np.flatnonzero(te)
    one = kp_err(model.step(T['b0'][idx], T['path'][idx]), T['b1'][idx])
    zero = kp_err(T['b0'][idx], T['b1'][idx])
    gi = g[idx]
    print(f'held-out one-step keypoint error (px), contact steps: model {one[gi].mean():.2f} '
          f'vs static block {zero[gi].mean():.2f}')
    for H in (8, 24):
        em, ez = [], []
        for e in test_eps:
            ii = np.flatnonzero(T['ep'] == e)
            for s0 in range(0, len(ii) - H, H):
                b = T['b0'][ii[s0]][None].copy()
                for t in range(H):
                    b = model.step(b, T['path'][ii[s0 + t]][None])
                bt = T['b1'][ii[s0 + H - 1]][None]
                em.append(kp_err(b, bt)[0]); ez.append(kp_err(T['b0'][ii[s0]][None], bt)[0])
        em, ez = np.array(em), np.array(ez)
        print(f'held-out open-loop {H} steps: keypoint error median {np.median(em):.1f} / '
              f'p90 {np.percentile(em, 90):.1f} px  (static block: {np.median(ez):.1f} / '
              f'{np.percentile(ez, 90):.1f})')


if __name__ == '__main__':
    main()
