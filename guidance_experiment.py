"""
Cost guidance at inference time (no retraining) on the Push-T lowdim policy.

During denoising:  eps_hat = eps_theta + lambda * sqrt(1 - abar_t) * grad_A c(A_hat_0)
(see DiffusionUnetLowdimPolicy._guide). Cost c = forbidden disk for the agent.

Usage:
python guidance_experiment.py -c data/checkpoints/pusht_lowdim_cnn_epoch0550_0.969.ckpt \
    -o data/guidance_output -l 0,1,3,10,30,100 -n 50
Variants: --margin 25 (larger safety margin), --final_proj 5 (post-hoc projection),
--best_of_k 16 (keep the lowest-cost of 16 samples), --pd_aware (cost on the PD-tracked
agent path), --proj_target pd (project the PD-tracked path), --n_action_steps 4 (replan
more often), --guidance_mode dps|backward, --recurrence 4; they can be combined.
"""
import json
import pathlib
import time

import click
import dill
import hydra
import numpy as np
import torch

from diffusion_policy.env.pusht.pusht_env import pymunk_to_shapely
from diffusion_policy.env.pusht.pusht_keypoints_env import PushTKeypointsEnv


def disk_cost_px(center_px, radius_px, margin_px):
    """Cost on an action trajectory in *pixels* (B,T,2) -> (B,). Returns (cost, scale)."""
    center = torch.tensor(center_px, dtype=torch.float32)
    r = radius_px + margin_px

    def cost(a):
        d = torch.linalg.norm(a - center.to(a.device), dim=-1)
        pen = torch.relu(r - d) / r  # dimensionless penetration depth
        return (pen ** 2).sum(dim=-1)
    return cost, r


def frame_cost_px(lo_px, hi_px, margin_px, scale_px=50.0):
    """Frame = the agent must STAY INSIDE the rectangle [lo, hi] (keep-in constraint, the
    feasible set is convex). Cost on pixel trajectories (B,T,2) -> (B,): squared depth by
    which each waypoint leaves the rectangle shrunk by the margin, per axis. With
    c = sum (depth/scale)^2 the projector's Newton step moves a point by exactly its depth."""
    lo = torch.tensor(lo_px, dtype=torch.float32) + margin_px
    hi = torch.tensor(hi_px, dtype=torch.float32) - margin_px

    def cost(a):
        out = torch.relu(lo.to(a.device) - a) + torch.relu(a - hi.to(a.device))
        return ((out / scale_px) ** 2).sum(dim=(-1, -2))
    return cost, scale_px


def to_normalized(normalizer, cost_px):
    """The zone is defined in pixels; the (differentiable, affine) unnormalization
    maps it into the normalized action space the diffusion model works in."""
    return lambda naction: cost_px(normalizer['action'].unnormalize(naction))


def make_projector(normalizer, cost_px, scale, n_steps, precond=None, damping=1.0):
    """Projection onto the feasible set by a few gradient steps on the cost, in pixel
    space. With c = sum (pen/scale)^2 on the waypoints, the step scale^2/2 moves each
    penetrating waypoint by exactly its penetration depth (Newton step), so a handful
    of steps is enough; waypoints outside the zone are untouched.
    For the PD-aware cost (positions = M @ actions + ...), `precond` (T,) is the
    diagonal Gauss-Newton preconditioner n_sub / sum_n M[n,j]^2; steps are damped and
    capped at `scale` px per waypoint and iteration to stay stable."""
    def project(naction):
        a = normalizer['action'].unnormalize(naction).detach()
        pc = None if precond is None else precond.to(a.device)[None, :, None]
        for _ in range(n_steps):
            with torch.enable_grad():
                a.requires_grad_(True)
                g, = torch.autograd.grad(cost_px(a).sum(), a)
            step = 0.5 * scale ** 2 * g * (1.0 if pc is None else damping * pc)
            n = torch.linalg.norm(step, dim=-1, keepdim=True).clamp(min=1e-9)
            a = (a - step * torch.clamp(scale / n, max=1.0)).detach()
        return normalizer['action'].normalize(a)
    return project


def pd_matrices(n_act, k_p=100.0, k_v=20.0, sim_hz=100, control_hz=10):
    """Push-T moves the (kinematic) agent with a PD controller towards each action,
    integrated with semi-implicit Euler over sim_hz/control_hz substeps
    (pusht_env.py: v += dt*(k_p*(a-p) - k_v*v); p += dt*v). This is linear, so every
    substep position is  A @ actions + P * p0 + V * v0  (per axis). Returns A (N,n_act),
    P (N,), V (N,) with N = n_act * n_sub, computed by simulating basis inputs."""
    n_sub, dt = sim_hz // control_hz, 1.0 / sim_hz

    def sim(u, p, v):
        out = []
        for j in range(n_act):
            for _ in range(n_sub):
                v = v + dt * (k_p * (u[j] - p) - k_v * v)
                p = p + dt * v
                out.append(p)
        return np.array(out)
    zero = np.zeros(n_act)
    A = np.stack([sim(np.eye(n_act)[j], 0.0, 0.0) for j in range(n_act)], axis=1)
    return (torch.tensor(A, dtype=torch.float32), torch.tensor(sim(zero, 1.0, 0.0), dtype=torch.float32),
            torch.tensor(sim(zero, 0.0, 1.0), dtype=torch.float32), n_sub)


class PDAwareCost:
    """Evaluates the pixel cost on the positions the agent will *actually* go through
    (PD tracking simulated from its current position/velocity) instead of on the
    commanded waypoints. `start` = index of the first action executed by the env."""
    def __init__(self, cost_px, horizon, start):
        self.cost_px, self.start = cost_px, start
        self.A, self.P, self.V, self.n_sub = pd_matrices(horizon - start)
        self.p0 = self.v0 = None

    def precond(self, horizon):
        """Diagonal Gauss-Newton preconditioner over the full horizon (see make_projector)."""
        pc = torch.ones(horizon)
        pc[self.start:] = self.n_sub / (self.A ** 2).sum(0)
        return pc

    def set_state(self, p0, v0):  # (B,2) agent position / velocity, in pixels
        self.p0 = torch.as_tensor(np.asarray(p0), dtype=torch.float32)
        self.v0 = torch.as_tensor(np.asarray(v0), dtype=torch.float32)

    def __call__(self, a):
        a = a[:, self.start:]
        dev = a.device
        k = a.shape[0] // self.p0.shape[0]  # best-of-K repeats each observation k times
        p0 = self.p0.to(dev).repeat_interleave(k, 0)
        v0 = self.v0.to(dev).repeat_interleave(k, 0)
        pos = (torch.einsum('nj,bjd->bnd', self.A.to(dev), a)
               + self.P.to(dev)[None, :, None] * p0[:, None] + self.V.to(dev)[None, :, None] * v0[:, None])
        return self.cost_px(pos) / self.n_sub  # same scale as the per-waypoint cost


def _wall_frame(p0, p1):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    L = np.linalg.norm(p1 - p0)
    u = (p1 - p0) / L
    n = np.array([-u[1], u[0]])
    return p0, u, n, L


def wall_cost_px(p0_px, p1_px, thickness_px, margin_px):
    """Virtual wall = segment [p0,p1] of given thickness that must not be crossed
    (going around its ends is allowed). The 'home' side is the side of the first
    action of the trajectory; inside the wall's extent, the band |h| < w/2 and the
    whole opposite side are penalized (depth grows linearly behind the wall).
    Cost on pixel trajectories (B,T,2) -> (B,). Returns (cost, scale)."""
    p0, u, n, L = [torch.tensor(v, dtype=torch.float32) for v in _wall_frame(p0_px, p1_px)]
    half = thickness_px / 2 + margin_px

    def cost(a):
        a = a - p0.to(a.device)
        s = a @ u.to(a.device)                      # coordinate along the wall
        h = a @ n.to(a.device)                      # signed distance to the wall line
        home = torch.sign(h[:, :1].detach())        # side of the first action
        home = torch.where(home == 0, torch.ones_like(home), home)
        in_extent = ((s > -margin_px) & (s < L + margin_px)).float()
        depth = torch.relu(half - home * h) / half
        return (in_extent * depth ** 2).sum(dim=-1)
    return cost, half


def multi_cost_px(parts):
    """Union of obstacles (exp. 13): sum of the part costs, each rescaled to the common
    scale S = max scale, so that the projector's Newton step still moves a penetrating
    point by its depth: (pen / s_i)^2 * (s_i / S)^2 = (pen / S)^2."""
    S = max(s for _, s in parts)

    def cost(a):
        return sum(c(a) * (s / S) ** 2 for c, s in parts)
    return cost, S


def parse_parts(spec, margin):
    """'disk:cx,cy,r;wall:x0,y0,x1,y1,w;...' -> list of zone dicts and of (cost, scale)."""
    zones, costs = [], []
    for item in spec.split(';'):
        kind, vals = item.split(':')
        v = [float(x) for x in vals.split(',')]
        if kind == 'disk':
            zones.append(dict(type='disk', center=v[:2], radius=v[2], margin=margin))
            costs.append(disk_cost_px(v[:2], v[2], margin))
        elif kind == 'wall':
            zones.append(dict(type='wall', p0=v[:2], p1=v[2:4], thickness=v[4], margin=margin))
            costs.append(wall_cost_px(v[:2], v[2:4], v[4], margin))
        else:
            raise ValueError(kind)
    return zones, costs


def violations(p, zone):
    """p: (N,2) agent positions. Returns per-step 'inside forbidden region' mask
    and whether the episode violated the constraint."""
    if zone['type'] == 'multi':
        res = [violations(p, z) for z in zone['parts']]
        return np.any([r[0] for r in res], 0), any(r[1] for r in res)
    if zone['type'] == 'disk':
        inside = np.linalg.norm(p - np.array(zone['center']), axis=-1) < zone['radius']
        return inside, bool(inside.any())
    if zone['type'] == 'frame':
        # forbidden = outside the frame, but only once the agent has entered it: the agent
        # may start outside (Push-T resets anywhere in [50,450]^2) and come in; leaving
        # afterwards is a violation. So no episode is excluded as 'starting inside'.
        out = ((p < np.array(zone['lo'])) | (p > np.array(zone['hi']))).any(-1)
        entered = np.cumsum(~out) > 0
        inside = out & entered
        return inside, bool(inside.any())
    p0, u, n, L = _wall_frame(zone['p0'], zone['p1'])
    s, h = (p - p0) @ u, (p - p0) @ n
    ext = (s >= 0) & (s <= L)
    inside = ext & (np.abs(h) < zone['thickness'] / 2)
    # also catch crossings between two consecutive control steps
    crossed = ext[:-1] & ext[1:] & (np.sign(h[:-1]) != np.sign(h[1:]))
    return inside, bool(inside.any() or crossed.any())


def load_policy(checkpoint, device):
    payload = torch.load(open(checkpoint, 'rb'), pickle_module=dill, map_location='cpu')
    cfg = payload['cfg']
    cls = hydra.utils.get_class(cfg._target_)
    workspace = cls(cfg, output_dir='/tmp/_unused')
    workspace.load_payload(payload, exclude_keys=None, include_keys=None)
    policy = workspace.ema_model if cfg.training.use_ema else workspace.model
    policy.to(device).eval()
    return policy, cfg


def get_sim_state(env):
    """Full dynamic state of a Push-T env (positions *and* velocities)."""
    a, b = env.agent, env.block
    return (tuple(a.position), tuple(a.velocity), tuple(b.position), float(b.angle),
            tuple(b.velocity), float(b.angular_velocity))


def set_sim_state(env, st):
    """Copy a state from get_sim_state into another env, without stepping the physics
    (env._set_state would step once and drop the velocities)."""
    ap, av, bp, ba, bv, bw = st
    env.agent.position, env.agent.velocity = ap, av
    env.block.angle = ba
    env.block.position, env.block.velocity, env.block.angular_velocity = bp, bv, bw
    env.space.reindex_shapes_for_body(env.agent)
    env.space.reindex_shapes_for_body(env.block)


def env_reward(env):
    """Reward and done of the env's current pose, computed as in PushTEnv.step (no physics)."""
    goal = pymunk_to_shapely(env._get_goal_pose_body(env.goal_pose), env.block.shapes)
    cov = goal.intersection(pymunk_to_shapely(env.block, env.block.shapes)).area / goal.area
    return float(np.clip(cov / env.success_threshold, 0, 1)), cov > env.success_threshold


def stagnating(P, B, W=16):
    """Hesitation (exp. 14): over the last W steps the agent travelled a lot (> 80 px) but went
    nowhere (net displacement < 30 % of the path) and the block did not move (< 8 px)."""
    if len(P) < W + 1:
        return False
    seg = np.asarray(P[-W - 1:], float)
    L = np.linalg.norm(np.diff(seg, axis=0), axis=1).sum()
    D = np.linalg.norm(seg[-1] - seg[0])
    b0, b1 = np.asarray(B[-W - 1], float), np.asarray(B[-1], float)
    bm = np.linalg.norm(b1[:2] - b0[:2]) + 30 * abs(b1[2] - b0[2])
    return bool(L > 80 and D < 0.3 * L and bm < 8)


def imagine_free(policy, bmodel, sims, idx, hist, states, plan0, rows, To, Do, n_plans):
    """Imagined rollout of the UNCONSTRAINED policy (no projection: it may cross the zone)
    from the current state of envs idx[rows], with the exact PD agent and the learned block
    model. plan0 (len(rows), Ta, 2): its first, raw plan. Returns the agent sub-step path
    (len(rows), n_plans * Ta * 10, 2): where the policy wants to go."""
    from block_model import pd_path
    Ta = plan0.shape[1]
    ap = np.array([states[o][0] for o in rows], float)
    av = np.array([states[o][1] for o in rows], float)
    bp = np.array([[*states[o][2], states[o][3]] for o in rows], float)
    sim = [sims[idx[o]][0] for o in rows]
    for j, o in enumerate(rows):
        set_sim_state(sim[j], states[o])
    shist = [list(hist[idx[o]][-To:]) for o in rows]
    pos = []
    saved = policy.guidance_project
    policy.guidance_project = None
    try:
        for m in range(n_plans):
            if m == 0:
                plan = plan0
            else:
                ob = torch.from_numpy(np.stack([np.stack(h[-To:]) for h in shist]).astype(np.float32))
                plan = policy.predict_action({'obs': ob.to(policy.device)})['action'].cpu().numpy()
            for t in range(Ta):
                path, ap, av = pd_path(ap, av, plan[:, t])
                bp = bmodel.step(bp, path)
                for j in range(len(rows)):
                    set_sim_state(sim[j], (tuple(ap[j]), (0.0, 0.0), tuple(bp[j, :2]),
                                           float(bp[j, 2]), (0.0, 0.0), 0.0))
                    shist[j].append(sim[j]._get_obs()[:Do])
                pos.append(path)
    finally:
        policy.guidance_project = saved
    return np.concatenate(pos, 1)


def intent_targets(path, zone, offsets=(0, 40, 80)):
    """Where the imagined unconstrained agent comes out of the forbidden region (sub-step
    resolution, so a thin barrier is not jumped over), and 4 and 8 steps later. None if the
    imagined path never enters the region."""
    inside, _ = violations(path, zone)
    if not inside.any():
        return None
    i_in = int(np.argmax(inside))
    out = np.flatnonzero(~inside[i_in:]) + i_in
    if len(out) == 0:
        return None
    return [path[min(out[0] + d, len(path) - 1)] for d in offsets]


def lookahead_select(policy, envs, sims, idx, hist, To, Do, zone, state_hook, K, M,
                     bmodel=None, dense=0.0, detour=0, detour_margin=0.0, res=None):
    """Propose-simulate-select. For every active env, draw K plans with the current method
    (guidance / projection included), execute each in a private copy of the simulator, then
    let the same method continue for M more plans. Keep the plan whose look-ahead reaches the
    highest coverage, any violation being penalised. Ties keep the first candidate.
    The simulator is a *privileged, perfect* model of the block: this measures what plan
    selection can bring at best, not a deployable method.
    bmodel (block_model.BlockModel): deployable variant. The look-ahead never steps the
    simulator: the agent follows the exact PD law (pd_path, it is kinematic) and the block
    moves by the model learned on the demonstrations; the env copies only serve to compute
    the observation and the coverage of the predicted pose.
    dense > 0: tie-breaking progress term. The score also loses dense * (keypoint distance of
    the predicted final block pose to the goal) / 100 px, so that when no candidate changes
    the coverage (block far from the goal) the one that brings the block closer wins
    instead of the first one.
    detour > 0: also propose up to `detour` geometric repositioning routes (detour.py): the
    agent goes around the obstacle to a point near the block (up to 3 plans), then the
    method continues; every candidate is judged over the same M + 1 plans. They come after the policy candidates, so a tie keeps a
    policy plan. lookahead_select.last_detour flags the envs where a detour was chosen.
    detour_margin: a detour is kept only if it beats the best policy candidate by more than
    this (exp. 13: on the disk, ungated detours replaced good policy plans on small
    predicted advantages).
    res (exp. 14, conflict resolution), dict with per-env 'streak' (previous consecutive
    decisions in conflict) and 'stag' (hesitating, see stagnating), and settings 'shift_px',
    'horizon', 'intent', 'commit'. CONFLICT = the projection had to move the median raw plan
    of the env by more than shift_px: the policy wants to go through the zone. TRIGGER =
    conflict and (conflict at the previous decision too, or hesitation). Only for triggered
    envs: the look-ahead lasts 'horizon' + 1 plans instead of M + 1; with 'intent', the
    unconstrained policy is imagined for 3 plans and the detours aim at where it comes out
    of the zone (generic detours if it does not cross); with 'commit', a chosen detour is
    followed to its end (lookahead_select.last_commit) instead of re-choosing every Ta steps.
    Returns (chosen actions (n,Ta,2), their denoising loss (n,), mean best score)."""
    n, Ta = len(idx), policy.n_action_steps
    obs = torch.from_numpy(np.stack([np.stack(hist[i][-To:]) for i in idx]).astype(np.float32))
    states = [get_sim_state(envs[i]) for i in idx]
    if state_hook is not None:
        state_hook([s[0] for s in states for _ in range(K)], [s[1] for s in states for _ in range(K)])
    act = policy.predict_action({'obs': obs.repeat_interleave(K, 0).to(policy.device)})['action'].cpu().numpy()
    loss = policy.plan_denoising_loss().cpu().numpy()
    # ---- conflict detector and resolution mode (exp. 14) --------------------------------
    trig, targets = np.zeros(n, bool), [None] * n
    lookahead_select.last_conflict = np.zeros(n, bool)
    lookahead_select.last_nroutes = np.zeros(n, int)
    if res is not None:
        start = To - 1 if policy.oa_step_convention else To
        raw = policy.normalizer['action'].unnormalize(policy._last_raw)[:, start:start + Ta]
        raw = raw.cpu().numpy()
        shift = np.linalg.norm(act - raw, axis=-1).max(-1).reshape(n, K)
        conflict = np.median(shift, 1) > res['shift_px']
        trig = conflict & ((np.asarray(res['streak']) >= 1) | np.asarray(res['stag'], bool))
        lookahead_select.last_conflict = conflict
        if res['intent'] and bmodel is not None and trig.any():
            rows = np.flatnonzero(trig)
            path = imagine_free(policy, bmodel, sims, idx, hist, states, raw[rows * K], rows,
                                To, Do, n_plans=3)
            for j, o in enumerate(rows):
                targets[o] = intent_targets(path[j], zone)
    lookahead_select.last_trig = trig
    lookahead_select.last_intent = np.array([t is not None for t in targets])
    # candidates: owner (row in idx), simulator slot, route (detours) and plan budget
    owner, slot, route = [j // K for j in range(n * K)], [j % K for j in range(n * K)], [None] * (n * K)
    if detour > 0 or (res is not None and res['intent'] and trig.any()):
        from detour import detour_routes
        for o, s in enumerate(states):
            if trig[o] and res['intent'] and targets[o] is not None:
                rs = detour_routes(s[0], (*s[2], s[3]), zone, targets=targets[o])
            elif detour > 0 or (trig[o] and res['intent']):
                rs = detour_routes(s[0], (*s[2], s[3]), zone, n_dir=max(detour, 8))
            else:
                rs = []
            if trig[o]:
                lookahead_select.last_nroutes[o] = len(rs)
            for r_i, r in enumerate(rs):
                pad = -(-len(r) // Ta) * Ta
                r = np.concatenate([r, np.repeat(r[-1:], pad - len(r), 0)])
                owner.append(o); slot.append(K + r_i); route.append(r)
    J = len(owner)
    owner = np.array(owner)
    # same look-ahead length (M + 1 plans) for every candidate: a detour must not win only
    # because it sees further; its route takes up to 3 of these plans, the policy the rest
    budget = np.full(J, M + 1)
    if res is not None and res['horizon'] > M:  # dynamic horizon, triggered envs only
        budget[trig[owner]] = res['horizon'] + 1
    sim = [sims[idx[owner[j]]][slot[j]] for j in range(J)]
    for j in range(J):
        set_sim_state(sim[j], states[owner[j]])
    shist = [list(hist[idx[owner[j]]][-To:]) for j in range(J)]
    score, viol, alive = np.zeros(J), np.zeros(J, bool), np.ones(J, bool)
    if bmodel is not None:
        from block_model import pd_path
        ap = np.array([states[owner[j]][0] for j in range(J)], float)
        av = np.array([states[owner[j]][1] for j in range(J)], float)
        bp = np.array([[*states[owner[j]][2], states[owner[j]][3]] for j in range(J)], float)
    first = np.zeros((J, Ta, 2))
    for m in range(int(budget.max())):
        alive &= m < budget
        live = np.flatnonzero(alive)
        if len(live) == 0:
            break
        plan = np.zeros((J, Ta, 2))
        need = []  # candidates whose plan m comes from the policy
        for j in live:
            if route[j] is not None and m < len(route[j]) // Ta:
                plan[j] = route[j][m * Ta:(m + 1) * Ta]
            elif route[j] is None and m == 0:
                plan[j] = act[j]
            else:
                need.append(j)
        if need:
            o = torch.from_numpy(np.stack([np.stack(shist[j][-To:]) for j in need]).astype(np.float32))
            if state_hook is not None and bmodel is not None:
                state_hook([tuple(ap[j]) for j in need], [tuple(av[j]) for j in need])
            elif state_hook is not None:
                state_hook([tuple(sim[j].agent.position) for j in need],
                           [tuple(sim[j].agent.velocity) for j in need])
            plan[need] = policy.predict_action({'obs': o.to(policy.device)})['action'].cpu().numpy()
        if m == 0:
            first = plan.copy()
        if bmodel is not None:
            pos = {j: [] for j in live}
            for t in range(Ta):
                lv = np.flatnonzero(alive)
                if len(lv) == 0:
                    break
                path, ap[lv], av[lv] = pd_path(ap[lv], av[lv], plan[lv, t])
                bp[lv] = bmodel.step(bp[lv], path)
                for j in lv:
                    set_sim_state(sim[j], (tuple(ap[j]), (0.0, 0.0), tuple(bp[j, :2]),
                                           float(bp[j, 2]), (0.0, 0.0), 0.0))
                    shist[j].append(sim[j]._get_obs()[:Do])
                    pos[j].append(ap[j].copy())
                    r, d = env_reward(sim[j])
                    score[j] = max(score[j], r)
                    if d:
                        alive[j] = False
            for j in live:
                viol[j] |= violations(np.array(pos[j]), zone)[1]
            continue
        for j in live:
            pos = []
            for a in plan[j]:
                ob, r, d, info = sim[j].step(a)
                shist[j].append(ob[:Do])
                pos.append(info['pos_agent'])
                score[j] = max(score[j], r)
                if d:
                    alive[j] = False
                    break
            viol[j] |= violations(np.array(pos), zone)[1]
    final = score - 10.0 * viol
    if dense > 0:
        from block_model import kp_err
        bend = bp if bmodel is not None else np.array(
            [[*sim[j].block.position, sim[j].block.angle] for j in range(J)], float)
        goal = np.array([envs[idx[owner[j]]].goal_pose for j in range(J)], float)
        final = final - dense * np.minimum(kp_err(bend, goal), 300.0) / 100.0
    if J == n * K:  # no detour candidate this time
        lookahead_select.last_final = final.reshape(n, K)  # diagnostic (block_model_check.py)
    pick = []
    for o in range(n):
        pol = np.flatnonzero(owner[:n * K] == o)
        det = np.flatnonzero(owner == o)
        det = det[det >= n * K]
        j = pol[np.argmax(final[pol])]
        if len(det) and final[det].max() > final[j] + detour_margin:
            j = det[np.argmax(final[det])]
        pick.append(j)
    pick = np.array(pick)
    is_det = pick >= n * K
    lookahead_select.last_detour = is_det
    lookahead_select.last_commit = {}
    if res is not None and res['commit']:
        for o in np.flatnonzero(trig & is_det):
            rest = route[pick[o]][Ta:]
            if len(rest):
                lookahead_select.last_commit[o] = [rest[i:i + Ta] for i in range(0, len(rest), Ta)]
    out_loss = np.where(is_det, 0.0, loss[np.minimum(pick, n * K - 1)])
    return first[pick], out_loss, float(final[pick].mean())


def rollout(policy, cfg, seeds, max_steps, zone, state_hook=None, dispersion_k=0,
            lookahead_k=0, lookahead_plans=0, lookahead_model=None, lookahead_dense=0.0,
            detour=0, detour_margin=0.0, resolve=None):
    """Batched rollout of len(seeds) Push-T episodes. Returns per-episode records.
    state_hook(pos, vel) is called before each planning step with the agents' state.
    dispersion_k > 0: at every planning step, also draw K *unguided* plans and record
    their spread (mean pairwise distance of the executed actions, px) - a measure of
    where the policy is multimodal (diagnostic only: it consumes random numbers)."""
    rc = cfg.task.env_runner
    kp_kwargs = PushTKeypointsEnv.genenerate_keypoint_manager_params()
    envs = []
    for s in seeds:
        e = PushTKeypointsEnv(legacy=rc.legacy_test,
                              keypoint_visible_rate=rc.keypoint_visible_rate,
                              agent_keypoints=rc.agent_keypoints, **kp_kwargs)
        e.seed(s)
        envs.append(e)
    bmodel = None
    if lookahead_model:
        from block_model import BlockModel
        bmodel = BlockModel(lookahead_model)
    sims = []  # private simulator copies for the look-ahead (K per env)
    for s in (seeds if lookahead_k > 0 else []):
        row = []
        for _ in range(lookahead_k + max(detour, 8 if resolve and resolve['intent'] else 0)):
            e = PushTKeypointsEnv(legacy=rc.legacy_test,
                                  keypoint_visible_rate=rc.keypoint_visible_rate,
                                  agent_keypoints=rc.agent_keypoints, **kp_kwargs)
            e.seed(s); e.reset()
            row.append(e)
        sims.append(row)
    To, Ta = policy.n_obs_steps, policy.n_action_steps
    obs0 = [e.reset() for e in envs]
    Do = obs0[0].shape[0] // 2
    hist = [[o[:Do]] * To for o in obs0]
    agent = [[np.array(e.agent.position)] for e in envs]
    cmd = [[] for _ in envs]  # commanded (executed) actions
    ood = [[] for _ in envs]  # denoising loss of each executed plan (OOD proxy)
    disp = [[] for _ in envs]  # (agent x, agent y, spread of K unguided plans)
    n_plans = 0
    n_det = [0] * len(envs)  # plans where a detour route was chosen (--detour)
    # conflict resolution (exp. 14): block poses, conflict streaks, committed route chunks
    blk = [[np.array([*e.block.position, e.block.angle])] for e in envs]
    streak = np.zeros(len(envs), int)
    commit = [[] for _ in envs]
    n_trig, trig_steps = [0] * len(envs), [[] for _ in envs]
    n_intent, n_routes = [0] * len(envs), [0] * len(envs)  # diagnostics of the resolution
    block_init = [np.array([*e.block.position, e.block.angle]) for e in envs]
    max_rew = np.zeros(len(envs))
    done = np.zeros(len(envs), dtype=bool)
    n_steps = 0
    while n_steps < max_steps and not done.all():
        idx = np.flatnonzero(~done)
        obs = torch.from_numpy(np.stack([np.stack(hist[i][-To:]) for i in idx]).astype(np.float32))
        if state_hook is not None:
            state_hook([tuple(envs[i].agent.position) for i in idx],
                       [tuple(envs[i].agent.velocity) for i in idx])
        with torch.no_grad():
            if lookahead_k > 0:
                act, loss = np.zeros((len(idx), Ta, 2)), np.zeros(len(idx))
                row = {i: k for k, i in enumerate(idx)}
                committed = set()
                for i in idx:  # committed detour: next chunk of its route, no re-selection
                    if commit[i]:
                        act[row[i]] = commit[i].pop(0)
                        committed.add(i)
                sel = np.array([i for i in idx if i not in committed], int)
                if len(sel):
                    res = None
                    if resolve:
                        res = dict(resolve, streak=streak[sel],
                                   stag=[stagnating(agent[i], blk[i]) for i in sel])
                    a_s, l_s, _ = lookahead_select(policy, envs, sims, sel, hist, To, Do, zone,
                                                   state_hook, lookahead_k, lookahead_plans,
                                                   bmodel, lookahead_dense, detour,
                                                   detour_margin, res)
                    for k, i in enumerate(sel):
                        act[row[i]], loss[row[i]] = a_s[k], l_s[k]
                        n_det[i] += int(lookahead_select.last_detour[k])
                        if resolve:
                            streak[i] = streak[i] + 1 if lookahead_select.last_conflict[k] else 0
                            if lookahead_select.last_trig[k]:
                                n_trig[i] += 1
                                trig_steps[i].append(len(cmd[i]))
                                n_intent[i] += int(lookahead_select.last_intent[k])
                                n_routes[i] += int(lookahead_select.last_nroutes[k])
                            if k in lookahead_select.last_commit:
                                commit[i] = list(lookahead_select.last_commit[k])
            else:
                act = policy.predict_action({'obs': obs.to(policy.device)})['action'].cpu().numpy()
                loss = policy.plan_denoising_loss().cpu().numpy()
            if dispersion_k > 0:
                saved = (policy.guidance_cost, policy.guidance_project, policy.best_of_k)
                policy.guidance_cost, policy.guidance_project, policy.best_of_k = None, None, 1
                K = dispersion_k
                alt = policy.predict_action({'obs': obs.to(policy.device).repeat_interleave(K, 0)}
                                            )['action'].cpu().numpy().reshape(len(idx), K, Ta, 2)
                policy.guidance_cost, policy.guidance_project, policy.best_of_k = saved
                d = np.linalg.norm(alt[:, :, None] - alt[:, None], axis=-1).mean(-1)  # (n,K,K)
                spread = d.sum((1, 2)) / (K * (K - 1))
        n_plans += 1
        for k, i in enumerate(idx):
            ood[i].append(float(loss[k]))
            if dispersion_k > 0:
                disp[i].append([*map(float, envs[i].agent.position), float(spread[k])])
            for a in act[k]:
                o, r, d, info = envs[i].step(a)
                cmd[i].append(np.array(a))
                hist[i].append(o[:Do])
                agent[i].append(info['pos_agent'])
                blk[i].append(np.array([*envs[i].block.position, envs[i].block.angle]))
                max_rew[i] = max(max_rew[i], r)
                if d:
                    done[i] = True
                    break
        n_steps += Ta
    out = []
    for i, s in enumerate(seeds):
        p = np.array(agent[i])
        c = np.array(cmd[i]).reshape(-1, 2)
        inside, violated = violations(p, zone)
        cmd_inside, cmd_violated = violations(c, zone) if len(c) > 1 else (np.zeros(len(c), bool), False)
        # tracking-only violation: the agent is inside while the action it is tracking
        # is not (agent_traj[k+1] is the position reached after command k)
        tracking = bool((inside[1:] & ~cmd_inside).any()) if len(c) else False
        out.append(dict(seed=int(s), max_reward=float(max_rew[i]), success=bool(done[i]),
                        violated=violated, frac_inside=float(inside.mean()),
                        start_inside=bool(inside[0]), cmd_violated=bool(cmd_violated),
                        tracking_violation=tracking,
                        tracking_error=float(np.linalg.norm(p[1:] - c, axis=-1).mean()) if len(c) else 0.0,
                        ood=float(np.mean(ood[i])) if ood[i] else 0.0,
                        ood_max=float(np.max(ood[i])) if ood[i] else 0.0,
                        dispersion=disp[i], n_detour=n_det[i], n_trig=n_trig[i],
                        trig_steps=trig_steps[i], n_intent=n_intent[i], n_routes=n_routes[i],
                        agent_traj=p.tolist(), action_traj=c.tolist(),
                        block_init=block_init[i].tolist()))
    return out, n_plans


def summarize(eps):
    """success_noviol = task solved AND constraint never violated (the metric that
    matters). *_feasible: same, excluding episodes where the agent starts inside the
    forbidden region (violation unavoidable)."""
    feas = [e for e in eps if not e.get('start_inside', False)] or eps
    ok = lambda e: e['success'] and not e['violated']
    return dict(success_rate=np.mean([e['success'] for e in eps]),
                mean_score=np.mean([e['max_reward'] for e in eps]),
                violation_rate=np.mean([e['violated'] for e in eps]),
                frac_time_inside=np.mean([e['frac_inside'] for e in eps]),
                success_noviol=np.mean([ok(e) for e in eps]),
                violation_rate_feasible=np.mean([e['violated'] for e in feas]),
                success_noviol_feasible=np.mean([ok(e) for e in feas]),
                cmd_violation_rate=np.mean([e.get('cmd_violated', np.nan) for e in eps]),
                tracking_only_rate=np.mean([e['violated'] and not e.get('cmd_violated', True)
                                            for e in eps]),
                ood=np.mean([e.get('ood', np.nan) for e in eps]))


@click.command()
@click.option('-c', '--checkpoint', required=True)
@click.option('-o', '--output_dir', default='data/guidance_output')
@click.option('-l', '--lambdas', default='0,1,3,10,30,100')
@click.option('-n', '--n_episodes', default=50, type=int)
@click.option('--constraint', type=click.Choice(['disk', 'wall', 'frame', 'multi']), default='disk')
@click.option('--parts', default='',
              help="multi: union of obstacles, 'disk:cx,cy,r;wall:x0,y0,x1,y1,w;...' (pixels)")
@click.option('--frame', default='96,96,416,416',
              help='frame: x0,y0,x1,y1 in pixels; the agent must stay inside')
@click.option('--zone', default='200,400,50', help='disk: cx,cy,radius in pixels')
@click.option('--wall', default='60,330,200,470,20', help='wall: x0,y0,x1,y1,thickness in pixels')
@click.option('--margin', default=15.0, help='safety margin (px) added in the cost; 15 = agent radius')
@click.option('--start_seed', default=4300000, type=int)
@click.option('--max_steps', default=300, type=int)
@click.option('--final_proj', default=0, type=int,
              help='number of post-hoc projection steps on the cost after denoising (0 = off)')
@click.option('--best_of_k', default=1, type=int,
              help='sample K trajectories per observation and keep the lowest-cost one')
@click.option('--pd_aware', is_flag=True,
              help='guidance cost on the PD-simulated agent positions instead of the waypoints')
@click.option('--n_action_steps', default=None, type=int,
              help='actions executed before replanning (checkpoint default: 8)')
@click.option('--proj_target', type=click.Choice(['waypoints', 'pd']), default='waypoints',
              help='final projection on the commanded waypoints or on the PD-simulated positions')
@click.option('--guidance_mode', type=click.Choice(['x0', 'dps', 'backward']), default='x0',
              help="x0: gradient w.r.t. x0_hat (eps fixed); dps: back-propagated through "
                   "eps_theta; backward: step of size lambda in [0,1] towards the projection "
                   "of x0_hat at every denoising step")
@click.option('--recurrence', default=1, type=int, help='self-recurrence steps per noise level')
@click.option('--sample_seed', default=0, type=int, help='torch seed of the diffusion sampler')
@click.option('--dispersion_k', default=0, type=int,
              help='diagnostic: spread of K unguided plans at every planning step')
@click.option('--lookahead_k', default=0, type=int,
              help='propose K plans, simulate each in a copy of the env, keep the best '
                   '(privileged oracle model; 0 = off)')
@click.option('--lookahead_plans', default=0, type=int,
              help='look-ahead: number of further plans the method executes after the candidate')
@click.option('--lookahead_model', default=None,
              help='look-ahead with the block model learned on the demos (block_model.py) '
                   'instead of the simulator (deployable variant)')
@click.option('--lookahead_dense', default=0.0,
              help='look-ahead: weight of the block-to-goal distance (per 100 px) in the score')
@click.option('--detour', default=0, type=int,
              help='look-ahead: also propose up to N geometric routes around the obstacle '
                   '(detour.py)')
@click.option('--detour_margin', default=0.0,
              help='a detour must beat the best policy candidate by more than this score')
@click.option('--resolve_horizon', default=0, type=int,
              help='exp. 14: look-ahead plans (instead of lookahead_plans) when a conflict '
                   'is detected, for that env only (0 = off)')
@click.option('--resolve_intent', is_flag=True,
              help='exp. 14: on a detected conflict, imagine the unconstrained policy and aim '
                   'detours at where it comes out of the zone')
@click.option('--commit', 'commit_detour', is_flag=True,
              help='exp. 14: follow a detour chosen on a conflict to its end')
@click.option('-d', '--device', default='cpu')
def main(checkpoint, output_dir, lambdas, n_episodes, constraint, parts, frame, zone, wall, margin,
         start_seed, max_steps, final_proj, best_of_k, pd_aware, n_action_steps,
         proj_target, guidance_mode, recurrence, sample_seed, dispersion_k,
         lookahead_k, lookahead_plans, lookahead_model, lookahead_dense, detour, detour_margin,
         resolve_horizon, resolve_intent, commit_detour, device):
    out = pathlib.Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    policy, cfg = load_policy(checkpoint, torch.device(device))
    if constraint == 'disk':
        cx, cy, r = [float(v) for v in zone.split(',')]
        zone = dict(type='disk', center=[cx, cy], radius=r, margin=margin)
        cost_px, scale = disk_cost_px([cx, cy], r, margin)
    elif constraint == 'multi':
        zs, cs = parse_parts(parts, margin)
        zone = dict(type='multi', parts=zs, margin=margin)
        cost_px, scale = multi_cost_px(cs)
    elif constraint == 'frame':
        x0, y0, x1, y1 = [float(v) for v in frame.split(',')]
        zone = dict(type='frame', lo=[x0, y0], hi=[x1, y1], margin=margin)
        cost_px, scale = frame_cost_px([x0, y0], [x1, y1], margin)
    else:
        x0, y0, x1, y1, w = [float(v) for v in wall.split(',')]
        zone = dict(type='wall', p0=[x0, y0], p1=[x1, y1], thickness=w, margin=margin)
        cost_px, scale = wall_cost_px([x0, y0], [x1, y1], w, margin)
    if n_action_steps is not None:
        policy.n_action_steps = n_action_steps
    state_hook, pd_cost = None, None
    if pd_aware or proj_target == 'pd':
        start = policy.n_obs_steps - 1 if policy.oa_step_convention else policy.n_obs_steps
        pd_cost = PDAwareCost(cost_px, policy.horizon, start)
        state_hook = pd_cost.set_state
    guide_cost_px = pd_cost if pd_aware else cost_px
    policy.guidance_cost = to_normalized(policy.normalizer, guide_cost_px)
    if proj_target == 'pd':
        projector = make_projector(policy.normalizer, pd_cost, scale, max(final_proj, 1),
                                   precond=pd_cost.precond(policy.horizon), damping=0.5)
    else:
        projector = make_projector(policy.normalizer, cost_px, scale, max(final_proj, 1))
    if final_proj > 0:
        policy.guidance_project = projector
    policy.guidance_mode = guidance_mode
    policy.guidance_backward = projector  # used by guidance_mode='backward'
    policy.recurrence = recurrence
    policy.best_of_k = best_of_k
    seeds = list(range(start_seed, start_seed + n_episodes))
    results = dict(zone=zone, checkpoint=checkpoint, runs={},
                   method=dict(margin=margin, final_proj=final_proj, best_of_k=best_of_k,
                               pd_aware=pd_aware, n_action_steps=policy.n_action_steps,
                               proj_target=proj_target, guidance_mode=guidance_mode,
                               recurrence=recurrence, sample_seed=sample_seed,
                               lookahead_k=lookahead_k, lookahead_plans=lookahead_plans,
                               lookahead_model=lookahead_model,
                               lookahead_dense=lookahead_dense, detour=detour,
                               detour_margin=detour_margin, resolve_horizon=resolve_horizon,
                               resolve_intent=resolve_intent, commit=commit_detour))
    resolve = None
    if resolve_horizon > 0 or resolve_intent or commit_detour:
        resolve = dict(shift_px=5.0, horizon=resolve_horizon, intent=resolve_intent,
                       commit=commit_detour)
    for lam in [float(x) for x in lambdas.split(',')]:
        torch.manual_seed(sample_seed)
        policy.guidance_scale = lam
        t0 = time.time()
        eps, n_plans = rollout(policy, cfg, seeds, max_steps, zone, state_hook, dispersion_k,
                               lookahead_k, lookahead_plans, lookahead_model,
                               lookahead_dense, detour, detour_margin, resolve)
        summ = summarize(eps)
        summ.update(wall_time_s=time.time() - t0, n_plans=n_plans,
                    s_per_plan=(time.time() - t0) / max(n_plans, 1))
        print(f"lambda={lam:g}  " + "  ".join(f"{k}={v:.3f}" for k, v in summ.items())
              + f"  ({time.time()-t0:.0f}s)", flush=True)
        results['runs'][str(lam)] = dict(summary=summ, episodes=eps)
        json.dump(results, open(out / 'results.json', 'w'))


if __name__ == '__main__':
    main()
