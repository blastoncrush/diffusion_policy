"""
Detour candidates for the look-ahead selection (experiment 12, rapport.md section 7.3).

Diagnosis (exp. 11): on the long barrier, 77 % of the failures never take the agent to the
other side. The policy never proposes going around the barrier, so choosing among its plans
cannot help, however many are drawn. Here the candidate set is enlarged with GEOMETRIC
repositioning moves: the agent travels along a constraint-free route to a point around the
block, then the policy takes over (inside the look-ahead) and the usual score decides whether
the move is worth it. Only the agent's kinematics and the constraint geometry are used, both
known at deployment; nothing about the block is assumed beyond its current pose.

detour_routes(p, bpose, zone, n_dir) -> list of (L, 2) action sequences (PD targets),
L <= max_steps, spaced speed px apart.
"""
import numpy as np

CENTER = np.array([0.0, 45.0])  # approximate centroid of the T in the block frame (px)
BLOCK_R = 75.0 + 15.0           # the T fits in a 75 px disc around CENTER, + agent radius


def _rot(th):
    c, s = np.cos(th), np.sin(th)
    return np.array([[c, -s], [s, c]])


def _clear(a, b, zone, c, block=None):
    """Is the segment a->b at distance >= c from the forbidden region, inside the field and
    (block = centre) outside the disc that holds the block (no unintended push en route)?"""
    k = max(int(np.linalg.norm(b - a) / 4.0), 1)
    q = a + np.linspace(0, 1, k + 1)[:, None] * (b - a)
    if ((q < 20) | (q > 492)).any():
        return False
    if block is not None and (np.linalg.norm(q - block, axis=1) < BLOCK_R).any():
        return False
    if zone['type'] == 'multi':
        return all(_clear(a, b, z, c) for z in zone['parts'])
    t = zone['type']
    if t == 'disk':
        return bool((np.linalg.norm(q - np.array(zone['center']), axis=1) >= zone['radius'] + c).all())
    if t == 'frame':
        lo, hi = np.array(zone['lo']) + c, np.array(zone['hi']) - c
        return bool(((q >= lo) & (q <= hi)).all())
    p0, p1 = np.array(zone['p0'], float), np.array(zone['p1'], float)
    d = p1 - p0
    s = np.clip(((q - p0) @ d) / (d @ d), 0, 1)
    return bool((np.linalg.norm(q - (p0 + s[:, None] * d), axis=1) >= zone['thickness'] / 2 + c).all())


def _vias(zone, c):
    """Intermediate points that go around the obstacle."""
    t = zone['type']
    if t == 'multi':
        return [v for z in zone['parts'] for v in _vias(z, c)]
    if t == 'disk':
        o, r = np.array(zone['center'], float), zone['radius'] + c + 5
        return [o + r * np.array([np.cos(a), np.sin(a)]) for a in np.linspace(0, 2 * np.pi, 8, endpoint=False)]
    if t == 'frame':
        return []  # convex: straight lines inside the frame
    p0, p1 = np.array(zone['p0'], float), np.array(zone['p1'], float)
    u = (p1 - p0) / np.linalg.norm(p1 - p0); n = np.array([-u[1], u[0]])
    w = zone['thickness'] / 2 + c + 5
    return [p0 - u * w + n * w, p0 - u * w - n * w, p1 + u * w + n * w, p1 + u * w - n * w]


def _escape(p, zone, c):
    """Nearest point at clearance c + 2 from the forbidden region (p itself if already clear).
    Agents pressed against the constraint (the typical failure) start inside the band."""
    t = zone['type']
    if t == 'multi':  # push out of every part (twice: escaping one may enter another band)
        for _ in range(2):
            for z in zone['parts']:
                p = _escape(p, z, c)
        return p
    if t == 'disk':
        o = np.array(zone['center'], float); d = np.linalg.norm(p - o)
        R = zone['radius'] + c + 2
        return p if d >= R else o + (p - o) / max(d, 1e-6) * R
    if t == 'frame':
        return np.clip(p, np.array(zone['lo']) + c + 2, np.array(zone['hi']) - c - 2)
    p0, p1 = np.array(zone['p0'], float), np.array(zone['p1'], float)
    d = p1 - p0
    q = p0 + np.clip(((p - p0) @ d) / (d @ d), 0, 1) * d
    dist, R = np.linalg.norm(p - q), zone['thickness'] / 2 + c + 2
    return p if dist >= R else q + (p - q) / max(dist, 1e-6) * R


def _graph(zone, c, ctr):
    """Visibility graph between the via points (around every obstacle part and the block):
    list of points and their pairwise clear-segment lengths (inf if blocked)."""
    V = [v for v in _vias(zone, c) + [ctr + (BLOCK_R + 15) * np.array([np.cos(a), np.sin(a)])
                                      for a in np.linspace(0, 2 * np.pi, 8, endpoint=False)]
         if _clear(v, v, zone, c, ctr)]
    W = np.full((len(V), len(V)), np.inf)
    for i in range(len(V)):
        for j in range(i + 1, len(V)):
            if _clear(V[i], V[j], zone, c, ctr):
                W[i, j] = W[j, i] = np.linalg.norm(V[i] - V[j])
    return V, W


def _path(p, t, zone, c, ctr, graph):
    """Shortest clear polyline p -> t through the visibility graph (Dijkstra), or None."""
    if _clear(p, t, zone, c, ctr):
        return [p, t]
    V, W = graph
    n = len(V)
    if n == 0:
        return None
    ds = np.array([np.linalg.norm(v - p) if _clear(p, v, zone, c, ctr) else np.inf for v in V])
    dt = np.array([np.linalg.norm(t - v) if _clear(v, t, zone, c, ctr) else np.inf for v in V])
    dist, prev, done = ds.copy(), np.full(n, -1), np.zeros(n, bool)
    for _ in range(n):
        i = int(np.argmin(np.where(done, np.inf, dist)))
        if not np.isfinite(dist[i]):
            break
        done[i] = True
        alt = dist[i] + W[i]
        better = (alt < dist) & ~done
        dist[better], prev[better] = alt[better], i
    end = int(np.argmin(dist + dt))
    if not np.isfinite(dist[end] + dt[end]):
        return None
    chain = [end]
    while prev[chain[-1]] >= 0:
        chain.append(prev[chain[-1]])
    return [p] + [V[i] for i in reversed(chain)] + [t]


def _resample(poly, speed):
    seg = [np.linalg.norm(b - a) for a, b in zip(poly[:-1], poly[1:])]
    total = sum(seg)
    s = np.arange(speed, total + speed, speed).clip(max=total)
    out, acc, i = [], 0.0, 0
    for x in s:
        while i < len(seg) - 1 and x > acc + seg[i]:
            acc += seg[i]; i += 1
        f = 0.0 if seg[i] == 0 else (x - acc) / seg[i]
        out.append(poly[i] + f * (poly[i + 1] - poly[i]))
    return np.array(out)


def detour_routes(p, bpose, zone, n_dir=8, radius=BLOCK_R + 5, speed=20.0, max_steps=24,
                  min_len=60.0, targets=None):
    """Repositioning routes from the agent position p to n_dir points around the block, or
    to the given `targets` (exp. 14: where the unconstrained policy, imagined, would go).
    Targets are first pushed out of the constraint's clearance band and out of the disc that
    holds the block (the policy finishes the approach). Routes shorter than min_len are
    dropped (the policy already proposes local moves)."""
    p = np.asarray(p, float)
    c = zone.get('margin', 15.0) + 10.0
    ctr = np.asarray(bpose[:2], float) + _rot(bpose[2]) @ CENTER
    start = [p]
    q = _escape(p, zone, c)
    if np.linalg.norm(q - p) > 0:  # pressed against the constraint: back away from it first
        start.append(q)
    d = np.linalg.norm(start[-1] - ctr)
    if d < BLOCK_R + 1:  # in contact: back away from the block, radially if possible,
        # else in the nearest direction that stays clear of the constraint (an agent wedged
        # between the block and a barrier cannot back away radially: exp. 14)
        base = np.arctan2(*(start[-1] - ctr)[::-1])
        angs = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        angs = angs[np.argsort(np.abs((angs - base + np.pi) % (2 * np.pi) - np.pi))]
        for a in angs:
            q = ctr + (BLOCK_R + 2) * np.array([np.cos(a), np.sin(a)])
            if _clear(start[-1], q, zone, c):
                start.append(q)
                break
        else:
            return []
    routes, graph = [], _graph(zone, c, ctr)
    if targets is None:
        targets = [ctr + radius * np.array([np.cos(a), np.sin(a)])
                   for a in np.linspace(0, 2 * np.pi, n_dir, endpoint=False) + bpose[2]]
    else:
        tg = []
        for t in targets:
            t = _escape(np.asarray(t, float), zone, c)
            d = np.linalg.norm(t - ctr)
            if d < BLOCK_R + 2:
                t = ctr + (t - ctr) / max(d, 1e-6) * (BLOCK_R + 2)
            tg.append(t)
        targets = tg
    for t in targets:
        poly = _path(start[-1], t, zone, c, ctr, graph)
        if poly is not None:
            poly = start[:-1] + poly
        if poly is None:
            continue
        L = sum(np.linalg.norm(b - a_) for a_, b in zip(poly[:-1], poly[1:]))
        if L < min_len:
            continue
        r = _resample([np.asarray(x, float) for x in poly], speed)[:max_steps]
        routes.append(r)
    return routes
