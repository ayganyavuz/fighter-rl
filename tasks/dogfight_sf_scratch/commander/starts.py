"""Commander match starts (formation_style "commander"; reports/COMMANDER_OBS_DECISIONS.md, "Başlangıç formasyonları").
Positions are (north, east) ft, formation slots (forward, right) ft."""
from itertools import combinations_with_replacement

import numpy as np

KINDS = ("formation", "pairs", "energy", "pincer")
KIND_P = (.50, .10, .25, .15)
GEOMETRIES = ("random", "offensive", "neutral", "defensive", "pincer")
GEOMETRY_P = {"formation": (.15, .20, .40, .25, 0), "energy": (.10, .20, .30, .20, .20)}
DISTANCE = {  # normal range, far range, far share
    "neutral": ((10000, 40000), (40000, 80000), .3), "offensive": ((7000, 20000), (20000, 40000), .1),
    "defensive": ((7000, 20000), (20000, 40000), .1), "pincer": ((10000, 25000), (25000, 45000), .1),
    "random": (None, (25000, 45000), .1), "pairs": (None, (30000, 50000), .1)}
FLIGHT_COUNT_P = {  # share of 1, 2, ... flights per team size
    1: (100,), 2: (78, 22), 3: (58, 33, 9), 4: (43, 40, 13, 4), 5: (32, 41, 18, 6, 3), 6: (27, 36, 23, 7, 5, 2),
    7: (0, 43, 29, 14, 7, 5, 2), 8: (0, 38, 29, 19, 7, 5, 2), 9: (0, 27, 36, 19, 9, 6, 3), 10: (0, 22, 36, 19, 11, 7, 5)}
FLIGHT_TYPES = {1: ("wall",), 2: ("wall", "echelon"), 3: ("wall", "v", "echelon"), 4: ("wall", "box", "offset", "echelon"),
                5: ("wall", "v", "3+2", "diamond", "echelon"), 6: ("wall", "v", "box", "offset", "triangle", "echelon")}
MIN_SEP_FT, MIN_HULL_GAP_FT = 1500, 2000
_A = np.linspace(0, 2 * np.pi, 180, endpoint=False)
DIRECTIONS = np.stack([np.cos(_A), np.sin(_A)])
U = np.random.uniform


def pick(options, p=None):
    return options[np.random.choice(len(options), p=None if p is None else np.asarray(p, float) / np.sum(p))]


def rotate(slots, deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.asarray(slots, float) @ np.array([[c, s], [-s, c]])


def rows(sizes, depth, side, shift=0.0):
    return np.array([(-r * depth, (i - (n - 1) / 2 + r * shift) * side) for r, n in enumerate(sizes) for i in range(n)], float)


def vee(n, depth, side, middle):
    """Middle aircraft / pair (`middle` apart) at the origin, every further step `side` out and `depth` ahead."""
    k = np.arange(n) - (n - 1) / 2
    step = np.floor(np.abs(k))
    return np.stack([step * depth, np.sign(k) * (step * side + (0 if n % 2 else middle / 2))], 1)


def flight_slots(n, kind):
    side, depth, flip = U(2000, 6000), U(3000, 9000), pick((-1, 1))
    if kind == "wall":
        return rows([n], depth, side)
    if kind == "echelon":
        return np.arange(n)[:, None] * np.array([-depth, flip * side])
    if kind == "v":
        return vee(n, flip * depth, side, side)
    if kind == "diamond":
        return np.array([(1, 0), (0, -1), (0, 0), (0, 1), (-1, 0)]) * (depth, side)
    if kind == "box":
        return rows([2, 2] if n == 4 else pick(([3, 3], [2, 2, 2])), depth, side)
    if kind == "offset":
        return rows([n // 2] * 2, depth, side, flip / 2)
    return rows({"3+2": [3, 2], "triangle": [1, 2, 3]}[kind][::flip], depth, side)


def flight_sizes(n, min_flights=1):
    p = np.array(FLIGHT_COUNT_P[n], float)
    p[:min_flights - 1] = 0
    k = pick(range(1, len(p) + 1), p)
    splits = [s for s in combinations_with_replacement(range(1, 7), k) if sum(s) == n]
    return np.random.permutation(pick(splits, [np.exp(-0.4 * np.std(s)) for s in splits]))


def flight_centres(k, kind):
    gap = U(8000, 30000)
    if kind == "random":
        radius = 15000 * np.sqrt(k / 2)
        while True:
            r, a = radius * np.sqrt(U(size=k)), U(0, 2 * np.pi, k)
            c = np.stack([r * np.cos(a), r * np.sin(a)], 1)
            near = (np.linalg.norm(c[:, None] - c[None], axis=-1) + np.eye(k) * 1e9).min(1)
            if near.min() >= 8000 and near.max() <= 30000:
                return c
            radius *= 1.002
    if kind == "box":
        return rows([2, 2] if k == 4 else pick(([3, 3], [2, 2, 2])), gap, gap)
    if kind in ("v", "inverted v") or kind.startswith("echelon"):
        angle = np.radians(U(30, 60))
        depth, side = gap * np.cos(angle), gap * np.sin(angle)
        if kind.startswith("echelon"):
            return np.arange(k)[:, None] * np.array([-depth, side if kind == "echelon right" else -side])
        return vee(k, depth if kind == "v" else -depth, side, gap)
    if kind == "trail":
        return rows([1] * k, gap, 0)
    c = rows([k], 0, gap)
    if kind == "staggered":
        c[:, 0] -= U(0, 20000, k)
    return c


def hulls_apart(flights):
    """Convex hulls of every two flights at least MIN_HULL_GAP_FT apart (support functions, 2 deg steps)."""
    span = [(f @ DIRECTIONS) for f in flights]
    return all((a.min(0) - b.max(0)).max() >= MIN_HULL_GAP_FT for i, a in enumerate(span) for b in span[:i])


def min_gap(pos):
    return (np.linalg.norm(pos[:, None] - pos[None], axis=-1) + np.eye(len(pos)) * 1e9).min()


def team_slots(n):
    while True:  # sizes, types and layout are drawn once, their spacing until the flights are apart
        sizes = flight_sizes(n)
        k = len(sizes)
        types = [pick(FLIGHT_TYPES[m]) for m in sizes]
        layout = pick(["abreast", "trail", "staggered", "echelon left", "echelon right", "random"]
                      + ["v", "inverted v"] * (k >= 3) + ["box"] * (k in (4, 6)))
        for _ in range(200):
            centres = flight_centres(k, layout) if k > 1 else np.zeros((1, 2))
            flights = [(s := flight_slots(m, t)) - s.mean(0) + c for m, t, c in zip(sizes, types, centres)]
            slots = np.concatenate(flights)
            if hulls_apart(flights) and min_gap(slots) >= MIN_SEP_FT:
                return slots - slots.mean(0)


def random_box(env):
    from tasks.dogfight_sf_scratch.team_dogfight import FT_PER_DEG

    return 0.1 * FT_PER_DEG * np.sqrt(env._size_factor()) * np.array([1, np.cos(np.radians(37.619))])


def state(pos, yaw, scale_alt, scale_vc):
    n = len(pos)
    return [pos, np.broadcast_to(yaw, n), np.broadcast_to(scale_alt, n), np.broadcast_to(scale_vc, n)]


def formation_state(pos, yaw, level):
    """One heading / altitude / speed draw for the whole group, a small one per aircraft."""
    n, g = len(pos), (1, 1) if level else U(.75, 1.25, 2)
    return state(pos, yaw + U(-3, 3, n), g[0] * U(.97, 1.03, n), g[1] * U(.97, 1.03, n))


def loose_state(pos, yaw):
    n = len(pos)
    return state(pos, yaw + U(-20, 20, n), U(.75, 1.25, n), U(.75, 1.25, n))


def formations(env, geometry, dist, level):
    yaw = np.array([0, 180 if geometry == "neutral" else 0]) + U(-20, 20, 2)
    blue, red = (rotate(team_slots(n), y) for n, y in zip((env.n_blue, env.n_red), yaw))
    axis = np.array(env._start_offset(geometry, 1.0))  # unit vector, blue centre -> red centre
    red = red + axis * (dist + (blue @ axis).max() - (red @ axis).min())
    return [formation_state(p, y, level) for p, y in zip((blue, red), yaw)]


def scattered(env, dist):
    """Every aircraft on its own; far: the teams pushed apart until the closest blue-red pair is `dist` away."""
    box = random_box(env)
    while True:
        blue, red = U(-box, box, (env.n_blue, 2)), U(-box, box, (env.n_red, 2))
        if dist:
            gap = (red[None] - blue[:, None]).reshape(-1, 2)
            if np.linalg.norm(gap, axis=1).min() > dist:
                continue
            axis = rotate([[1, 0]], U(0, 360))[0]
            b, c = gap @ axis, (gap ** 2).sum(1) - dist ** 2
            ok = b ** 2 >= c
            red = red + axis * (np.sqrt(b[ok] ** 2 - c[ok]) - b[ok]).max()
        if min_gap(np.concatenate([blue, red])) >= MIN_SEP_FT:
            return [loose_state(p, U(0, 360, len(p))) for p in (blue, red)]


def pincer(env, dist_range, level):
    """One flight in the middle, 2 or 3 enemy flights around its tail; everybody else scattered."""
    sizes = (env.n_blue, env.n_red)
    mid = pick([t for t in (0, 1) if sizes[1 - t] >= 2])
    k = 2 if sizes[1 - mid] == 2 else pick((2, 3))
    layout = "two" if k == 2 else pick(("spread", "2+1"))
    box = random_box(env)
    while True:
        chosen = np.random.permutation(flight_sizes(sizes[mid]))[:1], np.random.permutation(flight_sizes(sizes[1 - mid], k))[:k]
        yaw = U(0, 360)
        tail = yaw + 180 + np.array(env._pincer_angles(layout))
        centres = np.stack([np.cos(np.radians(tail)), np.sin(np.radians(tail))], 1) * U(*dist_range, (k, 1))
        teams = []
        for m, at, heading in ((chosen[0], np.zeros((1, 2)), [yaw]), (chosen[1], centres, tail + 180)):
            heading = np.asarray(heading) + U(-20, 20, len(m))
            flights = []
            for n, c, h in zip(m, at, heading):
                s = flight_slots(n, pick(FLIGHT_TYPES[n]))
                flights.append(formation_state(rotate(s - s.mean(0), h) + c, h, level))
            teams.append(flights)
        if not hulls_apart([f[0] for f in teams[1]]):
            continue
        out = []
        for flights, n in zip(teams, (sizes[mid], sizes[1 - mid])):
            rest = n - sum(len(f[0]) for f in flights)
            parts = flights + ([loose_state(U(-box, box, (rest, 2)), U(0, 360, rest))] if rest else [])
            out.append([np.concatenate(x) for x in zip(*parts)])
        if min_gap(np.concatenate([t[0] for t in out])) >= MIN_SEP_FT:
            return out[::-1] if mid else out


def pairs(env, far):
    """TeamDogfightEnv's mixed pairings with the commander's shares and distances."""
    env.TEAM_MIXED_WEIGHTS = (.25,) * 4
    if far:
        env.TAIL_DIST_FT = env.PAIR_NEUTRAL_DIST_FT = env.PAIR_RANDOM_DIST_FT = far
    else:
        for name in ("TAIL_DIST_FT", "PAIR_NEUTRAL_DIST_FT", "PAIR_RANDOM_DIST_FT"):
            env.__dict__.pop(name, None)
    return env._pair_ics()


def commander_starts(env):
    from tasks.dogfight_sf_scratch.team_dogfight import FT_PER_DEG

    duel = env.n_blue == env.n_red == 1
    kind = pick(KINDS, KIND_P[:3] + (0 if duel else KIND_P[3],))
    geometry = kind
    if kind in GEOMETRY_P:
        geometry = pick(GEOMETRIES, GEOMETRY_P[kind][:4] + (0 if duel else GEOMETRY_P[kind][4],))
    normal, far, far_share = DISTANCE[geometry]
    is_far = np.random.random() < far_share
    level = kind == "energy"
    env._active_ic_kind, env._active_ic_mode = kind, geometry
    alt, vc = U(10000, 20000), U(350, 450)
    while True:  # until every aircraft's nearest enemy is in bounds
        if geometry == "pairs":
            ics = pairs(env, far if is_far else None)
            for ic in ics.values():
                ic.update(alt=max(4000, ic["alt"] * U(.75, 1.25)), vc=ic["vc"] * U(.75, 1.25), yaw=ic["yaw"] + U(-20, 20))
        else:
            if geometry == "random":
                teams = scattered(env, U(*far) if is_far else None)
            elif geometry == "pincer":
                teams = pincer(env, far if is_far else normal, level)
            else:
                teams = formations(env, geometry, U(*(far if is_far else normal)), level)
            pos, yaw, k_alt, k_vc = (np.concatenate(x) for x in zip(*teams))
            turn = U(0, 360)  # the whole scene: fixed NED observations must not tie a side to a compass direction
            pos, yaw = rotate(pos, turn), yaw + turn
            ics = {a: {"alt": max(4000.0, alt * k_alt[i]), "vc": vc * k_vc[i], "pitch": 0.0, "roll": 0.0, "yaw": float(yaw[i] % 360),
                       "lat": 37.619 + pos[i, 0] / FT_PER_DEG,
                       "long": -122.3749 + pos[i, 1] / (FT_PER_DEG * np.cos(np.radians(37.619)))}
                   for i, a in enumerate(env.sim_agents)}
        if env._max_nearest_enemy(ics) <= env.out_of_bounds_ft - env.START_ENEMY_MARGIN_FT:
            break
    if level:
        env._add_energy_advantage(ics)
    return ics
