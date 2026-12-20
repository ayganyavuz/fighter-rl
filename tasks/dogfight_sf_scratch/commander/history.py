"""Three 1 Hz observation frames. Only the token origin moves with the current team."""
from collections import Counter, deque

import numpy as np

from ..observation import _clean, _log_distance, _slog, ned_to_body, read_state, relative_ned, specific_energy

DIMS = (52, 48, 24)  # token, BR, BB


class CommanderHistory:
    def __init__(self, followers):
        self.followers = followers
        self.frames = deque(maxlen=7)

    def observe(self, env, own, opp, navigating, age, size):
        ids = list(own) + [None] * (size - len(own)) + list(opp)
        st = {i: read_state(env.fdms[a]) for i, a in enumerate(ids) if a in env._alive}
        live = [i for i in st if i < size]
        mask = np.zeros(2 * size, np.float32)
        mask[list(st)] = 1
        tok = np.zeros((2 * size, 22))
        br = np.zeros((size, size + 1, 16))
        bb = np.zeros((size, size, 8))
        if not live:
            return *(np.zeros((*a.shape[:-1], d), np.float32) for a,d in zip((tok, br, bb), DIMS)), mask[:size], mask[size:]

        body = {i: ned_to_body(x["phi"], x["theta"], x["psi"]) for i, x in st.items()}
        targets = {i: env._targets.get(ids[i]) for i in live if not navigating.get(ids[i])}
        count = Counter(targets.values())
        damage = Counter()
        for (_, victim), amount in env._kill_ctr.items():
            damage[victim] += amount
        for i, x in st.items():
            a = ids[i]
            nav = i < size and navigating.get(a, False)
            cmd = self.followers[a].command if nav else np.zeros(5)
            tok[i] = [
                i < size, x["lat"], x["lon"], (x["alt"] - 15000) / 15000, x["alt"],
                np.sin(x["psi"]), np.cos(x["psi"]), x["theta"] * 2 / np.pi,
                np.sin(x["phi"]), np.cos(x["phi"]), (x["vc_kts"] - 400) / 400,
                x["hdot"] / 1000, x["nz"] / 12, (specific_energy(x) - 22000) / 21000,
                nav, *cmd, age.get(a, 0) / 90 if i < size else 0,
                damage[a] / env.tracking_steps_to_win,
            ]
        unit = {i: v / n if (n := np.linalg.norm(v)) > 1e-6 else np.zeros(3)
                for i, v in ((j, x["v_ned"]) for j, x in st.items())}
        for i in live:
            a, x = ids[i], st[i]
            for j, y in st.items():
                if i == j:
                    continue
                b = ids[j]
                delta = relative_ned(x, y)
                d = np.linalg.norm(delta)
                los = delta / d if d > 1e-6 else np.zeros(3)
                local = body[i] @ los
                dist = ((d - 75000) / 75000, _log_distance(d))
                rel = ((x["v_ned"] - y["v_ned"]) @ los / 2200, _slog(-delta[2], 500, 10000))
                direction = (unit[i] @ unit[j], *local)
                if j < size:
                    bb[i, j] = (*dist, *rel, *direction)
                else:
                    ata = np.arccos(np.clip([local[0], -body[j][0] @ los], -1, 1))
                    fine = np.tanh(ata / np.radians(8))
                    br[i, j-size] = (*dist, ata[0]/np.pi, fine[0], ata[1]/np.pi, fine[1], *rel,
                                     targets.get(i) == b, count[b]/10, env._kill_ctr.get((a,b), 0)/5,
                                     env._kill_ctr.get((b,a), 0)/5, *direction)

        self.frames.append((tok, br, bb))
        frames = [self.frames[max(0, len(self.frames)-1-lag)] for lag in (6, 3, 0)]
        centre = dict(zip(("lat", "lon", "alt"), tok[live][:, [1, 2, 4]].mean(0)))
        tokens = []
        for frame, _, _ in frames:
            t = frame.copy()
            for i in st:
                t[i, 1:3] = relative_ned(centre, {"lat": t[i,1], "lon": t[i,2], "alt": t[i,4]})[:2] / 1e5
                t[i, 4] = (t[i, 4] - centre["alt"]) / 15000
            t[mask == 0] = 0
            tokens.append(t if frame is tok and len(tokens) == 2 else t[:, [*range(1, 15), 21]])
        blocks = [tokens, [f[1] for f in frames], [f[2] for f in frames]]
        return (*(_clean(np.concatenate(b, -1)).astype(np.float32) for b in blocks), mask[:size], mask[size:])
