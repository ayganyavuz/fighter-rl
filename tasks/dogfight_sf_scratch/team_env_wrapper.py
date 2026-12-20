"""Multi-agent gymnasium view of TeamDogfightEnv for Sample Factory (Exp 22, TEAM_TRAINING_DESIGN.md).

Sample Factory needs a fixed agent count per env, so the wrapper always exposes MAX_BLUE = 3 slots and draws
a scenario (n_blue, n_red) per episode from `scenarios`. The Sample Factory multi-agent rules (section 7 of
the design, checked with a toy env):

- a slot whose aircraft is gone reports `info["is_active"] = False`; Sample Factory then gives its steps
  policy_id -1 and the learner masks them. The death step itself (terminated, -300) is a normal sample;
- the env resets itself when the episode ends (multi-agent envs are not auto-reset by Sample Factory);
  at that step every slot reports is_active True again (the new episode);
- an empty slot (2-blue scenarios) must be active at reset (an agent inactive from the start stalls
  async mode): it ends on the first step (terminated, reward 0, zero observation), then is inactive.
  One wasted sample per episode. Its one-step "episode" carries no episode_extra_stats;
- a slot that ended earlier reports done False at the episode's last step (it already reported its episode).

Per-blue episode stats are the 1v1 ones (episode_metrics.flatten_episode_summary) plus the action-bound
terms; the team outcome is reported once per episode, by the first slot that ends at the last step, as
`team/*` metrics, also split per scenario (`team/<n>v<m>_*`) and per red team kind (`team/vs_<kind>_*`).
"""

import gymnasium as gym
import numpy as np

from tasks.dogfight_sf_scratch.episode_metrics import flatten_episode_summary
from tasks.dogfight_sf_scratch.team_dogfight import TeamDogfightEnv

MAX_BLUE = 3  # agent slots of the IPPO wrapper below (the learner's blues per env)
MAX_SIDE = 10  # TeamDogfightEnv itself: up to 10 aircraft per side (evaluation, watching, the commander)
TEAM_COUNTS = ("blue_kills", "red_kills", "blue_lost", "red_lost", "friendly_collisions", "enemy_collisions", "crashes",
               "red_crashes", "blue_shared_kills", "red_shared_kills", "red_switches")


def parse_scenarios(scenarios, max_blue=MAX_BLUE, max_red=3):
    """{"2v1": w, ...} -> ([(2, 1), ...], normalised weights). The IPPO wrapper keeps its 3 blue slots and 3 reds
    (Exp 22 / 25); evaluation and watching pass max_blue = max_red = MAX_SIDE."""
    keys = [tuple(int(x) for x in s.lower().split("v")) for s in scenarios]
    for nb, nr in keys:
        if not (1 <= nb <= max_blue and 1 <= nr <= max_red):
            raise ValueError(f"scenario {nb}v{nr}: 1-{max_blue} blues and 1-{max_red} reds")
    w = np.asarray(list(scenarios.values()), dtype=float)
    if np.any(w < 0) or w.sum() <= 0:
        raise ValueError(f"scenario weights must be >= 0 and not all 0: {scenarios}")
    return keys, w / w.sum()


def team_outcome(stats, n_blue, n_red):
    """'win' (red team gone, a blue alive), 'loss' (blues gone, a red alive), 'draw' (timeout or both gone)."""
    blue_alive = stats["blue_lost"] < n_blue
    red_alive = stats["red_lost"] < n_red
    if blue_alive and not red_alive:
        return "win"
    if red_alive and not blue_alive:
        return "loss"
    return "draw"


class TeamDogfightSFEnv(gym.Env):
    metadata = {"render_modes": []}
    is_multiagent = True
    num_agents = MAX_BLUE

    def __init__(self, env_kwargs, team_cfg, red_pool_dir, seed=None, action_bound_penalty=0.0):
        if seed is not None:
            np.random.seed(seed)
        team_cfg = dict(team_cfg)
        team_cfg.pop("zero_team_inputs", None)  # a warm-start setting (train.py), not an env one
        team_cfg.pop("pool_history", None)  # Exp 29: train.py copies the earlier stages into the pool
        self._scenarios, self._weights = parse_scenarios(team_cfg.pop("scenarios"))
        kw = {k: v for k, v in env_kwargs.items() if k not in ("league_pool_dir", "dummy_opponent")}
        # one env per scenario (FDMs only exist between resets, so the idle ones are cheap)
        self._envs = {s: TeamDogfightEnv(n_blue=s[0], n_red=s[1], red_pool_dir=red_pool_dir, render_mode="none",
                                         info_mode="episode", **team_cfg, **kw) for s in self._scenarios}
        any_env = next(iter(self._envs.values()))
        self.observation_space = any_env.observation_space("agent_1")
        self.action_space = any_env.action_space("agent_1")
        self._zero_obs = np.zeros(self.observation_space.shape, dtype=self.observation_space.dtype)
        self._bound_coef = float(action_bound_penalty)
        self._bound_idx = [0, 1, 3] if any_env.action_dim == 4 else [0, 1]
        self._env, self._scenario = None, None
        self._slot_done = [False] * MAX_BLUE

    def _start_episode(self):
        self._scenario = self._scenarios[np.random.choice(len(self._scenarios), p=self._weights)]
        self._env = self._envs[self._scenario]
        obs, _ = self._env.reset()
        self._slot_done = [False] * MAX_BLUE
        self._fresh_slot = [True] * MAX_BLUE  # first step of the episode (empty slots end there)
        self._bound = [[0.0, 0.0, 0, 0] for _ in range(MAX_BLUE)]  # penalty, |ail| sum, ail > 1 count, steps
        return [obs.get(self._agent(i), self._zero_obs) for i in range(MAX_BLUE)]

    @staticmethod
    def _agent(i):
        return f"agent_{i + 1}"

    def reset(self, seed=None, options=None):
        if seed is not None:
            np.random.seed(seed)
        obs = self._start_episode()
        return obs, [{"is_active": True} for _ in range(MAX_BLUE)]

    def step(self, actions):
        n_blue = self._scenario[0]
        env_actions, penalties = {}, [0.0] * MAX_BLUE
        for i in range(n_blue):
            a = self._agent(i)
            if a not in self._env.agents:
                continue
            raw = np.asarray(actions[i], dtype=np.float32)
            over = np.maximum(np.abs(raw[self._bound_idx]) - 1.0, 0.0)
            penalties[i] = self._bound_coef * float(np.sum(over**2))
            b = self._bound[i]
            b[0] += penalties[i]
            b[1] += abs(float(raw[0]))
            b[2] += abs(float(raw[0])) > 1.0
            b[3] += 1
            env_actions[a] = np.clip(raw, -1.0, 1.0)
        obs, rewards, terms, truncs, infos = self._env.step(env_actions)

        out_obs, out_r, out_te, out_tr, out_info = [], [], [], [], []
        for i in range(MAX_BLUE):
            a = self._agent(i)
            if i >= n_blue:  # empty slot: ends on the first step, then inactive
                done_now = self._fresh_slot[i]
                out_obs.append(self._zero_obs), out_r.append(0.0), out_te.append(done_now), out_tr.append(False)
                out_info.append({"is_active": False})
                self._slot_done[i] = True
            elif self._slot_done[i]:  # ended earlier this episode
                out_obs.append(self._zero_obs), out_r.append(0.0), out_te.append(False), out_tr.append(False)
                out_info.append({"is_active": False})
            else:
                te, tr = bool(terms.get(a, False)), bool(truncs.get(a, False))
                info = {"is_active": not (te or tr)}
                summary = infos.get(a, {}).get("episode_summary")
                if summary is not None:
                    info["episode_extra_stats"] = self._blue_stats(i, summary)
                out_obs.append(obs.get(a, self._zero_obs)), out_r.append(float(rewards.get(a, 0.0)) - penalties[i])
                out_te.append(te), out_tr.append(tr), out_info.append(info)
                self._slot_done[i] = te or tr
        self._fresh_slot = [False] * MAX_BLUE

        if not self._env.agents:  # episode over: team stats on one slot that ends now, then auto-reset
            ending = next(i for i in range(n_blue) if out_te[i] or out_tr[i])
            out_info[ending].setdefault("episode_extra_stats", {}).update(self._team_stats())
            new_obs = self._start_episode()
            for i in range(MAX_BLUE):
                out_obs[i] = new_obs[i]
                out_info[i]["is_active"] = True
        return out_obs, out_r, out_te, out_tr, out_info

    def _blue_stats(self, i, summary):
        stats = flatten_episode_summary(summary)
        pen, ail_abs, ail_over, steps = self._bound[i]
        stats["rewards/action_bound_penalty"] = -pen
        stats["metrics/raw_aileron_abs_mean"] = ail_abs / max(steps, 1)
        stats["metrics/raw_aileron_over1_share"] = ail_over / max(steps, 1)
        stats["rewards/team_reward"] = float(summary["reward_sums"].get("team_reward", 0.0))
        return stats

    def _team_stats(self):
        nb, nr = self._scenario
        st = self._env.team_stats
        outcome = team_outcome(st, nb, nr)
        tag = f"{nb}v{nr}"
        out = {"team/episode_s": float(self._env._sim_time())}
        for key in ("win", "loss", "draw"):
            out[f"team/{key}"] = float(outcome == key)
            out[f"team/{tag}_{key}"] = float(outcome == key)
        for key in TEAM_COUNTS:
            out[f"team/{key}"] = float(st[key])
        out[f"team/{tag}_blue_kills"] = float(st["blue_kills"])
        out[f"team/{tag}_blue_lost"] = float(st["blue_lost"])
        out[f"team/{tag}_friendly_collisions"] = float(st["friendly_collisions"])
        out[f"team/{tag}_episode_s"] = out["team/episode_s"]
        kind = self._env._red_kind  # league / anchors / bots
        for key in ("win", "loss", "draw"):
            out[f"team/vs_{kind}_{key}"] = float(outcome == key)
        for k in self._env.RED_KINDS:
            out[f"team/red_{k}_share"] = float(kind == k)
        ic = getattr(self._env, "_active_ic_kind", None)  # Exp 25: formation / pairs / energy starts
        if ic:
            for key in ("win", "loss", "draw"):
                out[f"team/ic_{ic}_{key}"] = float(outcome == key)
        out["team/mutual_kills"] = float(st.get("mutual_kills", 0))
        plan = self._env._noise_plan  # Exp 33: noise runs only
        if plan is not None:
            for key in ("win", "loss", "draw"):
                out[f"team/noise_{plan.mode}_{key}"] = float(outcome == key)
        return out

    def close(self):
        pass
