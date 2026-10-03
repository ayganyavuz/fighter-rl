"""SuperSuit fixes shared by the SB3 training scripts (ppo_training, cont_train).

Importing this module applies both patches (idempotent: re-importing is a no-op):

1. black_death_v3: env_is_done used AND instead of OR between terminations and
   truncations, so a plain termination (e.g. a crash) never flagged done on its
   own step -- the real terminal reward/info landed one step early (mislabeled as
   non-terminal), then a zero-reward ghost step followed before reset. The patch
   uses OR, and also keeps terminations and truncations apart instead of
   returning the same dict for both.

2. SB3VecEnvWrapper: SuperSuit folds truncations into SB3's single `dones` array
   without setting info["TimeLimit.truncated"], so SB3 treated the 180 s time
   limit like a crash (future return = 0). The patch sets the flag for envs that
   ended by truncation only, so SB3's on-policy rollout bootstraps those steps
   with gamma * V(terminal_observation) (see Pardo et al. 2018, "Time Limits in
   Reinforcement Learning").
"""

import numpy as np
from supersuit.multiagent_wrappers.black_death import black_death_par
from supersuit.vector.sb3_vector_wrapper import SB3VecEnvWrapper


def _black_death_step(self, actions):
    active_actions = {agent: actions[agent] for agent in self.env.agents}
    obss, rews, terms, truncs, infos = self.env.step(active_actions)
    black_obs = {a: np.zeros_like(self.observation_space(a).low) for a in self.agents if a not in obss}
    black_rews = {a: 0.0 for a in self.agents if a not in obss}
    black_infos = {a: {} for a in self.agents if a not in obss}
    terminations = np.fromiter(terms.values(), dtype=bool)
    truncations = np.fromiter(truncs.values(), dtype=bool)
    env_is_done = (terminations | truncations).all()
    total_obs = {**black_obs, **obss}
    total_rews = {**black_rews, **rews}
    total_infos = {**black_infos, **infos}
    # When the episode ends, an agent that really ended (crash, kill) or was
    # already dead (black death) is a termination; one still flying when the
    # time limit hit is a truncation. A same-step termination wins.
    total_terms = {a: bool(env_is_done and (terms.get(a, False) or a not in obss)) for a in self.agents}
    total_truncs = {a: bool(env_is_done and not total_terms[a]) for a in self.agents}
    if env_is_done:
        self.agents.clear()
    return total_obs, total_rews, total_terms, total_truncs, total_infos


def _sb3_step_wait(self):
    observations, rewards, terminations, truncations, infos = self.venv.step_wait()
    dones = np.logical_or(terminations, truncations)
    for i in range(len(dones)):
        if truncations[i] and not terminations[i]:
            infos[i]["TimeLimit.truncated"] = True
    return observations, rewards, dones, infos


black_death_par.step = _black_death_step
SB3VecEnvWrapper.step_wait = _sb3_step_wait
