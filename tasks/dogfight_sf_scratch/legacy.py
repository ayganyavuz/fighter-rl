"""Pre-v2 (original observation) policies as opponents in the v2 environment.

An old checkpoint (`.zip` from SB3 or a `.pt`) takes the original 28-dim frame observation
(112 = 4 stacked frames, 140 = lags (100,3,2,1,0), 168 = lags (100,50,3,2,1,0)) and has a
3-dim action (no rudder). The env builds that observation for the old agent itself (see
`legacy_obs` / `_set_opponent_builder` in dogfight.py; the per-episode stack state lives in
the env's observation builder, not here, so the policy object can be shared and cached), and
a missing rudder channel is left centred.

Old policies can only be opponents: their win/defeat against a v2 policy is the v2 policy's
defeat/win (symmetric WEZ), so one direction carries all the information.
"""

from tasks.dogfight_sf_scratch.observation import LEGACY_DIMS


class LegacyPolicy:
    """Stateless wrapper marking a DogfightPolicyNet as pre-v2."""

    legacy = True

    def __init__(self, net):
        self.net = net
        self.legacy_obs_dim = net.arch["obs_dim"]

    def predict(self, obs, deterministic=False):
        return self.net.predict(obs, deterministic=deterministic)


def wrap_if_legacy(net):
    """LegacyPolicy for a net with an original-observation width (112 / 140 / 168 inputs; a v2
    policy has 294), else the net itself."""
    return LegacyPolicy(net) if net.arch["obs_dim"] in LEGACY_DIMS else net
