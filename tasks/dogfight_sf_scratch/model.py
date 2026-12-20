"""Sample Factory ActorCritic wrapping DogfightPolicyNet.

Same parameterization as the SB3 policy (separate pi/vf MLPs, Gaussian with a
state-independent log_std, unsquashed means), so SB3 weights load 1:1 and the
two trainers optimize the same function class. Feed-forward only (use_rnn=False).
"""

import math
import multiprocessing
from typing import Dict, Optional

import torch
from torch import Tensor

from sample_factory.algo.utils.context import global_model_factory
from sample_factory.algo.utils.tensor_dict import TensorDict
from sample_factory.model.actor_critic import ActorCritic
from sample_factory.model.model_utils import model_device
from sample_factory.utils.utils import log

from tasks.dogfight_sf_scratch import anchor_kl
from tasks.dogfight_sf_scratch.observation import team_input_columns
from tasks.dogfight_sf_scratch.policy_net import DogfightPolicyNet, load_policy


def _set_process_torch_threads(cfg):
    """Sample Factory pins learner and inference processes to 1 torch thread
    (init_torch_runtime, which assumes a GPU learner) right before building the
    model. On CPU that makes the learner single-threaded -- ~3x slower updates
    than SB3 with 16 threads. This runs inside model construction, i.e. after
    that pin, in exactly those two processes (rollout workers build no model)."""
    name = multiprocessing.current_process().name
    if name.startswith("learner_proc"):
        threads = cfg.dogfight_learner_threads
    elif name.startswith("inference_proc"):
        threads = cfg.dogfight_inference_threads
    else:
        return
    if threads and cfg.device == "cpu":
        torch.set_num_threads(threads)
        log.info(f"{name}: torch threads -> {torch.get_num_threads()}")


def _count_valid_samples_only():
    """Team runs: the learner's env_steps (train_for_env_steps, summaries, league snapshot / eval
    intervals) count only valid samples. Sample Factory adds the whole batch, including the masked
    steps of dead and empty agent slots (~40% in team runs). Patched on the learner class in the
    process that builds the model (the learner runs in its own spawned process)."""
    from sample_factory.algo.learning.learner import Learner

    if getattr(Learner, "_dogfight_valid_only", False):
        return
    prepare, train = Learner._prepare_batch, Learner.train

    def _prepare_batch(self, batch):
        buff, experience_size, num_invalids = prepare(self, batch)
        self._dogfight_num_invalids = int(num_invalids)
        return buff, experience_size, num_invalids

    def _train(self, batch):
        before = self.env_steps
        result = train(self, batch)
        if self.env_steps != before:  # the batch was trained on and counted
            self.env_steps -= self._dogfight_num_invalids * (self.env_info.frameskip if self.cfg.summaries_use_frameskip else 1)
        return result

    Learner._prepare_batch, Learner.train, Learner._dogfight_valid_only = _prepare_batch, _train, True


class DogfightActorCritic(ActorCritic):
    def __init__(self, obs_space, action_space, cfg):
        super().__init__(obs_space, action_space, cfg)
        _set_process_torch_threads(cfg)
        if getattr(cfg, "dogfight_count_valid_only", False):
            _count_valid_samples_only()
        if getattr(cfg, "dogfight_anchor_policy", ""):  # Exp 33: the loss term that keeps the policy near a frozen one
            from sample_factory.algo.learning.learner import Learner
            anchor_kl.install(Learner, anchor_kl.AnchorKL(cfg.dogfight_anchor_policy, cfg.dogfight_anchor_coeff,
                                                          cfg.dogfight_activation))
        obs_dim = obs_space["obs"].shape[0]
        act_dim = action_space.shape[0]

        if cfg.dogfight_init_policy:
            # Warm start (cold-start weights are SB3-style torch defaults otherwise).
            # A resumed Sample Factory run overwrites these from its own checkpoint.
            self.net = load_policy(cfg.dogfight_init_policy, cfg.dogfight_activation)
            if self.net.arch["obs_dim"] != obs_dim or self.net.arch["act_dim"] != act_dim:
                raise ValueError(f"init policy arch {self.net.arch} doesn't match env ({obs_dim}, {act_dim})")
            if cfg.dogfight_reset_log_std is not None:
                with torch.no_grad():
                    self.net.log_std.fill_(math.log(cfg.dogfight_reset_log_std))
            if getattr(cfg, "dogfight_zero_team_inputs", False):
                # team run from a 1v1 policy (TEAM_TRAINING_DESIGN.md, section 4): start 1v1-identical
                self.net.zero_input_columns(team_input_columns(cfg.dogfight_lags, "v3"))
        else:
            self.net = DogfightPolicyNet(
                obs_dim, act_dim, cfg.dogfight_pi_layers, cfg.dogfight_vf_layers, cfg.dogfight_activation
            )
    # The base class asks encoders[0] for these; there is no separate encoder here.
    def device_for_input_tensor(self, input_tensor_name: str) -> torch.device:
        return model_device(self)

    def type_for_input_tensor(self, input_tensor_name: str) -> torch.dtype:
        return torch.float32

    def forward_head(self, normalized_obs_dict: Dict[str, Tensor]) -> Tensor:
        return normalized_obs_dict["obs"]

    def forward_core(self, head_output, rnn_states):
        return head_output, rnn_states

    def forward_tail(
        self, core_output, values_only: bool, sample_actions: bool, action_mask: Optional[Tensor] = None
    ) -> TensorDict:
        values = self.net.value(core_output).squeeze(-1)
        result = TensorDict(values=values)
        if values_only:
            return result

        means = self.net.action_mean(core_output)
        log_std = self.net.log_std.expand_as(means)
        # Sample Factory's ContinuousActionDistribution takes cat(means, log_std).
        action_distribution_params = torch.cat((means, log_std), dim=1)
        from sample_factory.algo.utils.action_distributions import get_action_distribution

        self.last_action_distribution = get_action_distribution(self.action_space, action_distribution_params)
        result["action_logits"] = action_distribution_params
        self._maybe_sample_actions(sample_actions, result)
        return result

    def forward(self, normalized_obs_dict, rnn_states, values_only=False, action_mask: Optional[Tensor] = None):
        x = self.forward_head(normalized_obs_dict)
        x, new_rnn_states = self.forward_core(x, rnn_states)
        result = self.forward_tail(x, values_only, sample_actions=True, action_mask=action_mask)
        result["new_rnn_states"] = new_rnn_states
        return result


def make_dogfight_actor_critic(cfg, obs_space, action_space):
    return DogfightActorCritic(obs_space, action_space, cfg)


def register_dogfight_model():
    global_model_factory().register_actor_critic_factory(make_dogfight_actor_critic)
