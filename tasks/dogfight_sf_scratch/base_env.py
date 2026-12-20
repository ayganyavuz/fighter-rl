from pettingzoo import ParallelEnv
from gymnasium import spaces
import jsbsim
import time
from functools import lru_cache
from pathlib import Path
from typing import List, Dict

jsbsim.FGJSBBase().debug_lvl = 0

class BaseEnv(ParallelEnv):
    metadata = {"render_modes": ["debug", "human", "none"], "name": "base_env"}

    def __init__(self, number_of_agents, render_mode="none", aircraft="f16",
                 sim_rate_hz=60, substeps=4, action_dim=3):
        super().__init__()

        self.render_mode = render_mode
        self.aircraft = aircraft
        self.number_of_agents = number_of_agents

        # JSBSim integration rate and substeps per RL step. 60 Hz x 4 substeps keeps the
        # same ~15 Hz decision cadence as the old 120 Hz x 8 at roughly half the sim cost.
        self.sim_rate_hz = sim_rate_hz
        self.substeps = substeps

        self.possible_agents = [f"agent_{idx + 1}" for idx in range(number_of_agents)]
        self.agents = self.possible_agents[:]
        # Bodies to simulate (one FDM each). Defaults to the RL agents, but a subclass
        # may widen it to simulate non-RL entities (e.g. a scripted opponent) that are
        # never exposed to the policy.
        self.sim_agents = self.possible_agents[:]
        self.is_resetting = False

        # Per-step wall-clock breakdown (seconds), populated by step(); surfaced via
        # _get_info so training can see whether JSBSim integration, reward/geometry
        # math, or obs building dominates simulation time.
        self._step_timing = {"jsbsim_s": 0.0, "reward_s": 0.0, "obs_s": 0.0}

        # (aileron, elevator, throttle[, rudder]), all in range (-1.0, 1.0). action_dim 4 adds
        # the rudder as the last channel (dogfight_sf_scratch); 3 is the original interface.
        if action_dim not in (3, 4):
            raise ValueError(f"action_dim must be 3 or 4, got {action_dim}")
        self.action_dim = action_dim
        self.action_spaces = {
            agent: spaces.Box(low=-1.0, high=1.0, shape=(action_dim,), dtype=float)
            for agent in self.possible_agents
        }
        
        # That will be determined by the subclass.
        self.observation_spaces = {}

        # flight dynamics models, we will have fdms for each agent.
        self.fdms = {}
    
    def _control_alpha(self, agent):
        return 0.25

    def _initial_actuator_state(self):
        """Smoothed-command state at reset: surfaces centred, throttle at its -1 floor."""
        return [0.0, 0.0, -1.0] + [0.0] * (self.action_dim - 3)

    @lru_cache(maxsize=None)
    def observation_space(self, agent):
        return self.observation_spaces[agent]

    @lru_cache(maxsize=None)
    def action_space(self, agent):
        return self.action_spaces[agent]

    def reset(self, seed=None, options=None):
        self.is_resetting = True
        self.agents = self.possible_agents[:]
        self.fdms = {}

        # Subclass hook that runs before any FDM exists (e.g. episode-level random
        # draws that must be known when the FDMs are configured).
        self._pre_reset()

        # Take the initial conditions from the Task subclass. That gives us a vector of conditions for each agent in the env.
        initial_conditions_list: Dict[str, Dict] = self._get_initial_conditions()
        
        # that will fill the fdms dictionary for each simulated body (RL agents plus any
        # scripted non-RL entities). Observations/infos below are still only for self.agents.
        for agent in self.sim_agents:

            fdm = jsbsim.FGFDMExec(None)
            initial_conditions = initial_conditions_list[agent]

            if self.render_mode == "human":
                config_path = Path(__file__).resolve().parent.parent / 'config' / f'{agent}_protocol.xml'
                config_path_str = str(config_path)
                fdm.set_output_directive(config_path_str)
                
            fdm.load_model(self.aircraft)
            fdm.set_dt(1.0 / self.sim_rate_hz)
            fdm['ic/lat-geod-deg'] = initial_conditions.get("lat", 37.6190)
            fdm['ic/long-gc-deg'] = initial_conditions.get("long", -122.3749)
            
            
            fdm['ic/h-sl-ft'] = initial_conditions['alt']
            fdm['ic/vc-kts'] = initial_conditions['vc']
            fdm['ic/theta-deg'] = initial_conditions['pitch']
            fdm['ic/phi-deg'] = initial_conditions['roll']
            fdm['ic/psi-true-deg'] = initial_conditions['yaw']

            # Subclass hook for properties that only take effect when set before run_ic().
            self._configure_fdm(agent, fdm)

            if self.aircraft == "f15":
                fdm['propulsion/engine[0]/set-running'] = 1
                fdm['propulsion/engine[1]/set-running'] = 1
                fdm.run_ic()
                
                fdm['fcs/gear-cmd-norm'] = 0.0       
                fdm['gear/unit[0]/pos-norm'] = 0.0   
                fdm['gear/unit[1]/pos-norm'] = 0.0   
                fdm['gear/unit[2]/pos-norm'] = 0.0   

            elif self.aircraft == "f16":
                fdm['propulsion/engine[0]/set-running'] = 1
                fdm.run_ic()

                fdm['fcs/gear-cmd-norm'] = 0.0      
                fdm['gear/unit[0]/pos-norm'] = 0.0   
                fdm['gear/unit[1]/pos-norm'] = 0.0   
                fdm['gear/unit[2]/pos-norm'] = 0.0   
        
            self.fdms[agent] = fdm
        
        # Actuator lag filtresi icin fiziksel pozisyonlari tutan state
        self._actual_actions = {agent: self._initial_actuator_state() for agent in self.agents}
        
        # subclass task reset method.
        self._task_reset()
        
        observations = {agent: self._get_obs(agent) for agent in self.agents}
        
        infos = {agent: self._get_info(agent) for agent in self.agents}
        infos = self._update_info(infos)
        
        self.is_resetting = False
        return observations, infos

    def step(self, actions: Dict[str, List[int]]):
        if not actions:
            return {}, {}, {}, {}, {}

        # Take the actions.        
        for agent, action in actions.items():
            # Actuation-side perturbation (control noise); identity by default. Rewards
            # still see the commanded `actions`.
            action = self._perturb_action(agent, action)

            # Guvenlik icin kontrol
            if not hasattr(self, '_actual_actions'):
                self._actual_actions = {}
            if agent not in self._actual_actions:
                self._actual_actions[agent] = self._initial_actuator_state()
                
            # Actuator Lag (Dusuk Geciren Filtre) - Alpha = 0.25
            alpha = self._control_alpha(agent)
            for i in range(self.action_dim):
                self._actual_actions[agent][i] = alpha * action[i] + (1.0 - alpha) * self._actual_actions[agent][i]
                
            smoothed_action = self._actual_actions[agent]
            
            fdm = self.fdms[agent]
            fdm['fcs/aileron-cmd-norm'] = float(smoothed_action[0])
            fdm['fcs/elevator-cmd-norm'] = float(smoothed_action[1])
            throttle = float((smoothed_action[2] + 1.0) / 2.0)
            fdm['fcs/throttle-cmd-norm[0]'] = throttle
            if self.action_dim == 4:
                fdm['fcs/rudder-cmd-norm'] = float(smoothed_action[3])
            if self.aircraft == 'f15':
                fdm['fcs/throttle-cmd-norm[1]'] = throttle

        # Advance the flight dynamics by self.substeps integration steps per RL step.
        t0 = time.perf_counter()
        for _ in range(self.substeps):
            for agent_id, fdm in self.fdms.items():
                fdm.run()
        t1 = time.perf_counter()

        # Take rewards, terminations, truncations from the subclass.
        rewards, terminations, truncations = self._calculate_rewards_and_dones(actions)
        t2 = time.perf_counter()

        # Get observations from the subclass.
        observations = {agent: self._get_obs(agent) for agent in self.agents}
        t3 = time.perf_counter()

        self._step_timing = {"jsbsim_s": t1 - t0, "reward_s": t2 - t1, "obs_s": t3 - t2}

        # Get extra informations from the subclass.
        infos = {agent: self._get_info(agent) for agent in self.agents}
        infos = self._update_info(infos)

        # Apply terminanations and truncations.
        for agent in self.possible_agents:
            if (terminations.get(agent) or truncations.get(agent)) and (agent in self.agents):
                self.agents.remove(agent)

        return observations, rewards, terminations, truncations, infos
    
    def _get_info(self, agent_id):
        """Debug modundaysa saf telemetri verilerini infos sözlüğüne doldurur."""
        if self.render_mode == "debug":
            fdm = self.fdms[agent_id]
            info = {
                "lat": fdm['position/lat-geod-deg'],
                "lon": fdm['position/long-gc-deg'],
                "alt_ft": fdm['position/h-sl-ft'],
                "alt_m": fdm['position/h-sl-ft'] * 0.3048,
                "roll_deg": fdm['attitude/phi-deg'],
                "pitch_deg": fdm['attitude/theta-deg'],
                "yaw_deg": fdm['attitude/psi-deg'],
                "airspeed_kts": fdm['velocities/vc-kts'],
                "airspeed_ms": fdm['velocities/vc-kts'] * 0.514444,
                "alpha_deg": fdm['aero/alpha-deg'],
                "aileron_cmd": fdm['fcs/aileron-cmd-norm'],
                "elevator_cmd": fdm['fcs/elevator-cmd-norm'],
            }
        else:
            # Debug modunda değilsek FPS'i korumak için boş sözlük dön
            info = {}

        # Cheap (already-computed floats), so always attached regardless of render mode.
        info["sim_timing"] = self._step_timing
        return info
    
    def _get_possible_agents(self):
        return self.possible_agents

    def _get_initial_conditions(self):
        raise NotImplementedError

    def _task_reset(self):
        pass # Opsiyonel, sadece ihtiyaç varsa ezilir

    def _pre_reset(self):
        pass # Opsiyonel: FDM'ler yaratılmadan önce çalışır

    def _configure_fdm(self, agent, fdm):
        pass # Opsiyonel: run_ic()'ten önce FDM property'leri ayarlamak için

    def _perturb_action(self, agent, action):
        return action # Opsiyonel: aktüatöre giden aksiyonu bozmak için

    def _get_obs(self, agent_id):
        raise NotImplementedError

    def _calculate_rewards_and_dones(self):
        raise NotImplementedError
    
    def _update_info(self, infos: dict):
        return infos