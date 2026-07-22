import numpy as np
from gymnasium import spaces
from lib.base_env import BaseEnv


class SelfPlayDogfightEnv(BaseEnv):
    metadata = {"render_modes": ["debug", "human", "none"], "name": "dogfight_v0"}

    # Fallback only — no training script relies on this anymore (see
    # tasks/dogfight/experiment_config.py); ad hoc callers like
    # `rollout_debug.py --random` get this neutral baseline.
    DEFAULT_REWARD_WEIGHTS = {
        "survival_reward": 1.0,
        "g_limit_penalty": 1.0,
        "action_penalty": 1.0,
        "offensive_reward": 1.0,
        "delta_energy_reward": 0.1,
        "distance_reward": 1.0,
        "wez_reward": 1.0,
        "crash_penalty": 1.0,
        "out_of_bounds_penalty": 1.0,
        "victory_reward": 1.0,
        "defeat_penalty": 1.0,
    }

    def __init__(
        self,
        render_mode="none",
        reward_weights=None,
        dummy_opponent=False,
        offensive_gate_outer_ft=50000.0,
        offensive_gate_span_ft=44000.0,
        opponent_behavior="straight",
    ):
        super().__init__(number_of_agents=2, render_mode=render_mode, aircraft="f16")

        self.reward_weights = reward_weights or self.DEFAULT_REWARD_WEIGHTS
        self.dummy_opponent = dummy_opponent
        self.offensive_gate_outer_ft = offensive_gate_outer_ft
        self.offensive_gate_span_ft = offensive_gate_span_ft
        # "straight" (training default), "weaving" (slow S-turn), or "defensive"
        # (reactive break when threatened) -- see _drive_scripted_opponent. The
        # latter two are eval-only generalization probes, not training configs.
        self.opponent_behavior = opponent_behavior

        # In dummy mode agent_2 stays a simulated body (kept in sim_agents) but is no
        # longer an RL agent: it is dropped from possible_agents so SB3 never sees its
        # transitions (no behavioral cloning of the scripted opponent). Its controls are
        # set once in _task_reset and held by JSBSim. All per-agent state below is built
        # over the narrowed possible_agents.
        if dummy_opponent:
            self.possible_agents = ["agent_1"]
            self.agents = ["agent_1"]
            self.action_spaces = {"agent_1": self.action_spaces["agent_1"]}
            self._dummy_alt_target = 0.0

        self.observation_spaces = {
            agent: spaces.Box(low=-1.0, high=1.0, shape=(28,), dtype=np.float32)
            for agent in self.possible_agents
        }
        self.prev_dist = 0

        self.tracking_time = {agent: 0 for agent in self.possible_agents}

        # Cache populated by _calculate_rewards_and_dones (runs before _get_obs each step)
        self._step_cache = {
            agent: {"ata_rad": 0.0, "aa_rad": 0.0, "dist_ft": 0.0}
            for agent in self.possible_agents
        }

        # Previous action per agent, for the rate-based (jitter) action penalty.
        self._prev_action = {
            agent: np.zeros(3, dtype=np.float32) for agent in self.possible_agents
        }
        self.reward_components = {
            agent: {
                "survival_reward": 0.0,
                "g_limit_penalty": 0.0,
                "action_penalty": 0.0,
                "offensive_reward": 0.0,
                "delta_energy_reward": 0.0,
                "distance_reward": 0.0,
                "wez_reward": 0.0,
                "crash_penalty": 0.0,
                "out_of_bounds_penalty": 0.0,
                "victory_reward": 0.0,
                "defeat_penalty": 0.0,
            }
            for agent in self.possible_agents
        }

    def _get_initial_conditions(self):
        return {
            agent: {
                "alt": np.random.uniform(10000.0, 20000.0),
                "vc": np.random.uniform(350.0, 450.0),
                "pitch": 0.0,
                "roll": 0.0,
                "yaw": np.random.uniform(0.0, 360.0),
                "lat": 37.6190 + np.random.uniform(-0.10, +0.10),
                "long": -122.3749 + np.random.uniform(-0.10, +0.10),
            }
            for agent in self.sim_agents
        }

    def _task_reset(self):
        self.prev_dist = 0
        self.tracking_time = {agent: 0 for agent in self.possible_agents}
        for agent in self.possible_agents:
            for key in self.reward_components[agent]:
                self.reward_components[agent][key] = 0.0
            self._step_cache[agent] = {"ata_rad": 0.0, "aa_rad": 0.0, "dist_ft": 0.0}
            self._prev_action[agent] = np.zeros(3, dtype=np.float32)

        # Capture the scripted opponent's starting altitude as its hold target; the
        # autopilot in _drive_scripted_opponent keeps it level there each step.
        if self.dummy_opponent:
            self._dummy_alt_target = self.fdms["agent_2"]["position/h-sl-ft"]

    def step(self, actions):
        # Drive the scripted opponent each step before the FDMs are integrated. The
        # `actions` guard is essential: black_death probes a fully-dead env with an empty
        # dict, and BaseEnv.step returns early on empty actions so the episode terminates.
        # Writing controls then would keep agent_2 alive and the episode would never end.
        if self.dummy_opponent and actions:
            self._drive_scripted_opponent()
        return super().step(actions)

    def _drive_scripted_opponent(self):
        # Stability-augmented autopilot for the scripted opponent. The open-loop F16
        # FDM is laterally unstable (rolls inverted) with an undamped phugoid, so any
        # fixed control diverges and crashes; these loops damp yaw, hold the reset
        # altitude, and hold ~350 kts. Rudder is set directly here because it is not
        # part of the 3-dim RL action space.
        #
        # "straight": bank target is 0 (wings level, holds heading) -- the setup every
        # checkpoint so far was trained against. Validated crash-free with <4 deg roll
        # across 30 random-IC 180 s episodes.
        # "weaving": bank target oscillates +-20 deg on a 16 s period (same stability
        # gains, just a nonzero bounded reference) -- a slow S-turn that gives genuine
        # heading change over an episode, for eval-time generalization checks only.
        # "defensive": stays wings-level until agent_1 closes inside 8000 ft, then
        # breaks hard (60 deg bank) away from whichever side agent_1 is on -- a
        # genuinely reactive (if simple, rule-based) evasion, not just a fixed pattern.
        f2 = self.fdms["agent_2"]
        roll = f2["attitude/phi-rad"]
        p = f2["velocities/p-rad_sec"]
        r = f2["velocities/r-rad_sec"]
        q = f2["velocities/q-rad_sec"]
        alt = f2["position/h-sl-ft"]
        vc = f2["velocities/vc-kts"]

        roll_target = 0.0
        if self.opponent_behavior == "weaving":
            roll_target = np.radians(20.0) * np.sin(2.0 * np.pi * f2.get_sim_time() / 16.0)
        elif self.opponent_behavior == "defensive":
            # _step_cache is populated by _calculate_rewards_and_dones (runs after
            # this, in super().step()), so this reads last step's distance -- a
            # 1-step-stale but adequate threat signal. Falls back to "far" (0.0 is
            # falsy) right after reset, before the cache has a real value.
            dist = self._step_cache.get("agent_1", {}).get("dist_ft", 0.0) or 1e9
            if dist < 8000.0:
                f1 = self.fdms["agent_1"]
                dN = (f1["position/lat-geod-rad"] - f2["position/lat-geod-rad"]) * 20925000.0
                dE = ((f1["position/long-gc-rad"] - f2["position/long-gc-rad"])
                      * 20925000.0 * np.cos(f2["position/lat-geod-rad"]))
                bearing = np.arctan2(dE, dN) - f2["attitude/psi-rad"]
                bearing = (bearing + np.pi) % (2.0 * np.pi) - np.pi
                break_dir = -1.0 if bearing > 0 else 1.0
                roll_target = break_dir * np.radians(60.0)

        f2["fcs/aileron-cmd-norm"] = np.clip(-8.0 * (roll - roll_target) - 3.2 * p, -0.6, 0.6)
        f2["fcs/rudder-cmd-norm"] = np.clip(-4.0 * r, -0.6, 0.6)
        f2["fcs/elevator-cmd-norm"] = np.clip(
            0.3 * (alt - self._dummy_alt_target) / 1000.0 + 4.0 * q, -0.4, 0.4
        )
        f2["fcs/throttle-cmd-norm[0]"] = np.clip(0.5 + 0.02 * (350.0 - vc), 0.0, 1.0)

    def _get_obs(self, agent_id):
        opponent_agent_id = next(uid for uid in self.fdms.keys() if uid != agent_id)

        fdm = self.fdms[agent_id]
        opp_fdm = self.fdms[opponent_agent_id]

        # Direct observations
        alt = fdm["position/h-sl-ft"]
        g_force = fdm["accelerations/Nz"]

        norm_alt = alt / 50000.0
        norm_vc = fdm["velocities/vc-kts"] / 1500.0
        norm_roll = fdm["attitude/phi-rad"] / np.pi
        norm_pitch = fdm["attitude/pitch-rad"] / np.pi
        norm_alpha = fdm["aero/alpha-rad"] / np.pi
        norm_beta = fdm["aero/beta-rad"] / np.pi
        norm_g = g_force / 12.0
        norm_climb = fdm["velocities/h-dot-fps"] / 1000.0
        norm_p = fdm["velocities/p-rad_sec"] / np.pi
        norm_q = fdm["velocities/q-rad_sec"] / np.pi
        norm_r = fdm["velocities/r-rad_sec"] / np.pi

        elev = fdm["fcs/elevator-cmd-norm"]
        ail = fdm["fcs/aileron-cmd-norm"]
        rud = fdm["fcs/rudder-cmd-norm"]
        thr = fdm["fcs/throttle-cmd-norm"]

        norm_mach = fdm["velocities/mach"] / 2.0
        norm_qbar = fdm["aero/qbar-psf"] / 2500.0
        norm_thrust = fdm["propulsion/engine/thrust-lbs"] / 30000.0

        # Relative observations
        delta_alt = opp_fdm["position/h-sl-ft"] - alt
        norm_delta_alt = delta_alt / 30000.0

        # ATA/AA and distance are computed in _calculate_rewards_and_dones (which runs
        # before _get_obs each step) and cached to avoid duplicate JSBSim reads.
        cache = self._step_cache[agent_id]
        ata_rad = cache["ata_rad"]
        aa_rad = cache["aa_rad"]
        distance_ft = cache["dist_ft"]

        norm_distance = distance_ft / 100000.0
        norm_ata = ata_rad / np.pi
        norm_aa = aa_rad / np.pi

        norm_opp_vc = opp_fdm["velocities/vc-kts"] / 1000.0
        norm_opp_roll = opp_fdm["attitude/phi-rad"] / np.pi
        norm_opp_pitch = opp_fdm["attitude/pitch-rad"] / np.pi

        # Energy Calculations
        G_FT_S2 = 32.174

        vt_fps = fdm["velocities/vt-fps"]
        alt_ft = fdm["position/h-sl-ft"]

        specific_energy = alt_ft + (vt_fps**2) / (2 * G_FT_S2)

        opp_vt_fps = opp_fdm["velocities/vt-fps"]
        opp_alt_ft = opp_fdm["position/h-sl-ft"]

        opp_specific_energy = opp_alt_ft + (opp_vt_fps**2) / (2 * G_FT_S2)

        delta_energy = specific_energy - opp_specific_energy

        norm_my_energy = specific_energy / 120000.0
        norm_opp_energy = opp_specific_energy / 120000.0

        norm_delta_energy = delta_energy / 50000.0

        obs = np.array(
            [
                # 1. Kendi Durumumuz (Kinematik ve Duruş)
                norm_alt,  # Kendi irtifamız (Normalize)
                norm_vc,  # Kendi gösterge hızımız
                norm_mach,  # Kendi Mach hızımız (Ses hızı oranı)
                norm_roll,  # Yatış açımız (Roll)
                norm_pitch,  # Yunuslama açımız (Pitch)
                norm_p,  # Yatış ivmemiz (Roll Rate)
                norm_q,  # Yunuslama ivmemiz (Pitch Rate)
                norm_r,  # Sapma ivmemiz (Yaw Rate)
                norm_climb,  # Dikey hızımız (Tırmanış/Dalış)
                # 2. Aerodinamik ve Motor Verileri (Limitler)
                norm_alpha,  # Hücum açımız (AoA - Stall limiti)
                norm_beta,  # Yanal kayma açımız (Sideslip)
                norm_g,  # Hissettiğimiz G Kuvveti
                norm_qbar,  # Dinamik hava basıncı (Manevra kabiliyeti)
                norm_thrust,  # Motor itkimiz
                # 3. Kontrol Yüzeyleri (Proprioception - Neye basıyoruz?)
                elev,  # İrtifa dümeni konumu
                ail,  # Kanatçık konumu
                rud,  # İstikamet dümeni konumu
                thr,  # Gaz kolu konumu
                # 4. Rakip ile Olan Geometrik İlişki (Taktiksel)
                norm_distance,  # Rakiple aramızdaki 3D mesafe
                norm_delta_alt,  # İrtifa farkımız (Avantaj kimde?)
                norm_ata,  # Antenna Train Angle (Burnumuz rakibe bakıyor mu?)
                norm_aa,  # Aspect Angle (Rakibin neresindeyiz?)
                # 5. Rakibin Temel Durumu (Radar Verisi)
                norm_opp_vc,  # Rakibin hızı
                norm_opp_roll,  # Rakibin yatış açısı (Nereye dönecek?)
                norm_opp_pitch,  # Rakibin yunuslama açısı
                # 6. Enerji Manevra Teorisi (Specific Energy)
                norm_my_energy,  # Kendi toplam özgül enerjimiz
                norm_opp_energy,  # Rakibin toplam özgül enerjisi
                norm_delta_energy,  # Aramızdaki enerji farkı
            ],
            dtype=np.float32,
        )

        obs = np.nan_to_num(obs, nan=0.0, posinf=1.0, neginf=-1.0)

        obs = np.clip(obs, -1.0, 1.0)

        return obs

    def _get_info(self, agent_id):
        fdm = self.fdms[agent_id]
        vt_fps = fdm["velocities/vt-fps"]
        alt_ft = fdm["position/h-sl-ft"]

        info = super()._get_info(agent_id)
        info.update(
            {
                "dist_ft": self._step_cache[agent_id]["dist_ft"],
                "energy": alt_ft + (vt_fps**2) / (2 * 32.174),
                "tracking_time": self.tracking_time[agent_id],
            }
        )

        if not getattr(self, "is_resetting", False):
            info["reward_components"] = self.reward_components[agent_id]

        # In dummy mode the scripted opponent is not an RL agent, so it has no info of
        # its own. Attach its debug telemetry here so a viewer can still render it.
        if self.dummy_opponent and self.render_mode == "debug":
            info["opponent_debug"] = super()._get_info("agent_2")

        return info

    def _calculate_rewards_and_dones(self, actions):
        rewards = {agent: 0.0 for agent in self.possible_agents}
        terminations = {agent: False for agent in self.possible_agents}
        truncations = {agent: False for agent in self.possible_agents}

        for agent in self.possible_agents:
            for key in self.reward_components[agent]:
                self.reward_components[agent][key] = 0.0

        # Ortak mesafeyi döngüden önce bir kez hesapla
        fdm0 = self.fdms["agent_1"]
        fdm1 = self.fdms["agent_2"]
        p1 = np.array(
            [
                fdm0["position/ecef-x-ft"],
                fdm0["position/ecef-y-ft"],
                fdm0["position/ecef-z-ft"],
            ]
        )
        p2 = np.array(
            [
                fdm1["position/ecef-x-ft"],
                fdm1["position/ecef-y-ft"],
                fdm1["position/ecef-z-ft"],
            ]
        )
        current_dist = np.linalg.norm(p1 - p2)

        # Yaklaşma ödülü (Pozitif ise yaklaşıyorlar)
        distance_delta = self.prev_dist - current_dist if self.prev_dist > 0 else 0.0
        self.prev_dist = current_dist

        for agent_id in self.possible_agents:
            if agent_id not in self.agents:
                continue

            fdm = self.fdms[agent_id]

            # Survival
            current_alt = fdm["position/h-sl-ft"]
            g_force = fdm["accelerations/Nz"]

            vt_fps = fdm["velocities/vt-fps"]
            specific_energy = current_alt + (vt_fps**2) / (2 * 32.174)

            opponent_id = next(uid for uid in self.fdms.keys() if uid != agent_id)
            opp_fdm = self.fdms[opponent_id]

            # Delta Energy
            opp_vt_fps = opp_fdm["velocities/vt-fps"]
            opp_alt = opp_fdm["position/h-sl-ft"]
            opp_specific_energy = opp_alt + (opp_vt_fps**2) / (2 * 32.174)
            delta_energy = specific_energy - opp_specific_energy
            norm_delta_energy = delta_energy / 50000.0

            # ATA and AA calcs. (current_dist zaten yukarıda var)
            lat1, lon1 = fdm["position/lat-geod-rad"], fdm["position/long-gc-rad"]
            lat2, lon2 = (
                opp_fdm["position/lat-geod-rad"],
                opp_fdm["position/long-gc-rad"],
            )
            R_ft = 20925000.0

            dN = (lat2 - lat1) * R_ft
            dE = (lon2 - lon1) * R_ft * np.cos(lat1)
            dD = current_alt - opp_alt
            los_vector = np.array([dN, dE, dD])
            los_dist = np.linalg.norm(los_vector)

            v1_vector = np.array(
                [
                    fdm["velocities/v-north-fps"],
                    fdm["velocities/v-east-fps"],
                    fdm["velocities/v-down-fps"],
                ]
            )
            v2_vector = np.array(
                [
                    opp_fdm["velocities/v-north-fps"],
                    opp_fdm["velocities/v-east-fps"],
                    opp_fdm["velocities/v-down-fps"],
                ]
            )

            v1_speed = np.linalg.norm(v1_vector)
            v2_speed = np.linalg.norm(v2_vector)

            ata_rad = 0.0
            if v1_speed > 0 and los_dist > 0:
                ata_cos = np.dot(v1_vector, los_vector) / (v1_speed * los_dist)
                ata_rad = np.arccos(np.clip(ata_cos, -1.0, 1.0))

            aa_rad = 0.0
            if v2_speed > 0 and los_dist > 0:
                aa_cos = np.dot(v2_vector, los_vector) / (v2_speed * los_dist)
                aa_rad = np.arccos(np.clip(aa_cos, -1.0, 1.0))

            norm_ata = ata_rad / np.pi
            norm_aa = aa_rad / np.pi

            self._step_cache[agent_id] = {
                "ata_rad": ata_rad,
                "aa_rad": aa_rad,
                "dist_ft": current_dist,
            }

            # Reward Shaping
            step_reward = 0.0

            # Survival Reward
            survival_reward = 0.05 * self.reward_weights["survival_reward"]
            step_reward += survival_reward
            self.reward_components[agent_id]["survival_reward"] = survival_reward

            # G Limit
            g_limit_p = 0.0
            if g_force > 9.0 or g_force < -3.0:
                g_limit_p = -0.5 * self.reward_weights["g_limit_penalty"]
                step_reward += g_limit_p
            self.reward_components[agent_id]["g_limit_penalty"] = g_limit_p

            # Stability — penalize control rate (jitter), not sustained deflection, so
            # holding a hard turn is free while rapid aileron/elevator reversals are taxed.
            agent_actions = actions[agent_id]
            d_ail = agent_actions[0] - self._prev_action[agent_id][0]
            d_elev = agent_actions[1] - self._prev_action[agent_id][1]
            action_p = (
                -0.03 * (d_ail**2 + d_elev**2) * self.reward_weights["action_penalty"]
            )
            step_reward += action_p
            self.reward_components[agent_id]["action_penalty"] = action_p
            self._prev_action[agent_id] = np.array(agent_actions, dtype=np.float32)

            # Karesel (Quadratic) Geometri Skoru: Düşmana kusursuz bakmayı teşvik eder, 
            # ama açıyı bozunca eksi puan (ceza) vermez! 
            geom_score = 0.7 * (1.0 - norm_ata) ** 2 + 0.3 * (1.0 - norm_aa) ** 2
            
            closeness = np.clip(
                (self.offensive_gate_outer_ft - current_dist)
                / self.offensive_gate_span_ft,
                0.0,
                1.0,
            )
            off_reward = (
                geom_score
                * closeness
                * self.reward_weights["offensive_reward"]
            )
            step_reward += off_reward
            self.reward_components[agent_id]["offensive_reward"] = off_reward

            # Energy
            en_reward = 0.0
            if norm_delta_energy > 0:
                en_reward = 0.05 * self.reward_weights["delta_energy_reward"]
                step_reward += en_reward
            self.reward_components[agent_id]["delta_energy_reward"] = en_reward

            # Kareli distance reward: Yaklaştıkça ödül eksponansiyel artar.
            # 30.000 ft'de 0.25 alırken, 3.000 ft'de 0.90 alır. Ajan uzakta park etmeyi bırakır!
            dist_norm = max(0.0, (60000.0 - current_dist) / 60000.0)
            dist_reward = (dist_norm ** 2) * self.reward_weights["distance_reward"]
            step_reward += dist_reward
            self.reward_components[agent_id]["distance_reward"] = dist_reward

            in_wez = current_dist < 3000.0 and ata_rad < (15.0 * np.pi / 180.0)

            wez_reward = 0.0
            if in_wez:
                self.tracking_time[agent_id] += 1
                # WEZ içinde kaldıkça (tracking_time arttıkça) ödül katlanarak büyür!
                # SAC için yoğun (dense) bir Victory sinyali oluşturur.
                wez_reward = (2.0 * self.reward_weights["wez_reward"]) * self.tracking_time[agent_id]
                step_reward += wez_reward
            else:
                self.tracking_time[agent_id] = max(0, self.tracking_time[agent_id] - 1)
            self.reward_components[agent_id]["wez_reward"] = wez_reward

            crash_p = 0.0
            vic_reward = 0.0
            out_of_bounds_p = 0.0

            if current_alt < 1000.0:
                crash_p = -100.0 * self.reward_weights["crash_penalty"]
                step_reward += crash_p
                terminations[agent_id] = True

            elif current_dist > 150000.0:
                out_of_bounds_p = -50.0 * self.reward_weights["out_of_bounds_penalty"]
                step_reward += out_of_bounds_p
                terminations[agent_id] = True

            elif self.tracking_time[agent_id] > 8:
                vic_reward = 100.0 * self.reward_weights["victory_reward"]
                step_reward += vic_reward
                terminations[agent_id] = True
                # The defeat side only exists when the opponent is an RL agent; in dummy
                # mode agent_2 is a simulated body, not in possible_agents, so skip it.
                if opponent_id in self.possible_agents:
                    terminations[opponent_id] = True
                    rewards[opponent_id] -= (
                        100.0 * self.reward_weights["defeat_penalty"]
                    )
                    self.reward_components[opponent_id]["defeat_penalty"] = (
                        -100.0 * self.reward_weights["defeat_penalty"]
                    )

            self.reward_components[agent_id]["crash_penalty"] = crash_p
            self.reward_components[agent_id]["out_of_bounds_penalty"] = out_of_bounds_p
            self.reward_components[agent_id]["victory_reward"] = vic_reward

            if fdm.get_sim_time() > 180.0:
                truncations[agent_id] = True

            rewards[agent_id] += step_reward

        return rewards, terminations, truncations
