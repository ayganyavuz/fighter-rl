"""PFSP gate of the team runs (Exp 29, TEAM_CHANGES_EXP28.md section 9.4): pfsp_gate.PfspGate with team matches.

The league pool is drawn with 0.5 * P_strength + 0.5 * P_PFSP, capped per member, as in 1v1 (the arithmetic, the queue, the
publishing of <run_dir>/pool_weights.json and the resume are the 1v1 gate's). What is measured differs:

  * strength (P_strength), once, when a member joins: the member as the BLUE team against the training team anchors
    (`strength_anchors`, flown as they are) in `strength_scenarios` (2v2, 3v3, 1v2, 2v3), `strength_episodes` per anchor and
    scenario, start kinds in the training ratio. Weight = max(win rate - base, bot_floor), base = the same measurement of
    `base_policy` (T0: the 1v1 start policy with its team inputs zeroed), taken in the first round and kept in
    <run_dir>/pfsp_base.json. Against the bots a team wins 95%+, every member would weigh the same;
  * difficulty (P_PFSP), every snapshot: the newest snapshot as the BLUE team against every member as the RED team in
    `scenarios`, `episodes` per member in all; p = the win rate, weight = max((1 - p)^power, floor), p blended as in 1v1.

The learner's start policy (the init checkpoint, zeroed at a 1v1 warm start) plays from the pool's snap_000000000000.pt,
which train.py writes before the first round.
"""

import json
import os

from tasks.dogfight_sf_scratch import team_pfsp_eval
from tasks.dogfight_sf_scratch.experiment_config import TEAM_PFSP_DEFAULTS
from tasks.dogfight_sf_scratch.pfsp_gate import INIT_NAME, LEARNER_START, PfspGate

BASE_LABEL = "t0_base"
KIND_ORDER = ("formation", "pairs", "energy", "pincer")


def split_kinds(n, ic_mix, scenario):
    """n episodes over the start kinds in the ratio of ic_mix (largest remainder); no pincer in 1v1."""
    mix = {k: float(ic_mix.get(k, 0.0)) for k in KIND_ORDER if ic_mix.get(k, 0.0) > 0}
    if scenario == "1v1":
        mix.pop("pincer", None)
    total = sum(mix.values())
    raw = {k: n * w / total for k, w in mix.items()}
    counts = {k: int(v) for k, v in raw.items()}
    for k in sorted(raw, key=lambda key: raw[key] - counts[key], reverse=True)[: n - sum(counts.values())]:
        counts[k] += 1
    return {k: v for k, v in counts.items() if v > 0}


def team_jobs(target, target_spec, opponent, red_spec, scenarios, per_scenario, ic_mix):
    return [{"target": target, "target_spec": target_spec, "opponent": opponent, "red_spec": red_spec, "scenario": sc,
             "kind": kind, "episodes": k} for sc in scenarios for kind, k in split_kinds(per_scenario, ic_mix, sc).items()]


def win_counts(lines):
    """{(target, opponent): (wins, episodes)} of team_pfsp_eval result lines."""
    out = {}
    for r in lines:
        key = (r["target"], r["opponent"])
        w, n = out.get(key, (0, 0))
        out[key] = (w + r["counts"].get("win", 0), n + r["n"])
    return out


class TeamPfspGate(PfspGate):
    DEFAULTS = {**TEAM_PFSP_DEFAULTS, "anchor_min_share": None}  # no anchor share in the team league

    def __init__(self, run_dir, config_name, pool_dir, weights_file, workers, params=None, ic_mix=None, init_path=None,
                 **kwargs):
        super().__init__(run_dir, config_name, pool_dir, weights_file, workers, params=params, **kwargs)
        self.ic_mix = dict(ic_mix or {"formation": 1.0})
        self.init_path = init_path  # the config's init_from_checkpoint: played from the pool's snap_0 instead
        self.base_path = os.path.join(run_dir, "pfsp_base.json")
        self.base = None
        if os.path.exists(self.base_path):
            with open(self.base_path, encoding="utf-8") as f:
                self.base = json.load(f)["base"]

    # ------------------------------------------------------------------ specs
    def _blue(self, path):
        return os.path.join(self.pool_dir, INIT_NAME) if path == self.init_path else path

    def _red(self, path):
        return self._blue(path) + ":team"

    def _per_scenario(self, total, scenarios):
        return -(-int(total) // len(scenarios))  # rounded up: a member's episodes are at least `episodes` in all

    # ------------------------------------------------------------------ the gate's hooks
    def _strength_jobs(self, target, target_path, spec=None):
        spec = spec or self._blue(target_path)
        return [j for anchor in self.p["strength_anchors"]
                for j in team_jobs(target, spec, f"anchor:{os.path.basename(anchor)}", anchor + ":team",
                                   self.p["strength_scenarios"], self.p["strength_episodes"], self.ic_mix)]

    def _strength(self, counts, target):
        rates = {}
        for anchor in self.p["strength_anchors"]:
            w, n = counts.get((target, f"anchor:{os.path.basename(anchor)}"), (0, 0))
            rates[os.path.basename(anchor)] = w / n if n >= self.p["strength_episodes"] * len(self.p["strength_scenarios"]) \
                else None
        if None in rates.values():
            return None, rates
        return sum(rates.values()) / len(rates), rates

    def _strength_weight(self, score):
        base = 0.5 if self.base is None else self.base
        return max(float(score) - base, self.p["bot_floor"])

    def _member_jobs(self, target, target_path, name, member_path):
        return team_jobs(target, self._blue(target_path), name, self._red(member_path), self.p["scenarios"],
                         self._per_scenario(self.p["episodes"], self.p["scenarios"]), self.ic_mix)

    def _command(self, spec_path, out_path, workers):
        return team_pfsp_eval.command(spec_path, out_path, workers)

    def _counts(self, out_path):
        return win_counts(team_pfsp_eval.read_results(out_path))

    def _extra_check_jobs(self):
        if self.base is not None:
            return []
        return self._strength_jobs(BASE_LABEL, None, spec=self.p["base_policy"] + ":zero")

    def _after_check(self, counts):
        if self.base is not None:
            return
        score, rates = self._strength(counts, BASE_LABEL)
        if score is None:
            self.log(f"[team_pfsp_gate] T0 base strength not measured ({rates}): base 0.5")
            return
        self.base = score
        with open(self.base_path, "w", encoding="utf-8") as f:
            json.dump({"base": score, "rates": rates, "policy": self.p["base_policy"]}, f, indent=1)
        self.log(f"[team_pfsp_gate] T0 base strength {100 * score:.1f}% ({rates})")


__all__ = ["TeamPfspGate", "split_kinds", "team_jobs", "win_counts", "LEARNER_START"]
