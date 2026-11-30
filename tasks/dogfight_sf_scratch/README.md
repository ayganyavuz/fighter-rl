# dogfight_sf_scratch

Sample Factory trainer + environment for the **v2 observation** (294-dim, multi-agent-ready),
trained from scratch. Independent copy of `tasks/dogfight` + `tasks/dogfight_sf`; the old
packages are untouched. Design: `reports/OBSERVATION_DESIGN.md`, plan: `reports/TEAM_ENGAGEMENT.md`.

- `observation.py`: the 45 per-frame features (`reports/inputs.docx`) and the slot / lag layout
  `[own(23) x5 | target(22) x5 | enemy_1(22) | enemy_2(22) | friend_1(10) | friend_2(10) | flags(5)]`,
  lags `(100, 50, 2, 1, 0)`. The env is still 1v1: the extra slots are zeros with flag 0.
- `dogfight.py`: `SelfPlayDogfightEnv` (old env, `_get_obs` now delegates to `observation.py`; `obs_version="v1"` restores the original 28 x 4 observation (observation A/B, old checkpoints);
  `use_temporal_stack` / `stack_size` are gone, the stack is always composed by the env).
  Sensor noise is not ported yet (raises `NotImplementedError`); control noise and wind are unchanged.
- Action: `(aileron, elevator, throttle, rudder)`, `use_rudder: false` in a config restores the original 3-dim action. `base_env.py` is a copy of `lib/base_env.py` with the 4th channel (actuator lag alpha 0.25 like the others); the observation's `rud` input reads the resulting command. Reward logic is unchanged: the rudder is not part of the action penalty.
- `train.py`: Sample Factory entry point, `.venv-sf/bin/python -m tasks.dogfight_sf_scratch.train <config>`.
  `init_from_checkpoint` is a policy **file** (`final_policy.pt` of the previous stage); every run
  writes periodic `.pt` snapshots and `final_policy.pt` into its run dir.
- `configs/stage1_*.yaml` + `run_chain.sh`: Stage 1.1 -> 1.4 (125M + 100M + 100M + 100M).
- `bot_eval.py`: every `--eval-every-steps` (default 50M) env steps the first policy snapshot past the boundary is played against the six scripted bots in a background `eval_matchups` process; one more evaluation of `final_policy.pt` at the end. Results go to `<run_dir>/bot_eval/*.json` and, with `--wandb`, to the run as `eval/*` (x axis `eval/env_steps`; `--wandb-project`, default `f16-dogfight-v2-scratch`). Sample Factory's own `--with_wandb` is not used (incompatible with the installed wandb); `train.py` initialises wandb itself.
- `legacy.py` + `observation.make_legacy_builder`: pre-v2 checkpoints (112 / 140 / 168 inputs: the original 28-dim frame, 4-frame or lag stacks; `.zip` or `.pt`, 3-dim action) as **opponents**: the env builds their original observation (`legacy_obs`, per episode in league mode) and leaves the rudder centred. Verified identical to the original env's observation (`test_legacy_builders_match_original_env`). Old policies cannot be the target: their win/defeat vs a v2 policy is its defeat/win (symmetric WEZ).
- `eval_matchups.py`: parallel fixed-opponent / scripted-bot evaluation of `.pt` policies (v2 observation only, no noise presets yet).
- `watch.py`: two v2 `.pt` policies fight in Rerun (blue = agent_1, red = the env's frozen opponent): `PATH=$PWD/.venv/bin:$PATH .venv/bin/python -m tasks.dogfight_sf_scratch.watch --blue a.pt --red b.pt`.
- `test_observation.py`: unit checks, `.venv-sf/bin/python -m tasks.dogfight_sf_scratch.test_observation [--stats]`.
