# Dogfight RL — Experiment Log

Working memory for the self-play dogfight training experiments. One section per run,
newest at the bottom.

The metric that matters most after Exp 1: not "does it ever get a kill" (it does, by
~7M steps) but **does the win rate HOLD and CLIMB past 8M** instead of decaying.
Watch `metrics/avg_tracking_time`, `rewards/wez_reward`, `rewards/victory_reward`.

Shared baseline unless noted: standard self-play (`tasks/dogfight/ppo_training.py`),
F-16, 2-agent shared-policy self-play, PPO MLP pi=[256,128,64] / vf=[256,256,128] Tanh,
gamma 0.99, frame-stack 4, 64 parallel envs, VecNormalize(norm_obs=False,
norm_reward=True, clip 10), all-1.0 `DEFAULT_REWARD_WEIGHTS` except where listed.
TensorBoard at `tasks/dogfight/tensorboard/<run_id>/`, W&B project `f16-dogfight-selfplay`.

## IMPORTANT NOTES (read before designing a run)

**2026-10-11 — unsquashed Gaussian + env clip = dead zone for action-bound rewards; the v2 chain's policies saturate the aileron and roll continuously.**
Our policy is an unsquashed Gaussian (mean + noise); the environment clips the executed action to [-1, 1]. Once a channel's *mean* leaves the bound, changing it no longer changes the executed action, so **no reward term can pull it back**: `roll_penalty` sees only the clipped aileron, `action_penalty` only its *change* (a constant full deflection is free). The mean then drifts outward unopposed. Measured on the v2 chain (Stage 1.2 final, Stage 1.4 @35M / @65M) vs the old 12.3.4 @55M, raw (unclipped) aileron mean vs the `straight` bot and full 360 deg rolls per episode:

| policy | aileron raw mean, median abs | steps with abs > 1 | abs > 2 | policy std | rolls / episode vs `straight` bot (vs 12.3.4@55M) | aileron > 0.5 at > 10k ft (vs `straight`) |
|---|---|---|---|---|---|---|
| Stage 1.2 final | 0.84 | 46% | 0% | 0.12 | 13.6 (3.5) | 72% |
| Stage 1.4 @35M | 1.54 | 80% | 4% | 0.29 | 16.7 (5.5) | 77% |
| **Stage 1.4 @65M** | **1.95** | **83%** | **46%** | 0.22 | **15.0 (5.4)** | **80%** |
| 12.3.4 @55M (old lineage) | 0.06 | 5% | 0% | 0.14 | 5.1 (3.9) | 5% |

The saturation grows during training (0.84 -> 1.54 -> 1.95) and the roll penalty stays flat (~ -16..-18 per episode for 100M steps), i.e. the policy flies bang-bang with a permanent roll, mostly at long range, even against a non-manoeuvring bot (a habit, not a tactical need). The throttle channel is saturated in every policy (mean 1.8-2.7, i.e. permanent full throttle); that one is harmless. The old 12.3.4 lineage avoided it because it was warm-started from a moderate-aileron policy; the v2 chain started cold with std 1.0. Not isolated: whether the saturation also changed the Exp 15 / Exp 16 learning speed (it is present in both A/B arms). Scripts: `tasks/dogfight_sf_scratch/` has none yet (session scratch `rolls.py`, `sat.py`); Exp 17 turns them into `behavior_check.py`.
**Same day, follow-up measurement (aileron ablation): why so much roll.** Scaling the trained policy's aileron by k (12 episodes, mixed ICs, deterministic) shows the roll is neither needed for stability nor a mere habit: k = 0.25 still flies stably and wins 92-100% vs the `straight` / `aggressive` bots, but the kill takes 70% longer (Exp 17 Stage 1.1: 501 -> 595 -> 854 steps for k = 1 / 0.5 / 0.25; Exp 15 Stage 1.4: 476 -> 490 -> 674), and with k = 0 the policy cannot aim at all (0-8% wins, crashes and timeouts). So the aileron is the pointing control and a full-rate roll-in is the fastest way to point; with `gamma` 0.99 (effective horizon ~100 steps at 15 Hz), the `time_penalty` and the dense nose-on terms, speed is worth far more than the current `roll_penalty` costs (-0.056 per step at full deflection, only beyond ~6000 ft, ~-18 per episode ~ 2% of the return). Exp 11.3/11.4 saw the same exploit (continuous barrel rolls while closing; the 10-degree-cone penalty was gamed, the distance-scaled one made the agent avoid small corrections, the 25% deadzone variant is what runs today); its effect was never measured in the log. Not explained: why the roll continues after the nose is on target (10-20 full rolls per episode).
**Planned fix: Exp 17 below (penalise the raw overshoot, option 1).** Rejected for now: a tanh-squashed policy (changes the policy class, breaks every old checkpoint) and a mean regulariser in the learner (touches Sample Factory).

---

## Exp 1 — reward + optimizer fix, cold start

- Run: `20260604_080614`
- Status: killed at **13.6M / 30M** budget
- Date: 2026-06-04

**Goal:** validate that fixing the reward gradient + optimizer makes a from-scratch
agent actually dogfight (the old 3-phase curriculum never reached the WEZ once in 245M steps).

**Config (vs the old broken baseline):**

| Knob | Value |
|---|---|
| learning_rate | 3e-4 (was 1e-5) |
| ent_coef | 0.01 (was 0.1) |
| n_epochs | 5 |
| offensive reward | range-gated, `closeness = clip((30000-dist)/24000, 0, 1)` (saturates at 6000 ft) |
| closing reward | `clip(dist_delta/80, +-0.5)` |
| WEZ gate | dist < 3000 ft AND ATA < 15 deg, hold 15 steps |
| action penalty | magnitude `-0.03*(ail^2 + elev^2)` |
| delta_energy weight | 1.0 |
| sim | 120 Hz / 8 substeps |
| num_cpus | 8 |

**Result — four phases:**

| Phase | Steps | Summary | ep_rew | crash | wez | victory |
|---|---|---|---|---|---|---|
| A | <5M | cold start, crashes every episode, learning survival | -117 | -100 | 0 | 0 |
| B | 5-7M | survival solved (crash->0 @5.77M), closing hard | +262 | -25 | 0 | 0 |
| C | 7-8M | FIRST KILLS ever (first @7.34M), peak return | **+350** | 0 | 32 | 100 |
| D | 8-13.6M | regression: kills decayed, energy-hoard/park, crashes returned | 296 | -36 | 3 | 9 |

Milestones: crash -> 0 at 5.77M; first WEZ + victory at 7.34M.

**Verdict:**
- PROVEN: the reward + optimizer fix works. From scratch: survival -> closing -> kills by 7.3M. The old curriculum never reached the WEZ in 245M steps.
- PROBLEM 1 (parking / energy-hoarding): `delta_energy` weight 1.0 (+135/ep) rewarded hoarding; offensive reward saturated at 6000 ft so there was no gradient into the WEZ. Agent parked nose-on at ~6000 ft. -> fixed in Exp 2 (A/B).
- PROBLEM 2 (no consolidation): kills peaked ~7-8M then DESTABILIZED (victory fired once at 10.5M then ~0; crashes returned, -100 in 4 of last 6 points; ep_rew drifted 350 -> 276). Likely self-play non-stationarity (shared policy, no opponent pool -> moving target). -> deferred to a later experiment (frozen-opponent league).

---

## Exp 2 — A/B reward rebalance (latest fixes), 50M

- Run: `20260604_092001`
- Status: COMPLETE @ 50.3M
- Date: 2026-06-04

**Goal:** test whether removing the parking / energy-hoard attractor (A/B) lets the
kills **consolidate past 8M** instead of regressing as in Exp 1. Isolates the A/B
effect; the opponent league is intentionally deferred to keep one variable at a time.

**Hypothesis:** with `delta_energy` cut and the offensive reward ramping all the way
into the WEZ, parking at 6000 ft is no longer reward-maximal, so the agent commits to
the kill and the win rate holds / climbs past 8M.

**Config = Exp 1 + these deltas (all committed):**

| Knob | Exp 1 | Exp 2 |
|---|---|---|
| delta_energy weight (A) | 1.0 | **0.1** |
| offensive closeness (B) | `/24000` (flat to WEZ) | `/27000` (ramps to full at ~3000 ft) |
| action penalty | magnitude | **rate-based** (taxes jitter, not sustained turns) |
| sim | 120 Hz / 8 sub | **60 Hz / 4 sub** (~1.5x faster, same decision cadence) |
| num_cpus | 8 | 10 |
| budget | 30M (killed @13.6M) | **50M** |

Unchanged from Exp 1: lr 3e-4, ent_coef 0.01, n_epochs 5, WEZ 15 deg / 15-step hold,
g_limit weight 1.0, all other weights 1.0.

**Launch:** `python -m tasks.dogfight.ppo_training`

**Watch:**
- PRIMARY: does win rate (`wez_reward` / `victory_reward`) HOLD and CLIMB past 8M? (Exp 1 decayed here)
- `avg_tracking_time` trending up (Exp 1 peaked 0.18)
- `crash_penalty` staying ~0 past 8M (Exp 1 regressed to -36)
- `delta_energy_reward` now small (cap ~+13.5/ep) and not dominating
- `avg_distance_ft` settling below 3000 ft when in the WEZ

**Decision gate:**
- Kills consolidate -> A/B was the main cause; next push harder (tighten WEZ gate 15->10 deg, or scale up).
- Still destabilizes late -> it is self-play non-stationarity -> Exp 3 = frozen-opponent pool (league).

**Result (interim @ 10.5M):**
- GOOD: survival solved faster + stable (crash -> 0 at **3.1M** vs Exp 1's 5.77M, stays 0, no crash regression). Energy hoarding eliminated (A worked: `delta_energy_reward` ~0-11 vs Exp 1's +135). `ep_rew_mean` climbing to ~200, full-length episodes.
- FLAG: **no kills yet** (wez/victory/tracking all 0) - Exp 1 had its first kill by 7.34M. Not pressing to the merge: `avg_distance_ft` oscillating 16k-48k, never near 3000 ft. Possible over-correction by B (cut medium-range pull without the close-in kill taking over).
- Watch: if still no kills by ~15-20M, B over-corrected -> restore some medium-range pull or strengthen close-in wez/offensive.

**Result (final @ 50.3M):**

| Phase | Steps | ep_rew | crash | wez | victory | avg_dist |
|---|---|---|---|---|---|---|
| Cold start | 0-2.6M | -464 | -100 | 0 | 0 | 52k-101k ft |
| Survival solved | ~5.8M | -79 | 0 | 0 | 0 | 36k ft |
| Closing learning | 8-31M | 170-280 | 0 | 0 | 0 | 33k->9k ft |
| Plateau | 31-50M | 260-370 | 0 | 0 | 0 | 9k-35k ft |
| Only WEZ touch | 46.66M | — | 0 | 30 | 0 | — |

- A fix confirmed: `delta_energy_reward` capped at 13.5/ep (vs 135 in Exp 1), energy hoarding eliminated.
- B fix over-corrected: ONE WEZ touch in 50M steps (vs first kill at 7.34M in Exp 1). The `/27000` ramp removed the medium-range gradient entirely; agent settled at 9-30k ft with no incentive to close further.
- avg_tracking_time peaked at 0.083 (8 steps) — well below the 15-step kill threshold, and only once.
- Optimizer healthy: approx_kl 0.003-0.005, explained_variance 0.99. std crept 1.01→1.26 (policy getting noisier without converging on a kill strategy).

**Hypothesis verdict: WRONG.** The offensive reward was not strong or well-shaped enough to pull the agent into kill range. Removing the medium-range gradient (B) left no incentive between 6k-30k ft. The offensive reward design needs a rethink for Exp 3.

**Verdict:** B was the bug. A (delta_energy 0.1) is a keeper. Next experiment must restore or replace the medium-range offensive pull while keeping pressure all the way into the WEZ — the B ramp needs to saturate at a closer range (e.g. restore `/24000` from Exp 1, or add a separate WEZ-proximity bonus on top).

---

## Exp 3 — restore offensive closeness to `/24000`, 50M

- Run: `20260605_053643`
- Status: STOPPED @ 13.1M / 50M
- Date: 2026-06-05

**Goal:** verify that the parking in Exp 1 was caused by `delta_energy=1.0` (now fixed at 0.1), not by the `/24000` closeness shape. Restore Exp 1's offensive gradient to get kills back, while keeping Exp 2's energy fix to prevent parking.

**Hypothesis:** with `delta_energy=0.1` removing the parking attractor, the `/24000` shape (which produced kills at 7.34M in Exp 1) will again produce kills — and this time they will be stable past 8M because the agent has no incentive to park at 6k ft.

**Config = Exp 2 + one delta:**

| Knob | Exp 2 | Exp 3 |
|---|---|---|
| offensive closeness | `/27000` (ramps to WEZ, over-corrected) | **`/24000`** (saturates at ~6k ft, Exp 1 value) |

Unchanged from Exp 2: lr 3e-4, ent_coef 0.01, n_epochs 5, delta_energy weight 0.1, rate-based action penalty, WEZ 15 deg / 15-step hold, g_limit weight 1.0, 60 Hz / 4 substeps, 10 CPUs, budget 50M.

**Watch:**
- PRIMARY: do kills appear by ~8M? (Exp 1 got first kill at 7.34M)
- Does win rate HOLD and CLIMB past 8M? (Exp 1 decayed here; Exp 2 never got kills)
- `delta_energy_reward` stays small (≤13.5/ep) — confirm parking not returning
- `avg_tracking_time` trending up and not decaying
- `crash_penalty` stays 0 past 5M

**Decision gate:**
- Kills appear and consolidate past 8M → reward shaping solved; next = scale up or tighten WEZ gate.
- Kills appear but decay again past 8M → non-stationarity is the remaining issue → Exp 4 = frozen-opponent pool (league).
- No kills by 15M → `/24000` alone is not enough; need additional WEZ-proximity signal.

**Result (final @ 13.1M):**

| Phase | Steps | ep_rew | crash | wez | victory* | avg_dist |
|---|---|---|---|---|---|---|
| Cold start | 0-4.7M | -339→-31 | -100 | 0 | 0 | noisy |
| Survival solved | ~4.7M | +10 | 0 | 0 | 0 | — |
| Closing | 4.7-8.4M | 134→274 | 0 | 0 | 0 | 36k→7.7k ft |
| First kill | **8.4M** | 274 | 0 | **18** | **100*** | 12.9k ft |
| Crash regression | 9.4-13.1M | 161→188 | -100 | 0 | 0 | 5k-23k ft |

*victory_reward logged as 0 due to logging bug (fixed in commit 8dc8095); kill confirmed via `defeat_penalty=-100` firing at same step.

- `/24000` proven correct: got a kill at 8.4M vs Exp 2's zero kills in 50M. Hypothesis partially confirmed.
- Parking eliminated: `delta_energy_reward` stayed ≤12.3/ep throughout.
- Crash regression severe and **persistent** from 9.4M to end — never self-corrected (unlike Exp 1 which oscillated). ep_len fell from 2600 → 1200 steps as crashes dominated. avg_distance at final checkpoint = 2787 ft (inside WEZ) but with crashes — agent is closing but dying in the attempt.
- Only ONE WEZ event in 13.1M steps (wez peak = 18, just 9 of 15 steps needed). Kill likely happened but is not repeatable.
- std crept 1.012→1.081 then fell to 1.063 then rose again to 1.081 — policy oscillating rather than converging.
- approx_kl stable 0.003-0.005, optimizer healthy throughout.

**Hypothesis verdict: PARTIALLY CORRECT.** `/24000` does produce kills (confirmed). But kills do NOT consolidate — the crash regression is immediate, persistent, and the single kill event was not repeated. The parking fix (delta_energy=0.1) held. The underlying instability is not parking anymore — it is self-play non-stationarity: the shared-policy opponent co-adapts to defend, forcing the attacker into increasingly dangerous maneuvers to close, resulting in crashes.

**Verdict:** Reward shaping is now adequate for the discovery phase. The consolidation failure is a structural self-play problem — a shared, constantly-updating opponent is a moving target that destabilizes co-adaptation. Exp 4 discussion pending.

---

## Exp 4 — scripted straight-flying dummy opponent, 50M

- Run: `20260607_053751`
- Status: IN PROGRESS @ **15.5M / 50M**
- Date: 2026-06-07

**Goal:** isolate whether the crash regression in Exp 1/Exp 3 is caused by self-play
non-stationarity. Replace the co-adapting shared-policy opponent with a scripted,
non-RL opponent that flies straight and level and never evades. Only agent_1 is an RL
agent; agent_2 is a simulated body whose transitions never reach SB3 (no behavioral
cloning). If kills consolidate against a fixed target, the instability was the moving
target; if they still decay/crash, the cause is elsewhere (energy/geometry).

**Hypothesis:** the crash regression is caused by the opponent co-adapting to defend
(defensive breaks force the attacker into low-altitude pursuit geometry). Against a
static straight-and-level target that never evades, the attacker will learn a stable,
repeatable kill strategy — kills appear early AND consolidate past 8M instead of
regressing into crashes.

**Config = Exp 3 + one structural change:**

| Knob | Exp 3 | Exp 4 |
|---|---|---|
| Opponent | shared-policy self-play (co-adapts) | **scripted dummy** (straight-and-level autopilot, never updates) |
| RL agents | 2 (both update, shared policy) | **1** (agent_1 only; agent_2 not in rollout buffer) |
| Behavioral cloning | n/a | eliminated (agent_2 dropped from `possible_agents`) |

Implementation: `BaseEnv` gains a `sim_agents` list (bodies to simulate) separate from
`possible_agents` (RL agents exposed to SB3). In dummy mode agent_2 stays in `sim_agents`
(its FDM runs) but is removed from `possible_agents`. A small stability-augmentation
autopilot (`_drive_scripted_opponent`: roll-hold + yaw-damp + altitude-hold + ~350 kt
speed-hold) keeps it wings-level and level — needed because the open-loop F16 FDM is
laterally unstable and a fixed control diverges into the ground. Validated crash-free,
<4 deg roll, <7 deg heading drift over 30 random-IC 180 s episodes.

Unchanged from Exp 3: offensive closeness `/24000`, delta_energy weight 0.1, lr 3e-4,
ent_coef 0.01, n_epochs 5, rate-based action penalty, WEZ 15 deg / 15-step hold, g_limit
weight 1.0, 60 Hz / 4 substeps, 64 parallel envs, budget 50M.

**Launch:** `python -m tasks.dogfight.ppo_training`

**Watch:**
- PRIMARY: do kills appear AND consolidate past 8M without crashing? (Exp 3 crashed from 9.4M onward)
- `victory_reward` trending up over time (now logged correctly via the record_mean fix)
- `crash_penalty` staying ~0 past the survival phase
- `avg_tracking_time` climbing steadily — not a single spike then zero
- `avg_distance_ft` settling below 3000 ft when in the WEZ

**Decision gate:**
- Kills consolidate → non-stationarity was the root cause → Exp 5 = frozen-checkpoint opponent pool / league for a realistic adversary.
- Kills appear but still crash → crash is not from co-adaptation; root cause elsewhere (energy management, approach geometry) → investigate via rollout debugger.
- No kills by 15M → dummy too easy to exploit a degenerate strategy, or the target's altitude wander matters → step up to a frozen-checkpoint opponent.

**Result (interim @ 15.5M):**

| Phase | Steps | ep_rew | crash_penalty | victory_reward | avg_dist_ft |
|---|---|---|---|---|---|
| Cold start | 0-3.4M | -331 → -673 | -97 → -1 | 0 | 49k-63k |
| Survival solved | ~3.4M | -642 | ~-1 | 0 | 61k |
| Short regression | 4.9-5.7M | -340 | -50 → -61 | 0 | 48k |
| Closing starts | 6.5-8.9M | -138 → +220 | -18 → -1 | 0 | 42k → 36k |
| Kills appear | 8.9M+ | 156 → 560 | -1 → -23 | 0 → 2.9 | 29k-37k |
| Current | 15.5M | 490 | -6 to -15 | 0 → 2.0 (oscillating) | 28-32k |

Key observations:

- **Crash regression eliminated.** No catastrophic persistent crash regression as in Exp 3. Crash_penalty oscillates -6 to -23 (intermittent) but never returns to -100 sustained. Exp 3 was stuck at -100 from 9.4M onward; Exp 4 is not.
- **Kills appear repeatedly from 8.9M.** victory_reward has fired in most evaluation windows since 8.9M (0 → 1.0 → 2.6 → 0.9 → 2.9 → 1.9 → 2.0). This is structurally different from Exp 3's single kill followed by immediate crash regression.
- **ep_rew_mean climbing strongly:** -673 (bottom) → +580 (latest), with a strong trend since 13.6M. No collapse like Exp 1/3.
- **Kills not consolidating yet.** `avg_tracking_time` peaked at 0.155 @ 9.7M but mostly oscillates near 0.001. `avg_distance_ft` plateauing at 28-32k ft — well above the 3000 ft WEZ threshold. The agent gets occasional WEZ touches but is not driving them into a repeatable strategy.
- **Geometry-farming pattern likely.** `offensive_reward` = 393 is huge (agent is nose-on at medium range) but `avg_distance_ft` is stuck at ~30k ft. The agent earns near-maximum offensive_reward at 30k ft without needing to close further — no strong gradient from 30k ft into WEZ.
- `defeat_penalty` = 0.0 throughout — confirms no behavioral cloning from the scripted opponent.
- Optimizer healthy: approx_kl 0.003-0.004, explained_variance 0.98, std 1.088→1.102 (slowly creeping, not diverging).

**Hypothesis status (interim): PARTIALLY SUPPORTED.** The crash regression is gone (primary goal confirmed). Kills appear and persist rather than collapsing immediately. But kills are not consolidating into a reliable strategy — `avg_tracking_time` is not climbing, and distance is plateauing at 30k ft rather than inside the WEZ. This suggests a second bottleneck: geometry-farming at medium range is more reward-efficient than committing to <3000 ft.

**Next decision point @ ~25-30M:** watch whether `avg_tracking_time` begins a sustained climb. If geometry-farming persists, Exp 5 should reweight: strengthen WEZ-proximity / victory signal, or make offensive_reward pay only inside a closer gate (e.g. < 15k ft) to remove the medium-range farming attractor.

---

## Exp 5 — widen offensive gate outer boundary 30k -> 50k ft

- Run: `20260623_153035`
- Status: IN PROGRESS @ **38.0M / 50M**
- Date: 2026-06-23

**Goal:** fix the plateau seen in Exp 4, where the agent stalled at 28-32k ft instead
of closing into the WEZ. The offensive reward's range gate started at 30,000 ft, so at
the agent's operating distance `closeness` was only ~0.07-0.08 — almost no gradient to
climb. Widen the gate so real slope exists at the distance the agent already occupies.

**Hypothesis:** the Exp 4 plateau was caused by the gate boundary sitting too close to
the agent's spawn/operating range, not by the reward shape itself. With the gate opened
to 50,000 ft (roughly matching spawn separation), the agent will feel pull from spawn
onward and continue closing past 20-30k ft instead of farming reward at medium range —
`avg_distance_ft` should keep dropping past 20M steps and `avg_tracking_time` should
start a sustained climb, instead of flattening like Exp 4.

**Config = Exp 4 + one delta:**

| Knob | Exp 4 | Exp 5 |
|---|---|---|
| Offensive gate outer boundary | 30,000 ft | **50,000 ft** |
| Offensive gate inner boundary (saturation) | 6,000 ft | 6,000 ft (unchanged) |
| Formula | `clip((30000-dist)/24000, 0, 1)` | `clip((50000-dist)/44000, 0, 1)` |

Unchanged from Exp 4: scripted straight-flying dummy opponent (`agent_2` not in
`possible_agents`), delta_energy weight 0.1, lr 3e-4, ent_coef 0.01, n_epochs 5,
rate-based action penalty, WEZ 15 deg / 15-step hold, g_limit weight 1.0, 60 Hz / 4
substeps, 64 parallel envs, budget 50M.

Why not Exp 2's `/27000` fix (saturate closer instead): the bug is not where the gate
saturates, it's where it starts — `/24000` and `/27000` give nearly identical closeness
(~0.07-0.08) at the Exp 4 plateau distance. Moving the outer boundary out is what adds
real gradient there.

**Launch:** `python -m tasks.dogfight.ppo_training`

**Watch:**
- PRIMARY: does `avg_distance_ft` keep dropping past 20-30M instead of plateauing at 28-32k ft like Exp 4?
- `avg_tracking_time` trending up sustained, not a single spike then zero
- `crash_penalty` staying low — confirm the steeper close-range gradient doesn't reintroduce aggressive/fatal approach geometry
- `victory_reward` / `wez_reward` climbing in frequency, not just appearing once

**Decision gate:**
- Distance keeps dropping and tracking_time climbs → gate-boundary fix confirmed → scale up or tighten WEZ gate next.
- Still plateaus, just at a different distance → offensive reward shape isn't enough pull near the WEZ → needs a dedicated WEZ-proximity stepping-stone bonus.
- New crash regression appears → steeper close-range gradient is forcing overly aggressive terminal approach geometry → investigate via rollout debugger.

**Result (interim @ 38.0M):**

| Phase | Steps | ep_rew | crash_penalty | victory_reward | avg_dist_ft | tracking_time |
|---|---|---|---|---|---|---|
| Cold start | 0-9.7M | -302 → -619 → +48 | -99 → -8 | 0 | 41k-68k | 0 |
| Survival solved, closing | 12-16.8M | -1.6 → 347 | ~0 | 0 → 0.92 | 52k → 44k | 0 → 0.0005 |
| Kills begin, sustained | 19-28.6M | 491 → 363 | ~0 | 0 → 0.95 → 1.74 | 39k-43k | 0 → 0.0015 |
| Breakout | 31-38M | **799 → 865** | ~0 (-2.7 worst) | **1.79 → 5.36** | 32k-38k | 0.002 → **0.0063** |

Key observations:

- **Hypothesis confirmed.** `avg_distance_ft` did not plateau like Exp 4 — it kept dropping past 20-30M (41k → 32-38k ft) and `ep_rew_mean` broke sharply upward at 31M (363 → 799), the inflection the gate-boundary fix was meant to produce.
- **victory_reward and wez_reward are climbing steadily, not spiking once and dying.** victory_reward: 0 → 0.92 → 0.95 → 1.74 → 1.79 → 2.52 → 4.63 → **5.36** (latest). This is the first run where the win signal trends monotonically upward instead of oscillating (Exp 4) or never appearing (Exp 2).
- **avg_tracking_time is also a sustained climb** (0 → 0.0063), still small in absolute terms but consistently increasing every checkpoint since 28.6M — unlike Exp 4's single 0.155 spike surrounded by near-zero noise.
- **No crash regression.** `crash_penalty` stays at/near 0 throughout; worst dip is -8 (transient), nothing like Exp 1/3's sustained -100.
- **distance_reward flips positive at 31M** (-56 → +73 → +105 → +19 → +155) — confirms the agent is now net-closing distance rather than oscillating in and out of range.
- `offensive_reward` roughly doubled at the same inflection point (351 → 630), consistent with the agent now operating much closer to the WEZ where `closeness` is high.
- `defeat_penalty` = 0 throughout — no behavioral cloning, as expected (dummy opponent).
- Optimizer: explained_variance stays high (0.98-0.99), approx_kl stable (0.003-0.005) — healthy. `std` is creeping up faster than prior experiments (1.01 → 1.35), worth watching but not yet destabilizing given explained_variance hasn't dropped.

**Verdict (interim): hypothesis strongly supported.** Widening the offensive gate's outer boundary from 30k to 50k ft gave the agent real gradient at its operating distance, and it broke through the Exp 4 plateau — both the win signal and the closing distance are now trending in the right direction at the same time, which no prior experiment achieved simultaneously. Let it finish to 50M to confirm the breakout holds rather than regressing like Exp 1/3 did late in training.

---

## Exp 6 — ReLU activation function, 250M budget

- Run: `20260626_232409`
- Status: IN PROGRESS @ **121.5M / 250M**
- Date: 2026-06-26

**Goal:** test whether replacing Tanh activation with ReLU in the policy/value MLP leads to faster kill consolidation. ReLU avoids vanishing gradients and may allow the network to represent more complex maneuver geometry, especially with deeper layers (pi=[256,128,64]).

**Hypothesis:** ReLU's unbounded activations allow stronger gradient flow through deeper layers, letting the policy converge on a kill strategy faster and at higher quality than Tanh. Win rate should climb earlier and plateau higher than Exp 5.

**Config = Exp 5 + two deltas:**

| Knob | Exp 5 | Exp 6 |
|---|---|---|
| Activation function | `torch.nn.Tanh` | **`torch.nn.ReLU`** |
| Budget | 50M | **250M** |

Unchanged from Exp 5: offensive gate `clip((50000-dist)/44000, 0, 1)`, delta_energy weight 0.1, scripted dummy opponent, lr 3e-4, ent_coef 0.01, n_epochs 5, batch_size 16384, rate-based action penalty, WEZ 15 deg / 15-step hold, g_limit weight 1.0, 60 Hz / 4 substeps, 64 parallel envs.

(Short aborted run `20260626_231132` from same date, killed at 1.77M steps — not a separate experiment.)

**Result (interim @ 121.5M):**

| Phase | Steps | ep_rew | crash_penalty | victory_reward | ep_len_mean | avg_dist_ft |
|---|---|---|---|---|---|---|
| Cold start | 0-10M | -318 → +57 | -98 → -38 | 0 | 745 → 2157 | 44k → 38k |
| Kills appear | ~20M | 793 | -25 | 2.3 | 2306 | 32k |
| Rapid kill consolidation | 20-40M | 793 → 1504 | -25 → -3 | 2.3 → **50.8** | 2306 → 2270 | 32k → 18k |
| Win rate plateau | 40-121.5M | 1504 → 1295 | ~0 (from ~70M) | **50 → 97 → 89** | 2270 → **1620** (falling) | 18-22k |

Key observations:

- **Highest win rate ever recorded.** `victory_reward` climbed from 0 → 51 (40M) → 97 (80M) → ~90 (100-121M). This is the first run where wins are near-certain per episode, not a sparse occasional event.
- **avg_tracking_time sustained at 0.10-0.11 from 80M** — also the highest and most stable seen. Exp 5 peaked at 0.006; this run maintains 10× that for 40M+ steps.
- **ep_len_mean falling from 30M onward (2357 → 1620)** — shorter episodes reflect the agent winning faster, not dying. Confirms kills, not crashes, drive episode termination.
- **avg_distance dropped to 18-22k ft from 80M** — agent operates significantly closer than Exp 5 (32-38k ft), suggesting it learned a more direct approach.
- **crash_penalty slow to resolve** — still -38 at 10M, -15 at 30M, not fully cleared until ~70M (vs Exp 4/5's ~5M). ReLU may slow survival learning initially by making early gradients noisier.
- **`defeat_penalty` = 0 throughout** — no behavioral cloning, dummy opponent confirmed.
- **MAJOR CONCERN — `train/std` explosion:** 1.01 (0M) → 1.39 (40M) → 1.93 (60M) → 2.88 (80M) → 4.55 (100M) → 7.63 (120M) and **still climbing steeply with no sign of leveling**. ReLU's unbounded activations amplify the entropy gradient from `ent_coef=0.01`, driving log_std without limit. At std=7.77, the action distribution is effectively covering the entire action space — the agent wins because the dummy target is static and exploitable, not because it has refined control. This strategy will almost certainly not generalize to an adaptive opponent.
- Optimizer otherwise healthy: approx_kl stable (0.003-0.007), explained_variance 0.98-0.99 throughout — critic still fits returns accurately despite the action noise explosion.

**Hypothesis verdict (interim): PARTIALLY CONFIRMED with a critical caveat.** ReLU does produce faster and higher kill consolidation than Tanh (Exp 5) — `victory_reward` reached 50 by 40M vs Exp 5's 5.4 at 38M. But the std explosion is a structural problem with ReLU + ent_coef: the win rate may be inflated by increasingly random extreme actions that exploit a static target, not learned skill. The policy is likely not solving the task — it may be exploiting it. This will become visible once the opponent adapts.

**Next decision point @ ~150-200M:** if std continues growing past 10+ with no plateau while victory_reward holds, the policy has converged on a degenerate random-but-aggressive strategy. Primary consideration for Exp 7: either keep ReLU and reduce `ent_coef` to control the std explosion, or revert to Tanh and carry forward the gate-boundary fix from Exp 5 as the confirmed effective change.

**Update (2026-07-12) — this run was never committed to git.** Exp 6 was launched with uncommitted local edits (activation Tanh→ReLU, `total_timesteps` 50M→250M) on top of commit `4a1d205`, then abandoned without a dedicated commit. A later commit (`3650582`, "chore: smaller model + tanh activation") separately and silently changed `action_penalty` (1.0→0.0), `victory_reward` weight (1.0→50.0, later →300.0), `wez_reward` (1.0→5.0, later →50.0), and `ent_coef` (0.01→0.005) — none of this was Exp 6's doing or intent, but the two got conflated when comparing the in-flight `current` lineage against this entry.

To disentangle this, `tasks/dogfight/experiment_config.py` + `tasks/dogfight/configs/*.yaml` were built (config isolation from training infra — see `refactor: isolate dogfight experiment config from training infra into yaml files`), and `configs/exp6_repro.yaml` reproduces this run's exact original values (reward weights all 1.0 except `delta_energy_reward=0.1`, offensive gate `/24000`, ReLU, `net_arch` pi=[256,128,64]/vf=[256,256,128], `ent_coef=0.01`, `num_vec_envs=64`, sourced from `4a1d205`).

**Reproduction result (run `20260712_163250`, stopped @ 80.5M/250M to free resources for Exp 7.1):**

| Step | train/std | victory_reward | ep_rew_mean | avg_tracking_time |
|---|---|---|---|---|
| 9.7M | 1.005 | 0.93 | — | 0.008 |
| 23.6M | 1.079 | 6.80 | — | 0.006 |
| 33.0M | 1.165 | 66.40 | — | 0.064 |
| 46.9M | 1.399 | 81.88 | ~1150 | 0.090 |
| 54.5M | 1.617 | 87.95 | ~1071 (peak, starting to decline) | 0.094-0.115 |
| 76.5M | 2.568 | 91.85 | ~1026-1076 (declining) | 0.106-0.115 (stalled) |
| 80.5M (final) | **2.805** | 92.18 | **987 (clearly declining)** | 0.108 (still stalled) |

- **Confirms the std explosion is real and reproducible even with `action_penalty` active** (weight 1.0, unlike the drifted `current` lineage's 0.0) — it climbs slower than the unbounded `current` lineage (which hit std=40 by 220M) but the trajectory through 80M tracks the original Exp 6 numbers closely (e.g. std=2.57-2.81 here at 76.5-80.5M vs original Exp 6's 2.88 at 80M) — so `action_penalty` alone slows but does not stop the runaway.
- **First kills appeared at std≈1.04-1.08** (9.7-19M), essentially at the initial default — the entropy-driven growth from ~1.1 onward contributed nothing to the actual discovery, it happened afterward as a side effect.
- **`ep_rew_mean` peaked ~46-54M then started declining** while `victory_reward` kept inching up toward a ceiling (~91-92%) and `avg_tracking_time`'s growth rate visibly stalled at the same point std's growth rate accelerated — consistent with noise eroding the precision-sensitive WEZ hold rather than aiding discovery, once the coarse (offensive/distance) reward components had already saturated.
- Reward-component breakdown at 50M: `action_penalty` is only **~4.5%** of `ep_rew_mean` (offensive_reward + distance_reward together are **~87%**) — the dummy opponent never evades, so coarse geometry reward doesn't punish imprecision, leaving `action_penalty` as a weak, quadratic-but-small counterweight to the entropy bonus's constant pull.

**Verdict:** the root cause of the `current` lineage's catastrophic std=40 explosion was `action_penalty=0`, not ReLU (confirmed — this reproduction never approaches that scale). But `action_penalty=1.0` alone is insufficient to fully prevent the runaway over a long horizon; it only slows it. → Exp 7.1.

---

## Exp 7.1 — remove entropy bonus entirely (`ent_coef=0`), 250M budget

- Run: `20260712_232645`
- Status: IN PROGRESS @ **110.9M / 250M**
- Date: 2026-07-12

**Goal:** test whether removing the entropy bonus entirely (rather than raising
`action_penalty`, which was deliberately left unmodified in the Exp 6 reproduction
above to keep it faithful) is sufficient to stop the `train/std` runaway seen in the
Exp 6 reproduction, without sacrificing the early discovery that already happened near
baseline std.

**Hypothesis:** the entropy bonus (`ent_coef=0.01`) applies a constant,
state-independent upward gradient on `log_std`, opposed only by the quadratic
`action_penalty` cost — which the Exp 6 reproduction showed is just ~4.5% of total
episode reward and therefore too weak to fully counteract it over a long horizon.
Since PPO's Gaussian policy is stochastic by construction (`log_std_init=0` →
`std=1.0` by default) and the reproduction's own data shows first kills appeared at
`std≈1.04-1.08` — essentially the starting value, before any entropy-driven growth —
the entropy bonus itself does not appear necessary for discovery here; the dense
offensive/distance reward already provides enough gradient. Setting `ent_coef=0`
should stop the *unbounded growth* of `std` (high confidence — removes the only
constant upward pressure). It is less certain whether this alone drives `std` back
down toward a tight/precise regime, since `action_penalty` provides only weak
downward pressure — `std` may simply plateau rather than shrink. This run tests the
first, higher-confidence claim; a follow-up (raising `action_penalty`, tested
separately to preserve one-variable-at-a-time attribution) would address the second
if needed.

**Config = Exp 6 reproduction (`configs/exp6_repro.yaml`) + one delta:**

| Knob | Exp 6 repro | Exp 7.1 |
|---|---|---|
| `ent_coef` | 0.01 | **0.0** |

Unchanged: reward weights (all 1.0 except `delta_energy_reward=0.1`), offensive gate
`/24000` (outer=30000, span=24000), ReLU, `net_arch` pi=[256,128,64]/vf=[256,256,128],
`lr=3e-4`, `num_vec_envs=64`, `dummy_opponent=True`, `stack_size=4`,
`total_timesteps=250_000_000`. This is a **fresh cold-start run**, not a resume of the
Exp 6 reproduction's checkpoint — it tests "what if entropy bonus were never added"
rather than "can an already-noisy policy recover once entropy is removed."

**Launch:** `python -m tasks.dogfight.ppo_training exp7_1_no_entropy --num-cpus 10`

**Watch:**
- PRIMARY: does `train/std` stop climbing / plateau, instead of the steady
  accelerating growth seen in the Exp 6 reproduction (1.0→2.8 by 80M)?
- Do kills still appear on a similar timeline (~9-20M, per the reproduction) despite
  no entropy bonus — confirms discovery doesn't depend on entropy-driven exploration?
- `avg_tracking_time` — does its growth continue past where it stalled in the
  reproduction (~0.10 from 50M onward), now that std isn't climbing?
- `rollout/ep_rew_mean` — does it avoid the decline seen in the reproduction from ~50M
  onward?

**Decision gate:**
- `std` plateaus low and `ep_rew_mean`/`avg_tracking_time` keep climbing past where the
  reproduction stalled → `ent_coef=0` alone is sufficient, no need to touch
  `action_penalty`.
- `std` plateaus but at a still-elevated, jittery level and `avg_tracking_time` still
  stalls → entropy wasn't the only issue; a follow-up raising `action_penalty` weight
  (tested alone, on top of `ent_coef=0`) is needed next.
- Kills are meaningfully delayed past ~20M → entropy bonus was more load-bearing for
  discovery than the reproduction's data suggested; reconsider a small nonzero
  `ent_coef` with a decay schedule instead of a hard 0.

**Result (interim @ 124.3M, still running):**

| Metric | Exp 7.1 @ 124.3M | Exp 6 repro plateau (~80M) |
|---|---|---|
| `train/std` | **0.140** (plateaued, ~stable since ~100M) | 2.80 (still climbing) |
| `rewards/victory_reward` | **~96** | ~92 (approaching ceiling) |
| `metrics/avg_tracking_time` | **0.116** | ~0.10-0.11 (stalled) |
| `rollout/ep_rew_mean` | **~1044** | ~987, declining |
| `rewards/crash_penalty` | -0.5 | ~-1 |
| `rewards/action_penalty` | -6 (small) | -50 |

**Hypothesis status: CONFIRMED for the runaway (`std` collapsed to 0.14 and stayed
there), but a second, separate problem surfaced that `ent_coef=0` does *not* fix —
mean-action jitter.**

**Jitter check (`/rollout-debug`, `--dummy --gate-outer 30000 --gate-span 24000`,
deterministic):** compared checkpoints at 50M (`std=0.295`) and 115M (`std=0.148`) on
the raw per-step action-delta magnitude (back-computed from `action_penalty`) and the
resulting roll-angle wobble:

| Metric | 50M (std=0.295) | 115M (std=0.148) |
|---|---|---|
| action delta magnitude, mean | 0.259 | **0.350** (up) |
| `action_penalty`/step | -0.0031 | **-0.0060** (~2x worse) |
| roll_deg step-to-step \|Δ\|, mean | 3.68° | **4.84°** (up) |
| roll_deg \|Δ\|, p90 | 7.15° | **8.69°** (up) |

Despite `std` halving between these checkpoints, jitter (both the raw commanded-action
delta and the resulting physical roll wobble) got **worse, not better** —
`std` (sampling noise) and mean-policy smoothness are governed by separate mechanisms:
only `action_penalty` (weight 1.0, ~4.5% of total reward — see Exp 6 repro update
above) opposes jitter, and that clearly isn't enough on its own. This matches the
theoretical concern raised before launch (see "Hypothesis" above) but is stronger than
expected: jitter didn't even plateau, it trended the wrong way over 65M steps.

**Deterministic win rate (`tasks/dogfight/eval_winrate.py`, new utility — see below):**
500 episodes @ 115M checkpoint, `deterministic=True`:

| Outcome | Count | % |
|---|---|---|
| victory | 492 | **98.4%** |
| crash | 4 | 0.8% |
| out_of_bounds | 0 | 0.0% |
| truncation | 4 | 0.8% |

Near-perfect against the static dummy despite the jitter — consistent with the Exp 6
repro read that coarse offensive/distance reward (not fine control) is what wins
against a non-evading target; jitter doesn't cost enough win-rate here to be
self-correcting through training.

**Tooling note:** building the win-rate evaluator surfaced a real bug in both it and
the pre-existing `rollout_debug.py` — outcome classification (win/crash/out_of_bounds)
read `reward_components` off the same step the vec-env reports `done=True`, but that
step's `reward_components` is unreliable (sometimes absent, sometimes a *live reference*
to the env's internal dict that `_task_reset()` zeroes in place right after — a classic
mutable-aliasing bug, only visible with `num_cpus=1`, no IPC copy). Both scripts were
silently reporting every win as `truncation`. Fixed by buffering the last real (copied,
not aliased) `reward_components` from the step *before* `done`.

**Verdict:** `ent_coef=0` is confirmed as the fix for the entropy-driven runaway and
should replace `ent_coef=0.01` going forward — no decay schedule needed. But it does
**not** address jitter/mean-policy smoothness; that's `action_penalty`'s job alone, and
weight 1.0 is insufficient (jitter trending up, not down, over training). → Exp 7.2:
raise `action_penalty` on top of `ent_coef=0`, tested as a single isolated variable per
the project's one-variable-at-a-time convention.

---

## Exp 7.2 — raise `action_penalty` weight to 3.0, 250M budget

- Run: `20260713_090942`
- Status: RUNNING @ ~76.5M / 250M (resumed via `cont_train.py` after Exp 7.3p)
- Date: 2026-07-13

**Goal:** test whether tripling `action_penalty`'s weight gives it enough leverage to
actually suppress mean-policy jitter, now that `ent_coef=0` (Exp 7.1) has removed the
competing entropy-driven pressure that was previously growing `std` unboundedly.

**Hypothesis:** Exp 7.1 showed `action_penalty` at weight 1.0 was only ~4.5% of total
episode reward and, measured directly via `/rollout-debug` on 50M vs 115M checkpoints,
jitter got *worse* over training (action delta magnitude 0.259→0.350, roll_deg
step-to-step |delta| mean 3.68°→4.84°) despite `std` collapsing — confirming
`action_penalty` alone at that weight is too weak to shape mean-policy smoothness, a
mechanism entirely separate from `ent_coef`/`std`. Tripling the weight to 3.0 should
raise its share of total reward roughly proportionally (toward ~13-15%, still not
dominant but a meaningful multiple), giving the policy gradient real incentive to
smooth its control outputs. Expected: action-delta magnitude and roll-angle wobble
should trend down (not up) between early and late checkpoints, unlike Exp 7.1. Risk:
too strong a penalty could suppress the sharp corrections needed for tight WEZ tracking
— `metrics/avg_tracking_time` and the deterministic win rate (currently 98.4% in
Exp 7.1) should be watched for regression, not just jitter metrics in isolation.

**Config = Exp 7.1 (`configs/exp7_1_no_entropy.yaml`) + one delta:**

| Knob | Exp 7.1 | Exp 7.2 |
|---|---|---|
| `action_penalty` weight | 1.0 | **3.0** |

Unchanged: `ent_coef=0.0`, offensive gate `/24000`, ReLU, `net_arch`
pi=[256,128,64]/vf=[256,256,128], `lr=3e-4`, `num_vec_envs=64`, `dummy_opponent=True`,
`stack_size=4`, `total_timesteps=250_000_000`. Fresh cold-start run (not a resume of
Exp 7.1's checkpoint), to isolate `action_penalty` as the only variable relative to
Exp 7.1's own from-scratch trajectory.

**Launch:** `python -m tasks.dogfight.ppo_training exp7_2_action_penalty3 --num-cpus 10`

**Watch:**
- PRIMARY: `/rollout-debug` jitter comparison (early vs late checkpoint) — does action
  delta magnitude / roll wobble trend down instead of up?
- `train/std` — should behave similarly to Exp 7.1 (collapse and plateau low), since
  `ent_coef=0` is unchanged; a meaningful difference here would suggest interaction
  effects between `action_penalty` and `std` beyond what's expected.
- `metrics/avg_tracking_time` and deterministic win rate (`eval_winrate.py`) — must not
  regress materially below Exp 7.1's 98.4%, or the penalty is too aggressive.
- Kill timeline — should stay similar to Exp 7.1's (~9-20M for first kills); a
  meaningful delay would suggest the penalty is now suppressing useful maneuvering.

**Decision gate:**
- Jitter trends down, win rate holds ~98% → `action_penalty=3.0` becomes the new
  recommended default; consider this the closing experiment in this chain.
- Jitter improves but win rate drops noticeably → find a middle weight (e.g. 2.0)
  in a follow-up.
- Jitter unchanged even at 3.0 → the penalty's *shape* (quadratic on raw delta), not
  just its weight, may be the limiting factor; would need a structural reward-logic
  change, out of scope for a config-only experiment.

**Result (interim @ 24.6M, paused to run Exp 7.3p):**

| Step | train/std | action_penalty | victory_reward | avg_tracking_time | ep_rew_mean |
|---|---|---|---|---|---|
| 0.5M | 0.995 | -155.6 | 0.00 | 0.0000 | -443.7 |
| 4.5M | 0.824 | -205.9 | 0.00 | 0.0000 | -662.0 |
| 8.7M | 0.689 | -94.4 | 0.00 | 0.0000 | -221.1 |
| 12.6M | 0.609 | -53.7 | 0.00 | 0.0000 | -70.1 |
| 16.8M | 0.538 | -53.0 | 1.82 | 0.0035 | 302.8 |
| 20.7M | 0.480 | -56.8 | 5.50 | 0.0035 | 687.4 |
| 24.6M | **0.435** | -47.4 | 10.09 | 0.0102 | 740.4 |

`train/std` is declining faster here than in Exp 7.1 at the same step count (0.44 here
vs Exp 7.1 was still near 1.0-1.05 around this point) — the tripled `action_penalty`
appears to be a stronger downward force on `std` in addition to its intended effect on
jitter, consistent with it now being a much larger fraction of total reward. First
kills appeared ~16.8M, in line with Exp 7.1's ~9-20M timeline — no meaningful discovery
delay so far. Too early to call the jitter-trend or win-rate decision gates; paused
here (not stopped for cause) to run Exp 7.3p, will resume from this checkpoint.

**Update (2026-07-14, resumed run @ ~76.5M):**

| Step | train/std | action_penalty | victory_reward | wez_reward | crash_penalty | ep_rew_mean | offensive_reward | avg_distance_ft |
|---|---|---|---|---|---|---|---|---|
| 5.0M | 0.803 | -192.6 | 0.00 | 0.00 | 0.00 | -501.9 | 43.1 | 57035 |
| 10.0M | 0.660 | -90.8 | 0.00 | 0.00 | -15.5 | 8.3 | 157.8 | 38229 |
| 25.0M | 0.433 | -48.2 | 14.9 | 5.8 | -15.8 | 824.4 | 535.4 | 23953 |
| 39.9M | 0.315 | -21.0 | 70.1 | 27.1 | -0.7 | **1215.7** | **671.3** | 19900 |
| 55.1M | 0.252 | -12.1 | 87.2 | 31.0 | -1.3 | 1143.3 | 592.4 | 21203 |
| 65.1M | 0.222 | -8.9 | 91.3 | 30.8 | -0.6 | 1116.4 | 596.2 | 19810 |
| 76.1M | 0.197 | -7.7 | 92.0 | 31.7 | 0.0 | 1137.0 | 596.9 | 19419 |

`train/std` keeps declining monotonically (never plateaued like Exp 7.1's ~0.14-0.15) —
still shrinking at 76M (0.252→0.222→0.197 over the last 21M steps), consistent with the
tripled `action_penalty` continuing to out-compete the now-tiny residual noise. Learning
signals (`victory_reward`, `wez_reward`) climb steadily and plateau from ~55M onward;
`crash_penalty` reaches ~0 by 76M (crashes effectively eliminated, vs still -15 around
10-25M). Curiously, `ep_rew_mean` and `offensive_reward` **peak at ~40M and then dip
~6-8% into a lower plateau** for the rest of the run (1215.7→~1100-1145;
671.3→~590-600) — coincides with the same window `crash_penalty` bottoms out, consistent
with the policy trading a sliver of offensive aggression for near-zero crash rate; net
effect looks neutral-to-positive (victory/WEZ reward unaffected) but the raw reward
curve alone is not monotonic here.

`/rollout-debug` jitter comparison, 40M (peak) vs 76.5M (current), dummy/straight
opponent, deterministic, single episode each:

| Metric | 40M | 76.5M |
|---|---|---|
| Episode length | 2376 steps | 991 steps (much faster win) |
| Outcome | agent_1_wins | agent_1_wins |
| roll_deg step-to-step \|Δ\| mean | 3.05° | 4.67° |
| **frac of steps with \|Δroll\| < 1° (micro-jitter)** | **32.3%** | **11.6%** |
| frac of steps with \|Δroll\| ≥ 5° (deliberate maneuvering) | 22.3% | 39.1% |
| direction-reversal rate (oscillation signature) | 0.056 | 0.068 |

The naive step-to-step \|Δroll\| mean is a misleading single number here — it rose
because *deliberate, large* maneuvers became more frequent (faster, more decisive kills:
991 vs 2376 steps to win), not because of noisier control. Splitting by magnitude shows
the opposite of what the raw mean suggests: the fraction of steps sitting in true
micro-jitter territory (<1° roll change — idle high-frequency noise) **dropped from
32% to 12%**, while the reversal rate (the actual oscillation/back-and-forth signature)
stayed flat (0.056→0.068) rather than climbing — i.e. the policy is making fewer, bigger,
more committed control moves, not chattering. This matches the qualitative Rerun
observation (micro-jitter visibly gone at the later checkpoint) and **reverses the
concern raised in the Exp 7.1 write-up** — `action_penalty=3.0` does appear to suppress
the original micro-jitter failure mode; it just doesn't (and isn't meant to) suppress
large intentional maneuvering, which the raw mean-delta metric couldn't distinguish.

**Deterministic win rate (`eval_winrate.py`, 500 episodes @ ~80M checkpoint,
`ppo_dogfight_79996160_steps`, vs `straight`):**

| Outcome | Count | % |
|---|---|---|
| victory | 438 | **87.6%** |
| crash | 29 | 5.8% |
| out_of_bounds | 0 | 0.0% |
| truncation | 33 | 6.6% |

vs Exp 7.1 baseline (115M, `action_penalty=1.0`): 98.4% victory, 0.8% crash,
0.8% truncation.

**Final verdict:** mixed result, falls into the second decision-gate branch. Micro-jitter
did improve as hypothesized (fraction of idle <1° roll steps 32%→12%, reversal rate flat)
— the original jitter-suppression goal was met. But win rate dropped **~11 points**
(98.4%→87.6%) with crash rate up 7x (0.8%→5.8%) and truncation up 8x (0.8%→6.6%) —
`action_penalty=3.0` is too aggressive and measurably costs combat effectiveness, likely
by taxing some of the sharp corrections needed for tight WEZ tracking/crash recovery,
not just idle noise. **`action_penalty=3.0` is not adopted as the new default.** Per the
pre-registered decision gate, this motivates a middle-weight follow-up (e.g. `2.0`) to
find a point that keeps the jitter win without this win-rate cost — not yet scheduled,
recorded here so it isn't lost. Exp 7.3p (below) is built on **Exp 7.1's** validated
config (`action_penalty=1.0`), not this run's, since 7.2's higher weight is now known to
regress win rate and shouldn't be baked into an unrelated performance experiment.

---

## Exp 7.3p — scale `num_vec_envs` 64 → 256 (performance experiment, not reward-shaping)

- Run: `20260714_062559`
- Status: COMPLETE (20M / 20M)
- Date: 2026-07-13 (designed), 2026-07-14 (run)

**Goal:** the user recalled ~10k fps from early in the project (the `climb`/`navigation`
single-agent tasks, 128-256 `num_vec_envs` on 8 CPUs) vs `dogfight`'s consistent
~3000-3700 fps across its entire history (every recorded run, back to the 2026-07-08
tests). Investigation found no code regression — `dogfight` runs 2 FDMs/env with much
heavier per-step reward/geometry computation, and has always used `num_vec_envs=64`.
This experiment tests whether raising `num_vec_envs` (mirroring `climb`/`navigation`'s
approach) actually improves real training throughput for `dogfight`, without changing
PPO's optimization dynamics.

**Hypothesis:** a raw env-stepping benchmark (random actions, no PPO/GPU overhead, same
`num_cpus=10`) showed `num_vec_envs=64` → 6648 env-steps/sec, `128` → 7280 (+9.5%),
`256` → 8780 (**+32%**) — a real but sub-linear gain, plausibly because more envs per
worker process amortizes fixed Python/IPC overhead better across the same CPU capacity.
This experiment checks whether that raw-sim gain survives *real* PPO training (GPU
inference batching, `DogfightMetricsCallback` logging, a larger rollout buffer) or gets
eaten by other overhead the benchmark didn't include. `n_steps` is scaled down in
lockstep (4096→1024) so `n_steps × num_vec_envs` stays at 262144, meaning
`batch_size=16384` still yields the same 16 minibatches/epoch; PPO's optimization
dynamics should be unaffected, isolating parallelism as the only variable. Risk: system
RAM is already tight (15GB total, was down to 953MB free / 7.5GB swap used during Exp
7.2 with `num_vec_envs=64`) — 256 dummy-mode envs means 512 FDM instances (2 per env)
instead of 128, which could push memory into swap-thrashing territory even though the
raw-stepping benchmark alone didn't show pressure (that benchmark had no rollout buffer,
no policy/value network, no VecNormalize).

**Config = Exp 7.1 (`configs/exp7_1_no_entropy.yaml`) + deltas — built on Exp 7.1, not
Exp 7.2:** Exp 7.2's `action_penalty=3.0` was found to regress deterministic win rate
~11 points (98.4%→87.6%, see above) — a known-bad reward-shaping change unrelated to
what this experiment tests. Baselining this performance experiment on Exp 7.1's
validated config instead keeps it a clean isolation of parallelism, not entangled with
7.2's still-open jitter/win-rate tradeoff.

| Knob | Exp 7.1 | Exp 7.3p |
|---|---|---|
| `num_vec_envs` | 64 | **256** |
| `n_steps` | 4096 | **1024** (scaled so `n_steps × num_vec_envs` = 262144, unchanged) |
| `total_timesteps` | 250,000,000 | **20,000,000** (short — this is a fps/memory sanity check, not meant to produce a keepable checkpoint) |

Unchanged: `action_penalty=1.0`, `ent_coef=0.0`, offensive gate `/24000`, ReLU,
`net_arch` pi=[256,128,64]/vf=[256,256,128], `lr=3e-4`, `batch_size=16384`,
`dummy_opponent=True`, `stack_size=4`, `num_cpus` (CLI flag, use `--num-cpus 10` for
comparability with the earlier raw-sim benchmark).

**Launch:** `python -m tasks.dogfight.ppo_training exp7_3p_scaled_envs --num-cpus 10`

**Result (2026-07-14, run complete):** all 20M steps finished without crash or OOM.
`time/fps` started at ~5085 (warmup, buffers not yet full-cost) and stabilized at
**~4190-4200** by the end; mean post-2M-warmup **4326**. Against the ~3450-3700 fps
band seen across Exp 7.1/7.2 (`num_vec_envs=64`), that's roughly **+15-20%** — inside
the +9.5%..+32% band the raw env-stepping benchmark predicted, i.e. most of the
raw-sim gain survived real PPO training. Memory: no live `free -h` samples were taken
during the run, but the run completed cleanly with no OOM/swap-thrash symptoms.

**Verdict:** decision gate's first branch is met — fps meaningfully higher, memory
stable enough to finish. `num_vec_envs=256` + the `n_steps`-scaling recipe (keep
`n_steps × num_vec_envs = 262144`) is adopted as the default for future dogfight
experiments. One caveat before locking it in fully: Exp 7.31p (below) checks whether
the device (GPU vs CPU) is a bigger lever than parallelism on this machine.

**Watch:**
- PRIMARY: `time/fps` across several logged points — should stabilize noticeably above
  the ~3450-3700 seen across Exp 7.1/7.2 if the raw-sim benchmark's gain carries over
  to real training.
- System RAM/swap (`free -h`) during the run — must not thrash into heavy swap usage
  under the larger rollout buffer + 512 FDM instances.
- Sanity only, not primary: `train/std`/`victory_reward` behaving roughly like Exp 7.1
  at a comparable step count (confirms the `n_steps` rescaling didn't accidentally
  change training dynamics) — this run isn't meant to be judged on reward-shaping
  outcomes, just used as a cross-check that nothing broke.

**Decision gate:**
- fps meaningfully higher (tracking the ~9-32% band from the raw benchmark) and memory
  stable → adopt `num_vec_envs=256` (with the same `n_steps`-scaling recipe) as the
  new default for future dogfight experiments, including the still-open
  `action_penalty` middle-weight follow-up to Exp 7.2.
- fps flat or worse, or memory pressure (swap growing, OOM risk) → stay at
  `num_vec_envs=64`; the raw-sim gain doesn't survive real training overhead on this
  machine, and isn't worth the RAM risk.

---

## Exp 7.31p — Exp 7.3p on CPU instead of GPU (performance experiment, not reward-shaping)

- Run: `20260715_152702`
- Status: COMPLETE (20M / 20M)
- Date: 2026-07-15

**Goal:** 20M-step Exp 7.3p (GPU) vs 20M-step Exp 7.31p (CPU), identical configs
otherwise — a direct fps A/B on the device knob. SB3 prints a warning at every launch
that PPO with `MlpPolicy` (`ActorCriticPolicy`) is "primarily intended to run on the
CPU" and that GPU utilization will be poor for small MLPs; for this project's networks
(pi=[256,128,64], vf=[256,256,128]) the per-update cost of shipping a 262144-transition
rollout buffer to the GPU and back may exceed what the GPU saves on matmuls.

**Hypothesis:** CPU training matches or beats Exp 7.3p's stabilized ~4190 fps
(~4326 mean post-2M-warmup). If SB3's warning applies to this workload, the win comes
from eliminating host↔device transfer of the rollout buffer each update; the risk in
the other direction is that torch's CPU SGD threads contend with the 10 env-worker
processes for the same cores (on GPU those were free to step envs during updates),
which could make CPU *slower* despite the transfer savings. Either outcome is
informative: this decides the default `device` for all future dogfight experiments.

**Infrastructure delta (code change, not config-only):** `DogfightExperimentConfig`
gained a `device` field (default `"auto"` = SB3's existing behavior, CUDA if
available — all prior configs unaffected), wired into `TimedPPO(device=cfg.device)`
in `ppo_training.py` and into `TimedPPO.load(device=original.get("device", "auto"))`
in `cont_train.py` so resumed runs keep their original device.

**Config = Exp 7.3p (`configs/exp7_3p_scaled_envs.yaml`) + one delta:**

| Knob | Exp 7.3p | Exp 7.31p |
|---|---|---|
| `device` | `auto` (→ CUDA) | **`cpu`** |

Unchanged: everything else — `num_vec_envs=256`, `n_steps=1024`, `action_penalty=1.0`,
`ent_coef=0.0`, offensive gate `/24000`, ReLU, `net_arch` pi=[256,128,64]/vf=[256,256,128],
`lr=3e-4`, `batch_size=16384`, `total_timesteps=20M`, `--num-cpus 10`. Torch's SGD
threads share cores with the env workers by design — that contention is part of what
CPU training costs on this machine, deliberately not controlled away.

**Launch:** `python -m tasks.dogfight.ppo_training exp7_31p_cpu --num-cpus 10`
(run while the machine is otherwise idle — Exp 7.3p already finished, so no
contention with another training process.)

**Result (2026-07-15/16, run complete):** all 20M steps finished (a mid-run SIGINT
intended to stop it early was absorbed; training ran to its full budget, giving a
clean like-for-like 20M-vs-20M comparison — both runs logged exactly 77 points to the
same final step 20,185,088). CPU was consistently and clearly slower from the first
iteration onward, with a stable ~16% gap the whole way:

| Metric (`time/fps`, SB3 cumulative) | Exp 7.3p (GPU) | Exp 7.31p (CPU) | Delta |
|---|---|---|---|
| iteration 1 (262K steps) | 5085 | 4384 | −13.8% |
| @ ~3.7M steps | 4459 | 3729 | −16.4% |
| post-2M-warmup mean | **4326** | **3608** | **−16.6%** |
| final (20M) | 4195 | 3542 | −15.6% |

Memory was fine on CPU too (no OOM, swap stable ~2.2GB) — the loss is throughput, not
stability. Process CPU sat around ~200% for the main process, consistent with the
predicted failure mode: at `num_vec_envs=256` rollout collection is already CPU-bound
across the 10 env workers, and moving PPO's SGD to the same cores makes update phases
compete with env stepping — on GPU those updates were effectively free from the
workers' perspective, which outweighs the saved host↔device transfer of the 262144-
transition rollout buffer.

**Verdict:** hypothesis disproven — SB3's "PPO on MlpPolicy is usually faster on CPU"
warning does not apply to this workload at this parallelism. Decision gate's second
branch: **`device: auto` (GPU) stays the default** for all dogfight experiments; the
`device` config field remains available but `cpu` is only for machines without CUDA.
The run's checkpoints are not kept for science (perf run, and 7.3p already covers this
config's training curves).

**Watch:**
- PRIMARY: `time/fps` stabilized value vs Exp 7.3p's ~4190 (compare post-2M-warmup
  means, same run length, same machine).
- CPU load shape (`htop`): whether SGD phases visibly starve the env workers.
- Sanity only: `train/std` / reward curves roughly tracking Exp 7.3p at comparable
  steps (same config + same seed regime ⇒ similar-shaped curves; big divergence would
  suggest a device-dependent numerical issue, not expected).

**Decision gate:**
- CPU fps ≥ GPU fps (within noise or better) → `device: cpu` becomes the default in
  future dogfight configs; frees the GPU entirely.
- CPU fps clearly lower → keep `device: auto`; SB3's warning doesn't apply to this
  workload at `num_vec_envs=256` scale, and the GPU stays the default.

---

## Exp 8 — mixed scripted-opponent training (6 behaviors, warm-start from Exp 7.1)

- Run: `20260717_211056`
- Status: **COMPLETE (100M / 100M)** — all six gates passed at every checkpoint
  (10M / 50M / 75M / 100M); mixed-opponent training adopted as the default regime
- Date: 2026-07-13 (planning note), 2026-07-17 (design + launch), 2026-07-18 (complete)

**Goal:** every checkpoint so far (Exp 4 through 7.3p) was trained *only* against the
`straight` scripted opponent. A generalization probe (`eval_winrate.py`,
`eval_selfplay.py`) on the Exp 7.1 125M checkpoint showed a steep drop-off as the
opponent gets less predictable — and, with the three behaviors added for this
experiment, the full baseline picture (all 500-episode deterministic evals of that
same checkpoint) is:

| Opponent | Win rate | Crash | Truncation | Note |
|---|---|---|---|---|
| `straight` (trained-against) | 98.7% | — | — | predictable, level |
| `weaving` (fixed S-turn) | 95.3% | — | — | predictable pattern |
| `jinking` (random S-turn) — NEW | 92.8% | 1.2% | 6.0% | unpredictable pattern |
| `defensive` (reactive break) | 59.7% | — | — | reactive |
| `break_extend` (break + run) — NEW | 54.4% | 5.0% | 40.6% | reactive, mostly escapes |
| `aggressive` (turns into agent) — NEW | 15.2% | **49.4%** | 35.4% | attacks the agent |
| self-play (frozen mirror match) | 0% | 100% | — | out of Exp 8 scope |

The `aggressive` baseline is the headline: when the opponent turns *into* the agent,
the agent crashes itself half the time (the same dive-for-energy failure mode
`eval_selfplay` exposed). Exp 8 trains against a uniform per-episode mix of all six
behaviors so the policy generalizes past a single predictable target — a step toward
the "opponent league" direction flagged as far back as Exp 4's decision gate.

**Hypothesis:** warm-started from the 125M checkpoint, mixed-opponent training pushes
the weak matchups (aggressive/break_extend/defensive) up substantially while the mix's
1/6 share of straight/weaving/jinking episodes prevents catastrophic forgetting of the
already-solved matchups. Specifically: the agent learns (a) not to dive into the
ground when threatened (aggressive's 49.4% crash rate should collapse), and (b) to
close on runners (break_extend's 40.6% truncation should fall). Risk, pre-registered:
each opponent is only 1/6 of episodes, so learning on the hard matchups may be slow at
100M — if win rates are still climbing at the end, the follow-up is a weighted mix
(yaml-only change), not a verdict against mixed training itself.

**Setup — config `exp8_mixed_opponents.yaml`** = Exp 7.1 science config + Exp 7.3p's
adopted perf recipe (`num_vec_envs=256`, `n_steps=1024`) + two new mechanisms:

| Knob | Value |
|---|---|
| `opponent_behavior` | `mixed` — uniform sample from all 6 `SCRIPTED_BEHAVIORS` at each episode reset |
| `init_from_checkpoint` | Exp 7.1 `20260712_232645/ppo_dogfight_125000000_steps` — full state: weights + optimizer + VecNormalize reward stats; PPO hyperparameters always come from the yaml, never the zip |
| `total_timesteps` | 100,000,000 (on top of the 125M inside the warm-start weights; run counts 0→100M) |
| everything else | = Exp 7.1 (`action_penalty=1.0`, `ent_coef=0.0`, `/24000` gate, ReLU, `lr=3e-4`) |

**Infra added for this experiment** (all defaulted so prior configs are unaffected):
- `dogfight.py`: three new scripted behaviors (`aggressive` — banks onto the agent's
  bearing, ±55°; `jinking` — piecewise-constant random bank target ±35° resampled
  every 3-7 s; `break_extend` — cruise→break(6 s)→extend-at-full-throttle state
  machine, re-breaks if re-threatened), `opponent_behavior="mixed"` per-episode
  sampling, `info["opponent_behavior"]`.
- `experiment_config.py`: `opponent_behavior` + `init_from_checkpoint` fields (with
  validation); `ppo_training.py`: warm-start load path; `rollout_debug.py`:
  `--opponent` flag; `eval_winrate.py`: choices extended to all behaviors.
- `callbacks.py`: new TensorBoard tabs — `winrate/overall` + `winrate/<behavior>` and
  `outcome/*` (crash/out_of_bounds/truncation, overall + per behavior). These are
  STOCHASTIC training-policy rates (trend metric); gates are decided only by
  deterministic `eval_winrate` numbers.

**Launch:** `python -m tasks.dogfight.ppo_training exp8_mixed_opponents --num-cpus 10`

**Eval protocol:** at 25M/50M/75M/100M checkpoints, `eval_winrate.py` 500 episodes ×
all 6 opponents (deterministic). At 100M additionally `eval_selfplay.py` mirror match —
observational only (does anti-dive learning transfer?), NOT a gate.

**Decision gates (frozen before launch; new-opponent thresholds = min(80,
baseline+30), except jinking whose baseline already exceeds that band — held to a
no-regression bar like weaving):**

| Opponent | Baseline | Gate |
|---|---|---|
| straight | 98.7% | ≥95% |
| weaving | 95.3% | ≥95% |
| jinking | 92.8% | ≥90% |
| defensive | 59.7% | ≥90% |
| break_extend | 54.4% | ≥80% |
| aggressive | 15.2% | ≥45% |

All six must hold simultaneously at the same checkpoint → adopt mixed-opponent
training as the default regime going forward. Hard matchups still climbing at 100M
but short of gates → extend via `cont_train` or design the weighted-mix follow-up.
Old matchups regress below their gates → the mix ratio (not the concept) is the
suspect; weighted mix follow-up with a floor on straight/weaving share.

**Result — 10M checkpoint (`ppo_dogfight_9999872_steps`), 500-episode deterministic
eval per opponent. Every gate passed at just 10% of the budget:**

| Opponent | Baseline | Gate | Det. win rate @10M | Crash | Truncation | Δ vs baseline |
|---|---|---|---|---|---|---|
| straight | 98.7% | ≥95% | **98.0%** | 0.0% | 2.0% | −0.7 |
| weaving | 95.3% | ≥95% | **98.4%** | 0.2% | 1.4% | +3.1 |
| jinking | 92.8% | ≥90% | **96.2%** | 0.2% | 3.6% | +3.4 |
| defensive | 59.7% | ≥90% | **97.4%** | 0.0% | 2.6% | **+37.7** |
| break_extend | 54.4% | ≥80% | **91.8%** | 0.2% | 8.0% | **+37.4** |
| aggressive | 15.2% | ≥45% | **78.8%** | 2.0% | 19.2% | **+63.6** |

The hypothesis is confirmed, and faster/stronger than expected:
- **The dive-into-the-ground failure mode is gone.** aggressive's crash rate
  collapsed 49.4% → 2.0%; every opponent is now ≤2% crash. Warm-started from the
  125M straight-only checkpoint, 10M steps of mixed training taught the policy not to
  race the ground on a merge — the same failure `eval_selfplay` exposed. Remaining
  losses are truncation (fails to finish the kill in 180 s), not self-destruction.
- **No catastrophic forgetting.** straight/weaving/jinking held at/above baseline —
  the 1/6 share of predictable-opponent episodes was enough to preserve them. The
  core premise of mixed training (vs. training on defensive/aggressive alone) holds.
- **The reactive/aggressive matchups jumped 37-64 points.** defensive and
  break_extend are effectively solved (91-97%); aggressive, the hardest by far, went
  from a losing 15% to a winning 79% and its losses are now the "can't finish in
  time" kind, still trending down in the training-metric traces at 10M.

Stochastic training-metric win rates (`winrate/*` TensorBoard tab) tracked this
closely (aggressive ~62% smoothed vs 78.8% deterministic — deterministic reads higher
here because the greedy policy is more decisive on the merge than its sampled
counterpart). **Verdict: mixed-opponent training adopted as the default dogfight
regime.**

**Full trajectory — deterministic win rate (500 episodes/opponent) at every
checkpoint. All six gates hold at all four:**

| Opponent | Baseline | Gate | 10M | 50M | 75M | 100M |
|---|---|---|---|---|---|---|
| straight | 98.7% | ≥95% | 98.0 | 98.0 | 97.8 | **99.0** |
| weaving | 95.3% | ≥95% | 98.4 | 99.0 | 96.6 | **99.6** |
| jinking | 92.8% | ≥90% | 96.2 | 98.0 | 97.2 | **98.8** |
| defensive | 59.7% | ≥90% | 97.4 | 97.2 | 98.2 | **99.0** |
| break_extend | 54.4% | ≥80% | 91.8 | 95.8 | 95.4 | **96.8** |
| aggressive | 15.2% | ≥45% | 78.8 | 92.8 | 91.4 | **90.0** |

At 100M every opponent is ≥90% (crash ≤1.2% across the board). Notes on the shape:
- **aggressive peaked ~92.8% at 50M and settled at ~90%** — the 10M→50M jump did the
  work; the remaining ~9% is all truncation (can't finish the kill in 180 s vs a
  turning target), which looks like the ceiling against this simple pure-pursuit
  opponent rather than a plateau that more steps would break. A genuinely
  WEZ-competent opponent (self-play, once the dive fix lands) is the next lever.
- **The dive reflex stayed dead for the whole run** — aggressive crash held 0.0-1.2%
  across 10M→100M, confirming the fix is a stable property of the policy, not a
  transient. break_extend and the predictable trio never regressed.

Final policy: `models_checkpoints/20260717_211056/ppo_dogfight_99998720_steps`. The
end-of-run `eval_selfplay` mirror-match probe (does the dead dive reflex transfer to
self-play?) **was run (2026-07-18, 200 episodes, deterministic): it does not — the
reflex roars back.** agent_1 7.0% / agent_2 6.0% (symmetric, as a mirror match must
be) / **crash 86.5%** / truncation 0.5%. Against the *stationary, non-maneuvering*
scripted opponents the dive was suppressed to ~1.2%; put the policy against an
equally-aggressive copy of itself and both dive for energy with no floor and 86.5% of
episodes end in a crash. So the anti-dive learning is opponent-specific, not a stable
property — self-play still needs the reflex driven out. This is the launching
motivation for Exp 9 (frozen-opponent league), which tests whether training *in*
self-play kills it without a dedicated dive fix.

**Self-play remains out of scope (unchanged from the planning note):** the frozen
mirror match crashed 30/30 — both agents dive for specific energy with no floor. Do
not add self-play to any training recipe until an explicit fix (altitude-gated
`delta_energy_reward`, floor/recovery incentive, or dive-rate limit) passes a fresh
`eval_selfplay.py` 0%-crash check. Exp 8's aggressive-opponent training may reduce
the dive reflex as a side effect — the 100M mirror match will say — but that is
observation, not the fix. (Candidate fixes to evaluate when self-play's turn comes:
an altitude-proximity term that damps `delta_energy_reward` near the ground, a hard
floor/recovery incentive, or a dive-rate limit — verify with 0% mirror-match crash,
not just non-zero win rate.)

## Exp 9 — dynamic frozen-opponent league self-play (warm-start from Exp 8)

- Run: `20260718_094652` (initial launch `20260718_093139` was stopped — see perf note)
- Status: **CLOSED @ ~109.5M** (budget extended past 100M on a resume; stopped 2026-07-20 and retired in favour of Exp 10, which fixes the two structural gaps below — see Results/Verdict)
- Date: 2026-07-18 (design + launch) → 2026-07-20 (stopped)

**Perf note:** the first launch crawled at ~546 fps (~8x slower than Exp 8). Cause was
league-specific, not the science: opponent CPU inference made each of the ~10 vec-env
workers spin up torch's default 6 intra-op threads (~60 threads oversubscribing 12
cores, run queue 60+), and a per-instance opponent cache loaded ~256 copies of the seed
policy at startup (multi-GB spike → swap). Fixed in `f411ca8` (process-shared opponent
cache + `torch.set_num_threads(1)` per worker) → 3243 fps, run queue ~5. Relaunched from
the clean fix commit; the config and all three gates are unchanged.

**Goal:** the first real self-play run. Exp 8's end-of-run probe showed the anti-dive
learning is opponent-specific: perfect (≤1.2% crash) against the six stationary/scripted
opponents, but **86.5% crash** in a deterministic frozen mirror match — put the policy
against an equally-aggressive copy of itself and both dive for energy into the ground.
Naive shared-policy mirror self-play already failed twice for the *other* structural
reason (Exp 1/3: the co-adapting opponent is a moving target → kills peaked ~7-8M then
destabilised), and the fix flagged back then was a **frozen-opponent league**, deferred
ever since. Exp 9 builds that league and points it at the dive problem.

**Deliberate departure from the Exp 8 guidance** ("do not add self-play until a dive
fix passes a 0%-crash mirror check"): this run tests the competing hypothesis that
training *inside* self-play removes the reflex on its own, with **no dedicated dive
fix** — the crash penalty, now paid in a regime where the opponent actually forces
merges, is the only anti-dive pressure. If it fails the gates, the dive fix becomes a
hard prerequisite for Exp 10; if it passes, the fix was never needed.

**Mechanism — dynamic league (config `exp9_league.yaml`):** agent_2 is a simulated
body (like the dummy-opponent slot) but driven each step by a *frozen* policy sampled
uniformly, stochastically (`deterministic=False`) from a pool of past learner
snapshots. The pool is seeded at step 0 with Exp 8's 100M final and grows by one frozen
snapshot of the current learner **every 5M env-steps** → ~21 policies by 100M (seed +
20). Each worker holds ≤3 loaded opponent policies (bounded LRU, policy-net only). This
turns the moving-target instability of naive mirror self-play into a
stationary-then-slowly-advancing opponent distribution — the learner fights an
ever-stronger ladder of its own past selves.

| Knob | Value |
|---|---|
| `league` / `league_snapshot_freq` | `true` / 5,000,000 (pool grows to ~21 by 100M) |
| `init_from_checkpoint` (pool seed + warm-start) | Exp 8 `20260717_211056/ppo_dogfight_99998720_steps` |
| `dummy_opponent` | `false` (mutually exclusive with `league`) |
| `total_timesteps` | 100,000,000 |
| everything else | = Exp 8 (all reward weights 1.0 / `delta_energy` 0.1, `/24000` gate, ReLU, `ent_coef=0.0`, `num_vec_envs=256`, `n_steps=1024`, `lr=3e-4`) |

**Hypothesis:** warm-started from the ≥90%-vs-scripted Exp 8 final, self-play against a
growing league (a) drives the 86.5% mirror-crash reflex down without a dedicated dive
fix — the crash penalty dominates once the opponent forces merges — and (b) stays
stable (no Exp 1/3-style peak-then-collapse), because the frozen pool removes the
moving-target non-stationarity. Pre-registered risk: crash <5% in self-play is far more
demanding than the ~1.2% achieved against stationary opponents; if crash plateaus above
5% while win rate is healthy, the follow-up (Exp 10) adds an explicit dive fix rather
than more steps.

**Infra added** (defaulted so prior configs are unaffected):
- `dogfight.py`: league mode — frozen-policy opponent driving (`_drive_league_opponent`
  + `_fill_opponent_geometry`), internal SuperSuit-`frame_stack_v1` replication for the
  opponent's stacked obs (verified byte-exact vs SuperSuit), per-episode pool sampling
  with bounded LRU policy cache, and `opponent_crash` termination (episode ends
  neutrally — no victory/defeat reward — when the frozen opponent flies into the
  ground, so the learner's own crash rate stays honest).
- `experiment_config.py`: `league` + `league_snapshot_freq` fields (validated mutually
  exclusive with `dummy_opponent`; `league` requires `init_from_checkpoint` for the
  seed). `ppo_training.py`: derives the pool dir under the run's checkpoint dir, seeds
  it, wires the snapshot callback. `callbacks.py`: `LeagueSnapshotCallback` (atomic
  snapshot into the pool every `league_snapshot_freq` steps) + `outcome/opponent_crash`
  TensorBoard bucket.

**Launch:** `python -m tasks.dogfight.ppo_training exp9_league --num-cpus 10`

**Eval protocol:** at checkpoints, `eval_selfplay.py` (deterministic, 200+ episodes) for
the two gate measurements below, plus `eval_winrate.py` vs the six scripted opponents as
a regression check (should hold ≥90% like Exp 8). Training-time `winrate/*` and
`outcome/*` (incl. `opponent_crash`) are stochastic trend metrics, not gates.

**Decision gates (frozen before launch):**

| # | Gate | Measurement | Threshold |
|---|---|---|---|
| ① Dive fix | learner stops diving in self-play | det. mirror match (final vs final), either-agent crash @100M | **< 5%** |
| ② Domination | final beats its ancestors | det. final (100M) vs **seed** (Exp 8 final), wins / total episodes | **> 85%** |
| ③ Arms-race health | pool snapshots fly cleaner over time | training `outcome/opponent_crash`, first 20M → last 20M | **clear decline (directional)** |

Gate ② is measured against the seed/early pool, *not* a mirror match (a policy cannot
beat an equal copy of itself >50% by symmetry); final-vs-{5M,25M,50M} is reported as a
supporting monotone ladder. Gates ① and ② are coupled — high win rate requires low
crash, since crashes eat into wins/total — so passing both means "survives *and*
dominates its past selves." All three holding → the league regime (and "no dedicated
dive fix needed") is validated and adopted; ① failing → dive fix becomes a hard
prerequisite for Exp 10.

**Interim findings @48M — two problems Exp 10 must fix.** Mid-run (resumed from the 20M
checkpoint via `cont_train.py`, now league-aware) the trajectory settled into a stable
but non-improving equilibrium: `winrate/overall` climbed 10% → ~42% by 24M then
plateaued (42/46/42/32/38/42% over the last bins); learner `outcome/crash` ~15-25%;
`outcome/opponent_crash` ~30-40%; `outcome/truncation` steady ~10%. Two structural
causes were diagnosed:

1. **The learner is un-defeatable — the self-play `defeat` signal is missing entirely.**
   `rewards/defeat_penalty` is *exactly 0* for the whole run, and there is no
   `outcome/agent_2_wins` bucket at all. This is not a run artifact: in league mode
   `agent_2` is dropped from `possible_agents` (it is a simulated body driven by a frozen
   policy, not an SB3 agent), and the reward loop iterates only over `possible_agents`.
   So (a) the defeat branch (`dogfight.py:727`, `if opponent_id in self.possible_agents`)
   is structurally unreachable — `defeat_penalty`'s weight of 1.0 never applies — and,
   more importantly, (b) WEZ tracking (`self.tracking_time`) is computed *only* for
   `agent_1`, so **the frozen opponent has no victory condition**. It can sit on the
   learner's six with a perfect gun solution for the full 180 s and the episode still
   ends only as a truncation. The learner cannot lose a duel; being out-positioned costs
   nothing. The arms-race pressure is therefore one-sided (the learner is pushed to
   *win* but never pushed to *not lose*), which lets it loiter defensively and feeds both
   the ~10% truncation floor and the WR plateau. `opponent_crash` being neutral was a
   deliberate choice (rewarding it would teach the learner to stall and wait); the
   missing *defeat* case was **not** deliberate — it is a gap from `agent_2` never being
   processed as an attacker. *Fix for Exp 10:* add symmetric WEZ tracking for the frozen
   opponent so agent_2 holding WEZ on the learner for 15 steps terminates the episode and
   fires `defeat_penalty` on the learner — making the self-play signal two-sided.

2. **`train/std` collapsed under `ent_coef=0` — exploration is exhausted.** Inherited
   from Exp 7.1/8's zero-entropy regime, `std` started at ~0.1 and decayed to **0.059**
   by 48M and is still falling. The policy is now near-deterministic (±0.06 around its
   mean action on a [-1,1] range), so it can only refine the current (diving/defensive)
   basin, not discover the qualitatively different maneuver needed to escape it — which is
   why crash won't fall below ~15% (Gate ① at risk) and WR won't climb past ~42%. This is
   the second horn of the Exp 6/7.1 dilemma: entropy caused the std *explosion* (Exp 6),
   so it was zeroed (Exp 7.1) — but zero entropy gives *no* exploration, hence the
   plateau. *Fix for Exp 10:* a controlled exploration intervention — preferred is a
   **std-reset warm-restart** (re-inflate the policy's `log_std` parameter to ~0.4 at
   launch, then continue with `ent_coef=0`), which re-opens exploration once without a
   sustained entropy bonus and its runaway risk; alternative is a small `ent_coef`
   (~0.001-0.005) counter-weighted by a raised `action_penalty` (cf. Exp 7.2).

Both fixes are orthogonal and both are wanted in Exp 10 (two-sided defeat signal +
re-opened exploration), on top of the altitude-gated dive-reward option if Gate ① still
fails after they land. Exp 10 gets its own entry with a Hypothesis before launch.

**Results @109.5M — CLOSED as a diagnostic, not formally gated.** The run was resumed
past its 100M budget to ~109.5M, then stopped and retired in favour of Exp 10; no
deterministic `eval_selfplay.py` gate measurement (①/②/③) was ever run, so the gate
table above is **unresolved by design** — Exp 9 is closed on its training-time trends
and the two structural diagnoses, not on the frozen gates. Final training-time metrics
(mean of the last ~8M vs the first ~8M; opponent sampled non-deterministically from the
pool, so these are stochastic trends, not the deterministic mirror-match the gates
specify):

| Metric | early (~0-8M) | final (~101-109M) | trajectory |
|---|---|---|---|
| `winrate/overall` | ~12% | **~47%** | oscillated 13% → 45% (60M) → **20% (85M)** → 46%, never broke out of a noisy ~20-46% band |
| `outcome/crash` (learner) | ~35% | **~8%** | steady fall (last point 3.5%); the 86.5% mirror-crash reflex dropped hard **without a dedicated dive fix** |
| `outcome/opponent_crash` | ~49% | ~31% | declined (first-20M 46% → last-20M 38%) |
| `outcome/truncation` | ~4% | ~14% | rose then noisy (defensive loitering) |
| `train/std` | 0.078 | **0.046** | monotone collapse, continuing from 0.059 @48M |
| `rewards/defeat_penalty` | 0 | **0** | **exactly 0 the entire run** — learner structurally un-defeatable |
| `rollout/ep_rew_mean` | ~170 | ~321 | climbing (victory-reward accretion) |

**Verdict.**
- **Hypothesis (a) — partially supported (the run's strongest positive).** With *no*
  dedicated dive fix, the league drove training-time learner crash from ~35% to ~8%
  (last point 3.5%) and pool opponents flew cleaner over time (opponent_crash first-20M
  46% → last-20M 38%, the direction Gate ③ asks for). So training *inside* self-play did
  attack the 86.5% mirror-dive reflex on its own. This is stochastic training crash
  against a non-deterministic pool, **not** the deterministic final-vs-final mirror Gate
  ① specifies, so it is directional evidence, not a formal pass.
- **Hypothesis (b) — stability held, but progress stalled.** No Exp 1/3-style
  peak-then-collapse (the frozen pool removed the moving-target non-stationarity), but
  win rate never climbed past a noisy ~20-46% band and sagged to ~20% around 80-90M. The
  stall is fully explained by the two gaps diagnosed at 48M and **confirmed to persist to
  109M**: `defeat_penalty` stayed exactly 0 all run (one-sided arms race — the learner is
  pushed to *win*, never to *not lose*), and `train/std` decayed monotonically to 0.046
  (exploration exhausted under `ent_coef=0`).
- **Consequence.** Both gaps are structural, not step-starved — more steps would not
  close them. Exp 10 fixes both directly (symmetric WEZ → two-sided defeat signal;
  std-reset to 0.4 → re-opened exploration) and warm-starts from **Exp 8's** final with a
  fresh pool (not from Exp 9), so Exp 10 is a clean A/B on the two fixes and Exp 9 is
  retired here rather than resumed further.

## Exp 10 — symmetric-WEZ league + std-reset warm-restart (fix Exp 9's two structural gaps)

- Run: not launched yet (config `exp10_league_symmetric.yaml`)
- Status: **DESIGNED — gates frozen, not launched**
- Date: 2026-07-20 (design)

**Goal:** fix the two structural gaps that stalled Exp 9 (see Exp 9 *Interim findings*
and *Results/Verdict*), each with a targeted, pre-registered intervention, and run a
**clean A/B against Exp 9**: same league regime, same Exp 8 seed, same 100M budget —
the *only* deltas are the two fixes below.

**Deliberate reproducibility choice — warm-start from Exp 8, ignore Exp 9.** Exp 10
seeds a **fresh** opponent pool from the same **Exp 8** 100M final
(`20260717_211056/ppo_dogfight_99998720_steps`) Exp 9 used, **not** from any Exp 9
checkpoint. Exp 9 ran with uncommitted budget extensions and a resume history that make
its 109M state awkward to reproduce; starting both runs from the identical Exp 8 seed
makes Exp 10 a byte-clean A/B whose only independent variables are `symmetric_wez` and
`reset_log_std`. Exp 9's pool and weights are not reused.

**The two fixes (mechanism):**

1. **`symmetric_wez: true` — two-sided defeat signal.** In Exp 9 the frozen opponent had
   no victory condition, so `defeat_penalty` was structurally 0 all run (`agent_2` is
   outside `possible_agents`). Exp 10 gives the frozen opponent its own WEZ-hold counter:
   after the step, its geometry on the learner is recomputed (mirroring how the learner's
   WEZ is evaluated post-step), and if it holds WEZ (dist < 3000 ft, ATA < 15°) for **15
   consecutive steps** the episode ends as a **defeat** — the learner takes
   `defeat_penalty = -100 × weight` and a new `outcome/defeated` bucket fires. Ordering:
   a same-step mutual WEZ resolves as the *learner's* victory (offence wins ties), and a
   real defeat takes precedence over a neutral opponent-crash. This makes the arms-race
   two-sided: the learner is now pushed to *not lose*, not only to *win*, which should
   drain the ~10-14% defensive-loiter truncation floor and break the WR plateau.

2. **`reset_log_std: 0.4` — one-shot exploration kick.** Exp 9 inherited `ent_coef=0`
   and its `train/std` collapsed to 0.046 (near-deterministic, no exploration). At launch
   Exp 10 re-inflates the loaded policy's `log_std` to `log(0.4)` **once**, in place
   (same `Parameter`, so the optimizer keeps referencing it), then continues with
   `ent_coef=0`. This re-opens exploration without a sustained entropy bonus and its Exp 6
   runaway risk. **Chosen 0.4, not 1.0:** 1.0 is the from-scratch init and would swamp the
   competent warm-started mean action (~⅓ of commands would saturate to full deflection →
   crash-spam, throwing away Exp 8's skill); 0.4 is a large kick relative to typical
   action magnitudes yet preserves the policy's identity.

The two fixes are **synergistic and ship together** (the defeat signal gives the learner
something new to learn — evasion — and the std-reset gives it the exploration to learn
it), so the "which fix did what" confound is accepted; the A/B is Exp 10 (both fixes) vs
Exp 9 (neither), not a one-factor ablation.

| Knob | Value | vs Exp 9 |
|---|---|---|
| `symmetric_wez` | `true` | **new** (Exp 9: absent → defeat_penalty always 0) |
| `reset_log_std` | `0.4` | **new** (Exp 9: none → std collapsed to 0.046) |
| `league` / `league_snapshot_freq` | `true` / 5,000,000 | same |
| `init_from_checkpoint` (pool seed + warm-start) | Exp 8 `20260717_211056/ppo_dogfight_99998720_steps` | same seed, **fresh pool** |
| `ent_coef` | `0.0` | same (std-reset is the exploration lever, not entropy) |
| `total_timesteps` | 100,000,000 | same |
| everything else | = Exp 8/9 (reward weights 1.0 / `delta_energy` 0.1, `/24000` gate, ReLU, `num_vec_envs=256`, `n_steps=1024`, `lr=3e-4`) | same |

**Hypothesis:** with the two-sided defeat signal and re-opened exploration, Exp 10 (a)
**breaks the Exp 9 ~20-46% win-rate band** — the learner now pays for being
out-positioned, so it must trade defensive loitering for genuine offence — and (b) keeps
`train/std` open long enough to escape the diving/defensive basin Exp 9 was stuck in,
driving self-play crash and the new defeat rate *down together* as the learner learns to
both win and survive. Pre-registered failure mode: if `symmetric_wez` makes the episode
*too* easy to lose (defeat rate stays high and WR falls **below** Exp 9), the 15-step
hold / gun geometry is too generous to the frozen opponent and needs tightening; if
`train/std` re-collapses below ~0.15 within 20M without the plateau breaking, the
one-shot kick is insufficient and Exp 11 switches to a small sustained `ent_coef`.

**Decision gates (frozen before launch):**

| # | Gate | Measurement | Threshold |
|---|---|---|---|
| ① Dive fix | learner stops diving in self-play | det. mirror match (final vs final), either-agent crash @100M | **< 5%** |
| ② Domination | final beats its ancestors | det. final (100M) vs **seed** (Exp 8 final), wins / total | **> 85%** |
| ③ Plateau broken | the two-sided signal breaks the Exp 9 ceiling | training `winrate/overall`, final ~last-8M mean | **> 55%** (Exp 9 was ~47%, band-capped at 46%) |
| ④ Defeat signal healthy | the new signal fires, then the learner learns to evade it | training `outcome/defeated`: **non-zero** in the first 20M (mechanism bites), then a **clear decline** to the end | directional (fires → falls) |
| ⑤ Exploration held | the std-reset re-opens and sustains exploration | training `train/std` over the first 20M | **stays > 0.15** (else → Exp 11 `ent_coef` contingency) |

Gates ①/② are inherited verbatim from Exp 9 (the league's original purpose — survive
*and* dominate past selves — is unchanged). ③/④/⑤ are the new success criteria for the
two fixes: ③ is the headline (did the plateau break), ④ confirms the defeat signal is
both *present* (unlike Exp 9's constant 0) and *learnable* (falls as the learner adapts),
and ⑤ is the exploration guardrail that decides the Exp 11 contingency. All five holding
→ the two fixes are validated and the symmetric-WEZ + std-reset regime is adopted; ③
failing while ④ shows a high, non-declining defeat rate → the opponent WEZ is too
generous (tighten the hold/geometry); ⑤ failing → move to a sustained small `ent_coef`.

**Contingency (pre-registered, not a mid-run change):** if `train/std` re-collapses below
~0.15 within the first 20M without the plateau breaking, Exp 11 holds exploration open
with a small `ent_coef` (~0.001-0.002) rather than a larger one-shot kick.

**Launch:** `python -m tasks.dogfight.ppo_training exp10_league_symmetric --num-cpus 10`

**Eval protocol:** identical to Exp 9 — at checkpoints, `eval_selfplay.py` (deterministic,
200+ episodes) for gates ①/②, plus `eval_winrate.py` vs the six scripted opponents as a
regression check (should hold ≥90% like Exp 8). Training-time `winrate/*` and `outcome/*`
(now including `outcome/defeated`) and `train/std` are the trend metrics for gates ③/④/⑤.

---

### Exp 11 (Stage 4): Defensive & Anti-Collision Training

**Goal:** Eliminate the mutual kill (face shot) loop hole and solve the **"nose-to-nose collision" (burun buruna çarpışma)** problem. The agent from Stage 3 self-play had learned to exploit the Weapon Engagement Zone (WEZ) logic during head-on passes (jousting), which resulted in suicidal attacks. We aim to teach defensive BFM (Basic Fighter Maneuvers) and collision avoidance instead.

**Changes:**
1. **Defensive Penalty (Danger Zone):** The agent is now penalized (-2.0 per step) if it flies inside the opponent's weapon cone (Opponent ATA < 15 degrees, Distance < 3000 ft). This forces the agent to evade and break line-of-sight.
2. **Constrained WEZ Reward:** The \wez_reward\ (victory condition) is ONLY granted if the agent has the opponent in its sights AND is NOT in the opponent's sights. This forces positional dominance (tail-chasing) instead of head-on kills.
3. **Hard Collision Penalty:** A massive penalty (-100.0) and immediate termination if the distance drops below 200 ft (~60m).
4. **Proximity Penalty:** A graduated penalty for entering a 500 ft (~150m) bubble to push the aircraft apart before they merge.

**Warm-start:** Initialized from the final model of Stage 3 Self-Play (\ppo_dogfight_99998720_steps\). This retains all previously learned flight dynamics, energy management, and offensive tracking skills, using transfer learning to solely correct the tactical suicide flaw.

**Expected Outcome:** 
We expect the agent to experience a sudden drop in win-rate as head-on passes now yield massive penalties. Over ~20-30M steps, the agent should adapt to perform offset merges, lead turns, and defensive breaks to establish true positional dominance behind the opponent's 3-9 line before firing.

**Results (at ~21M Steps):**
The training perfectly validated the defensive reward shaping hypotheses:
1. **Solving the Nose-to-Nose Problem**: The agent completely abandoned suicidal head-on jousting and successfully solved the nose-to-nose collision problem. Episode lengths extended significantly (from ~680 steps to >1000 steps) as agents engaged in true maneuvering BFM rather than quick mutual-kill face shots. Even when pushed to the limit, the agent now maneuvers to force the opponent into the ground (M-Kill) rather than crashing into them.
2. **Defensive Adaptation**: The `danger_penalty` was halved (from ~-31 to ~-14), indicating the agent learned to quickly break out of the opponent's weapon cone. Collisions (`collision_penalty`) dropped from 2% down to near zero.
3. **Win Rate Recovery**: As expected, the win-rate crashed initially (22% win / 74% defeat at iteration 1) but aggressively recovered and stabilized around 60-65% win / 30% defeat by iteration 80. `explained_variance` reached an incredible >0.95, indicating a deep and stable understanding of positional advantage.


### Exp 11.2: Action Penalty Increase

**Goal:** Attempt to solve the high-frequency control chattering (jitter) observed during straight-line flight and fine-aiming.
**Changes:** Increased the `action_penalty` weight from `-0.03` to `-0.1` and applied it to aileron and elevator.
**Results:** The jittering problem unfortunately **continued**. The agent was willing to sacrifice the increased penalty in order to micro-adjust and keep the target perfectly centered, proving that a simple penalty on `delta_action` is not enough to stop bang-bang control without a physical limit.


### Exp 11.3: Actuator Lag (Physical Smoothing)

**Goal:** Physically prevent the agent from performing high-frequency "bang-bang" control (jittering) by modeling the hydraulic and mechanical limitations of flight control surfaces.
**Changes:** 
1. Implemented a Low-Pass Filter (Exponential Moving Average) in `base_env.py` with `alpha = 0.25`.
2. This applies actuator lag to the aileron, elevator, and throttle commands. The agent's output is no longer mapped instantly to the control surfaces; it takes several steps of holding a command to reach full deflection.
3. Warm-started from the Stage 3 checkpoint, just like Exp 11.2, but now the environment physically enforces smooth control.

**Results:** 
*(Note on Slew Rate Limiter: We briefly tested replacing the EMA with a Slew Rate Limiter (max 40% delta per step) to improve responsiveness, but the agent immediately exploited it by performing high-frequency "micro-jitter" within the 40% limit. We reverted to the EMA filter as it is mathematically necessary to absorb all high-frequency noise.)*

With the EMA filter, the high-frequency oscillation (jittering) was successfully eliminated! The agent realized that rapid stick movements resulted in no physical control surface deflection due to the lag. However, the agent discovered a new "reward hacking" strategy: because there was no penalty for holding the stick fully deflected in one direction, the agent began executing continuous barrel rolls while flying straight at the target (since a barrel roll keeps the nose pointed forward, maintaining the ATA reward). This sub-optimal "drill/spinning" behavior necessitated the addition of a new penalty to discourage unnecessary stick deflections.

### Exp 11.4: Evolving the Roll Penalty (Distance Scaling & Deadzone)

**Goal:** Stop the agent from doing continuous barrel rolls when flying straight towards the target, without penalizing necessary turning maneuvers during close-quarters dogfights.

**Iterative Changes & Observations:** 
1. **First Attempt (10-Degree Cone):** We initially made the penalty conditional, applying it only when the target was straight ahead (`ata_rad < 10 degrees`). 
   * *Observation:* The agent hacked this! It intentionally kept the opponent just outside the 10-degree cone so it could continue spinning/rolling without paying the penalty.
2. **Second Attempt (Distance-Based Scaling):** We removed the angle condition and tied the penalty to the `closeness` variable. The penalty is fully active at long range and fades to 0 at close range.
   * *Observation:* The barrel rolls stopped, but a new issue emerged. Because every tiny stick movement was penalized (`action**2`), the agent avoided making small tracking corrections. It would fly perfectly straight and then execute sudden, sharp turns at the last second. (20260826_200241)
3. **Final Solution (25% Deadzone):** We introduced a deadzone (`max(0.0, abs(action) - 0.25)`). Small stick deflections under 25% are no longer penalized. (20260903_164553)

**Expected Outcome:** 
With the distance scaling, the agent is forced to fly level during the approach and is free to maneuver during the merge. With the 25% deadzone, the agent is encouraged to make smooth, continuous micro-corrections ("hafif hafif kırarak gitmek") instead of jerky, sudden maneuvers. The larger 25% deadzone compensates for the EMA filter's sluggishness, allowing the agent to command higher inputs for faster physical responsiveness without incurring penalties.


### Exp 11.5: Ground Proximity Warning System (GPWS)

**Goal:** Solve the "drainpipe dogfight" issue where agents continuously spiral downwards during engagements and crash, without artificially restricting valid BFM tactics (like split-S maneuvers). 

**Changes:** 
1. Created `exp11.5_stage4_defense.yaml` with `low_altitude_penalty = 1.0`.
2. Implemented a GPWS-style `low_altitude_penalty` in `dogfight.py`. The penalty acts as a magnetic repulsion from the ground: it only activates when `altitude < 3000 ft` and scales quadratically up to the 1000 ft hard crash limit.
3. Crucial Fix: Modified the delta_energy_reward logic so that the energy advantage reward is only granted if current_alt >= 3000.0 ft.  
4. Added metric tracking for TensorBoard.

**Results:** 
Initially, applying only the quadratic GPWS penalty did not solve the problem (20260904_003705). By completely cutting off the delta_energy_reward below 3000 ft, the area became a strict "penalty-only" zone (20260905_110356). 

However, this success uncovered a new RL local optimum: the **Lufbery Circle**. Because `survival_reward` was set to `1.0` (granting `+0.05` per step for staying alive), the agents realized that fighting was risky. Instead, they mutually agreed to maintain a distance of ~1100m, endlessly circling each other for the entire 3000-step episode duration (resulting in a high ~7% truncation rate) to farm a massive `~+150` survival reward.

### Exp 11.6: Aggressiveness via Time Penalty

**Goal:** Break the "Lufbery Circle" local optimum discovered in Exp 11.5. Force the agents to stop farming survival points and aggressively resolve engagements. (20260904_144112 (there is not cutting off the delta_energy_reward), 20260905_110356)

**Changes:** 
1. Created `exp11.6_stage4_aggressiveness.yaml`.
2. Disabled `survival_reward` (set to `0.0`).
3. Introduced a `time_penalty` set to `1.0` (which deducts `-0.025` points per step). This acts as a constant bleed effect. 

**Expected Outcome:** 
With the constant negative bleed, agents will no longer be able to passively circle each other to farm points. The only way to stop the "bleeding" will be to quickly maneuver into a WEZ (Weapon Engagement Zone) to score positive offensive points and end the dogfight with a kill. We expect truncation rates to drop near zero and offensive tracking times to skyrocket.

**Results (at ~40M Steps):** 
1. Lufbery Circle Broken: The introduction of the constant time_penalty successfully eliminated the passive point-farming loop. Agents now actively close the distance rather than circling endlessly.
2. Hesitation and Head-on Collisions: While the agents successfully merge, they still exhibit hesitation and lack the required aggression to secure decisive tactical kills. Furthermore, the nose-to-nose collision problem persists during self-play merges, as both agents refuse to break off.
3. Flawless Scripted Evaluation: A deterministic evaluation (20 episodes each) was conducted against all six scripted dummy opponents (straight, weaving, defensive, aggressive, jinking, break_extend). The agent achieved a perfect 100% win rate across the board with 0 crashes and 0 truncations. This proves the agent has completely mastered BFM against predictable/scripted targets, confirming that the remaining passivity and collision issues are strictly artifacts of the self-play "Game of Chicken" dynamic.

### Exp 11.7: Advanced Aggressiveness & Anti-Collision Tuning

**Goal:** Agents were successfully closing the distance but acting too passively instead of committing to an attack. Furthermore, instances of nose-to-nose collisions were still occurring during merges. The goal is to force the agent to be highly aggressive for tactical kills while strictly avoiding these head-on collisions. (20260905_230308)

**Changes:** (There were no updates to the code; only the weights were changed.)
1. Decreased distance_reward to 0.5.
2. Increased offensive_reward to 1.2 and heavily boosted wez_reward to 3.0.
3. Increased victory_reward to 2.0 and defeat_penalty to 2.0.
4. Raised danger_penalty to 1.3.
5. Increased collision_penalty, proximity_penalty, and crash_penalty to 2.0.

Model	        Başlangıç	  Win	      Defeat	  Çarpışma	  Çakılma
110356 @ 40M	RANDOM	    40.6%	    24.7%	    17.2%	      16.8%
110356 @ 40M	NEUTRAL	    31.7%	    19.6%	    18.3%	      30.2%
110356 @ 40M	OFFENSIVE	  68.7%	    7.7%	    0.0%	      23.6%
110356 @ 40M	DEFENSIVE	  38.3%	    34.5%	    2.3%	      24.9%
110356 @ 100M	NEUTRAL	    33.8%	    20.6%	    8.9%	      36.6%
110356 @ 100M	DEFENSIVE	  29.6%	    24.5%	    4.5%	      41.5%
230308 @ 50M	DEFENSIVE	  14.3%	    74.9%	    3.8%	      6.6%
230308 @ 100M	DEFENSIVE	  30.2%	    30.9%	    2.1%	      36.8%


+++ stall cezası eklenecek

### Exp 11.8: Energy Trend Penalty + TTC Head-on Fix

**Goal:** RL-cross-play eval (not visible in the scripted-bot eval, which stays ~100% win) showed two failure modes: a heavy DEFENSIVE-start crash rate (11.6/110356 @100M: 41.5%, 11.7/230308 @100M: 36.8%), and a NEUTRAL/mirror-start collision rate up to 100% between closely-matched checkpoints. Also address a known reward flaw: `wez_reward` paid a flat rate anywhere inside the 15° WEZ cone, so there was no incentive to tighten a shot once inside it.

**Hypothesis:**
1. *Crash*: rollout-debug repros of DEFENSIVE-start crashes (`tasks/debug_runs/defensive_crash_repro`, `defensive_crash_stallprobe*`) showed AoA staying 8-16° the whole episode (nowhere near ~25° stall) while specific energy fell monotonically ~25,600→~3,200 ft over ~900 steps — a controlled but unsustainable sustained-G scissors, not a stall. `delta_energy_reward` (relative to opponent) totaled ~0 since both agents bled together; `low_altitude_penalty` only engaged in the last ~200 steps, too late. A rolling-window *own* energy-trend penalty should catch this early and lower the crash rate.
2. *Collision*: a same-checkpoint NEUTRAL mirror match hit 100% collision (`tasks/debug_runs/neutral_mirror_collision_repro`) — both sides accelerated straight at each other the whole time (`distance_reward` total was positive, `danger_penalty`/`proximity_penalty` only engaged in the last few hundred ft). Classic symmetric self-play "chicken game": neither side has an angle to lose by holding course. Penalizing the closure earlier, only in that specific mutual-head-on geometry, should break the deadlock without touching legitimate offensive closures (which always have an angle advantage).
3. *Flat WEZ reward*: a policy that reaches 14.9° ATA gets the same reward as one at 0.1° — no incentive to refine the shot. Scaling the reward up as ATA tightens (quadratically, matching the already-tracked `fine_aim_time`/`very_fine_aim_time` eval tiers) should push the policy toward tighter, more lethal tracking instead of settling for "good enough."

**Changes (`tasks/dogfight/dogfight.py`):**
1. New `energy_trend_penalty` component: rolling 100-step (~6.7s) window of each agent's own specific energy; a sustained net loss over the window is penalized (capped at a 5000 ft loss). A clean dive/zoom (altitude traded for airspeed, energy conserved) is not penalized — only genuine dissipation is. Kept as its own weight, separate from `low_altitude_penalty`/`delta_energy_reward` (three different questions: near ground now? / advantage vs opponent? / my own energy trend?).
2. New `is_mutual_headon` gate (both agents' ATA < 60°, i.e. neither has a tail-aspect advantage — never true during a real offensive closure). Under this gate: `distance_reward` is capped at 0 inside 6000 ft (no reward for closing further), and `proximity_penalty` (same existing weight, no new key) now takes the max of its old close-range trigger (200-500ft) and a new time-to-collision trigger (ramps up under TTC < 3s) — verified in a repro to start firing at ~4100ft instead of ~500ft.
3. Fine Aim multiplier on `wez_reward` (same existing weight, no new key): 1.0x at the old 15° edge, ramping quadratically to 3.0x at a perfect 0° lock. Verified live: a WEZ hold against a scripted opponent paid 2.18-2.42/step instead of a flat 2.0.

**Results (100M steps, `eval_advanced.py` vs the same 4-pool cross-play matrix):**
1. *Collision — fixed.* Overall Section 2 collision rate nearly halved (7.0%→3.2%), DEFENSIVE-start collision eliminated entirely (4.5%→0.0%). The exact same-checkpoint NEUTRAL mirror repro that hit 100% collision pre-fix (`tasks/debug_runs/neutral_mirror_collision_repro`) now scores 0/10 collision, 8/10 win on the Exp 11.8 final checkpoint. TTC/head-on fix confirmed working as designed.
2. *Crash — only partially fixed, and a new regression appeared.* DEFENSIVE crash improved 41.5%→33.9%, NEUTRAL crash 36.6%→16.1%, but DEFENSIVE **win rate collapsed 29.6%→11.0%** and **defeat rose to 55.1%** (from ~25-31%) — the agent stopped crashing/colliding as much but now mostly just gets legitimately shot down instead of recovering. `Fine(<3°)`/`VeryFine(<1°)` aim time in DEFENSIVE matchups measured **exactly 0.00** across all 67 cross-play pairings — the agent never once achieved a tight tracking lock from a defensive start.
3. A same-opponent rollout-debug repro (`tasks/debug_runs/exp118_defensive_crash_repro`) on the final checkpoint showed the *identical* failure mechanism as before the fix (monotonic ~700-step altitude bleed, AoA still 8-13°, not a stall) and `energy_trend_penalty`'s accumulated per-episode total was statistically unchanged (~-299 vs ~-299/-306 pre-fix) — i.e. the agent had not learned to reduce it at all despite the full 100M-step run.
4. **Root cause found**: `ic_mode` is never set anywhere in `ppo_training.py`/`cont_train.py`, so every Stage 4 experiment to date (11.1-11.8, with no exception) trained exclusively on the `"random"` initial-condition generator, which draws each agent's yaw independently and uniformly over 0-360° — the aligned, sustained DEFENSIVE/NEUTRAL geometries `eval_advanced.py` tests are essentially probability-zero at a random reset. The agent has never practiced recovering from a severe, sustained disadvantage; this plausibly explains both the win-rate collapse (never-practiced skill) and why `energy_trend_penalty` produced no measurable change (near-zero relevant training data to act on). See Exp 11.9.

Config: `exp11.8_stage4_refinement.yaml`, reward profile matches Exp 11.6 (11.7's weights were not kept), `energy_trend_penalty: 1.0` added. Warm-started from the **Stage 3 checkpoint** (`stage3_selfplay/ppo_dogfight_99998720_steps`) — the same base as Exp 11.6/11.7, not Exp 11.6's own 100M-step self-play result, since that checkpoint already carries the exact pathologies being fixed here and building on top of it risks compounding bad habits baked in under the old reward. Also keeps this an equal-budget (100M steps from Stage 3) A/B against 11.6/11.7.

### Exp 11.9: IC Mode Mixing + Danger Penalty Symmetry

**Goal:** Test whether Exp 11.8's DEFENSIVE win-rate collapse and stalled `energy_trend_penalty`/fine-aim learning are caused by the training distribution never containing the DEFENSIVE/NEUTRAL/OFFENSIVE geometries at all, rather than by the reward shaping itself. Also close a symmetry gap noticed after shipping the Fine Aim multiplier: the penalty for being tracked has no equivalent precision scaling.

**Hypothesis:** `_get_initial_conditions`'s `"random"` mode draws each agent's yaw independently and uniformly over 0-360°, so the aligned six-o'clock chase (DEFENSIVE) or head-on (NEUTRAL) geometries used in eval are essentially never sampled at reset — confirmed by grepping the training scripts: `ic_mode` is set nowhere outside `eval_advanced.py` and ad hoc debug scripts. Giving the agent actual repeated practice at these geometries (`ic_mode="mixed"`, weighted 40% random / 15% offensive / 20% neutral / 25% defensive — DEFENSIVE weighted highest as the worst-performing category, OFFENSIVE lightest since it's already ~solved) should let it develop a genuine defensive-recovery skill and let `energy_trend_penalty` finally see relevant training data. Expect: DEFENSIVE win rate and Fine/VeryFine aim time to rise from Exp 11.8's near-zero, `energy_trend_penalty`'s per-episode total to start shrinking over training (not stay flat at ~-300 like in 11.8), RANDOM/OFFENSIVE numbers to stay roughly flat (never the problem).

**Changes:**
1. `SelfPlayDogfightEnv.__init__` gained an `ic_mode` parameter (default `"random"`, backward compatible); `_get_initial_conditions` resolves `ic_mode="mixed"` via `np.random.choice(IC_MIXED_MODES, p=IC_MIXED_WEIGHTS)` per episode reset, independent of the existing 5%-scripted-anchor-opponent draw (so both the 95% self-play and 5% anchor episodes get the IC mix for free, no special-casing needed).
2. `DogfightExperimentConfig` gained an `ic_mode` field (validated against the same 5 values); `ppo_training.py`/`cont_train.py` now pass `cfg.ic_mode`/`original.get("ic_mode", "random")` through to the env constructor.
3. New config `exp11.9_stage4_ic_mix.yaml`: reward profile matches Exp 11.8 (all three of its fixes stay active — they're code, not config) with two deltas: `ic_mode: mixed` (the main variable under test), and `energy_trend_penalty` lowered 1.0→0.5 just before launch (not part of the original isolated-test plan — flag this when reading results, since it's a second simultaneous change). Warm-started from the Stage 3 checkpoint (same base as 11.6/11.7/11.8, not 11.8's own 100M-step result), for the same reason 11.8 itself avoided building on 11.6's checkpoint: 11.8's final model has 100M steps of "never practiced defensive recovery" already baked in.
4. Danger Penalty symmetry fix (no new weight, same style as the Fine Aim multiplier): `danger_p` while inside the opponent's WEZ was flat `-2.0*weight` regardless of `opp_ata_rad` — sitting at the loose 15° edge of their cone cost the same as being dead-center in their sights, giving no escalating incentive to break the lock before it tightened. Now ramps 1.0x-3.0x quadratically as `opp_ata_rad` tightens toward 0° (same shape/cap as `FINE_AIM_MAX_MULT`). Verified live: a defending agent's `danger_penalty` varied -4.97 to -2.35 over one WEZ hold instead of a flat -2.0.

Config: `exp11.9_stage4_ic_mix.yaml`. Warm-started from the Stage 3 checkpoint (same base as 11.6/11.7/11.8), not from 11.8's own 100M-step result.

**Results (100M steps):**
1. *IC-mix hypothesis confirmed, decisively, mid-run.* Training-time per-scenario winrate (new `winrate/ic_*` TensorBoard tags): DEFENSIVE climbed 16.7%→48.5%→74.9%, **peaking at 81.1% (33-45M)** — on par with/better than RANDOM (71.3%) and NEUTRAL (66.1%) in the same window, crash down to ~1-2%. Direct confirmation that lack of practice, not reward shaping, was the primary constraint on DEFENSIVE.
2. *But it degraded late.* By 90-100M, DEFENSIVE fell back to 48.2% win / 44.8% defeat, while OFFENSIVE stayed flat at 97-99% the *entire* 100M run. Likely a self-play arms-race effect: DEFENSIVE (must overcome a disadvantage against whatever the league pool samples) is structurally more exposed to an ever-strengthening opponent pool than OFFENSIVE (starts ahead, largely insulated). Compounded by policy `std` shrinking monotonically all run (0.122→0.101→0.087 across the last 3 windows, `ent_coef=0.0` so nothing opposes it) and `approx_kl`/`clip_fraction` both *rising* late (0.011→0.014, 0.137→0.170) — less exploration exactly when the opposition got hardest.
3. `energy_trend_penalty` (weight 0.5) softened only modestly: peak -154 (5-10M) → -124 (33M) → -90 (100M), a real but not dramatic reduction — the "agent isn't clearly learning to act on it" pattern from 11.8 persisted, just less severely.
4. **New failure mode surfaced, unrelated to DEFENSIVE geometry.** A same-opponent rollout-debug repro (11.9's final checkpoint, OFFENSIVE start, vs an old undertrained 11.6-era checkpoint never seen in 11.9's own self-play lineage) showed the tested agent dominating positionally (`offensive_reward` peaked ~1.0) but unable to convert to a WEZ lock — a repeated close/overshoot/re-engage cycle (`distance_reward` oscillating ±0.5, two sharp `proximity_penalty` spikes) bled both aircraft's energy into a mutual crash at ~750 steps. Shows the "unresolved engagement → energy bleed → crash" mechanism isn't specific to the DEFENSIVE role or fixed by ic_mode alone — it recurs against any opponent style the agent's own self-play lineage never exposed it to. See Exp 11.10.

**Verdict — pure `random` vs. `ic_mode="mixed"`: mixed wins decisively, no ambiguity.** 11.6/11.7/11.8 (all trained on pure `random`) never exceeded DEFENSIVE win 11-30%, crash stayed 34-41%, and Fine(<3°) aim time was measured at exactly 0.00 across 67 cross-play matchups — the skill was simply never practiced. 11.9 (mixed) peaked at DEFENSIVE win 81.1% mid-run, and even at its worst point (48.2%, after the late-training arms-race degradation above) still beat every pure-`random` model's best-ever result by a wide margin. Reverting to pure `random` is not on the table; the open question is only how to tune the *mix* (see Exp 11.10's notes on why the ratios were left untouched there), not whether to have one.

### Exp 11.10: Recovery Reward

**Goal:** Give the agent an unconditional, unilateral incentive to arrest a dangerous descent and climb back to safety, regardless of the opponent's behavior or whether the current engagement is resolving — directly targeting the "our own agent's altitude hits the floor" fact from Exp 11.9's findings above (points 4-5), independent of how those episodes get classified.

**Hypothesis:** Every existing altitude/energy mechanism is purely punitive or misgated for this purpose: `energy_trend_penalty`/`low_altitude_penalty` say "this is bad" but never "this correction is good"; `delta_energy_reward` is opponent-relative *and* gated to `current_alt >= 3000ft` — exactly backwards, since it goes silent right where the agent most needs a positive signal. A new `recovery_reward` — unconditional credit for positive climb rate whenever below 5000ft, independent of the opponent's state — should give the agent an always-available "bail out" behavior. Expect crash rate (including the mutual-crash cases `classify()` currently hides) to drop in DEFENSIVE and in cross-lineage matchups like the OFFENSIVE-vs-old-checkpoint case that surfaced this round, without hurting WEZ/victory rates (the reward only fires below 5000ft, so normal high-altitude BFM is untouched).

**Changes (`tasks/dogfight/dogfight.py`):**
1. New `recovery_reward` component: `RECOVERY_ALT_THRESHOLD_FT=5000.0`, pays `clip(climb_fps / RECOVERY_CLIMB_NORM_FPS(200), 0, 1) * weight` whenever `current_alt < 5000ft`, zero otherwise (including when diving). Verified live: gated correctly (exactly 0 at 6000ft regardless of climb rate) and scales correctly with the FDM's actual `velocities/h-dot-fps` post-step.
2. `IC_MIXED_WEIGHTS` also rebalanced 40/15/20/25 → 55/10/15/20 (random/offensive/neutral/defensive), toward more general RANDOM exposure now that DEFENSIVE has already gotten its practice boost — not a fix for anything broken, just a secondary tweak riding along with the main recovery-reward test.
3. `low_altitude_penalty` changed quadratic → linear (same 3000ft onset, same -1.0 cap at 1000ft) since the quadratic shape was too weak through the top half of the zone (e.g. only -0.06 at 2500ft) — the same "too late" problem `recovery_reward` targets from the other direction.

Config: `exp11.10_stage4_recovery.yaml`. Same profile as Exp 11.9 (`energy_trend_penalty: 0.5`) plus `recovery_reward: 1.0` and the rebalanced `ic_mode` weights above. Warm-started from the Stage 3 checkpoint, not from 11.9's own 100M-step result, for the same reason each prior Stage 4 experiment made that choice.

**Results (eval, 90M steps so far — `20260912_151838@90M` vs 78 historical checkpoints):**
1. Crash rate (Çak%) dropped sharply vs both 11.8 and 11.9 in every scenario except NEUTRAL (already fixed in 11.8): DEFENSIVE 33.9→34.3→**5.6**, OFFENSIVE 19.4→34.4→**10.4**, RANDOM 20.9→33.8→**18.6**. Confirms `recovery_reward`, not 11.9's `ic_mode` mixing, was the fix that actually worked — 11.9 alone left DEFENSIVE crash unchanged and made RANDOM/OFFENSIVE *worse*.
2. Traded for Defeat, not Win: TOPLAM Defeat 34.9→30.3→**41.0**; DEFENSIVE Win only 11.0→19.4→**14.4** despite crash collapsing. Rollout-debug confirmed why: a DEFENSIVE repro denies the opponent's shot for 725/741 steps and ends with *more* energy than the attacker (+2765 to +2777 across 3 runs), but `offensive_reward` never turns positive once in the whole episode — good survival, no conversion capability. Motivates Exp 11.11.
3. Caveat: `n` differs per model (`eval_advanced.py`'s `run_folders` opponent pool grew 47→81 checkpoints across when each eval file was generated) — cross-experiment comparisons aren't against an identical opponent set.

Çak% (çakılma) — senaryo bazında 11.8 → 11.9 → 11.10:
Senaryo	11.8	11.9	11.10
RANDOM	20.9	33.8	18.6*
NEUTRAL	16.1*	17.2	17.7
OFFENSIVE	19.4	34.4	10.4*
DEFENSIVE	33.9	34.3	5.6**

Ama bedelsiz değil — TOPLAM'a bakınca:
Senaryo	11.8	11.9	11.10
Win%  	38.5	35.9	40.3 (en iyi)
Defeat%	34.9	30.3	41.0 (en yüksek -)
Çak%  	22.6	29.9	13.1 (en iyi)


### Exp 11.11: Reversal Bonus + Disengage Gate

**Goal:** Close the conversion gap found in 11.10 (Results point 2) — the agent survives now but never turns a bad angle into a good one, and is penalized for extending out of a fight it isn't winning.

**Hypothesis:** Two structural gaps, both confirmed in the same 11.10 DEFENSIVE-defeat repro (`offensive_score <= 1.0` and `distance_reward < 0` for nearly the entire 741-step episode): (1) `offensive_reward` only pays for the *current* angle, never for the act of improving one, so a 700+-step disadvantage gets zero distinct credit for narrowing. (2) `distance_reward` penalizes opening range unconditionally — the defender attempted to extend 200 times and was taxed -0.432 average (near the -0.5 cap) every single time, even though disengaging from a fight it was never winning was the correct move. A reversal bonus on `offensive_reward` and a disengage gate on `distance_reward`, both activating only at-or-below neutral, should let the agent get credit for clawing back and actually afford bailing out — without softening the "press your advantage" pressure OFFENSIVE's win rate depends on.

**Changes (`tasks/dogfight/dogfight.py`, formula edits to existing terms — no new `reward_weights` key):**
1. `offensive_reward`: added a reversal bonus, `delta_off * REVERSAL_SCALE(50.0)`, on top of the existing `(offensive_score - 1.0)` level term (same weight), whenever `offensive_score <= 1.0` and improving step-over-step. New `_prev_offensive_score` state (mirrors `_prev_action`). Verified live on the 11.10 repro: episode total went -265.60 → -193.20 (a real, non-swamping ~27% shift).
2. `distance_reward`: opening-range penalty relieved to 0.0 (never rewarded, only relieved) when `current_dist < offensive_gate_outer_ft` and (`norm_delta_energy < 0` or `offensive_score <= 1.0`) — mirrors the existing head-on cap's style. Verified live on the same repro: episode total went +62.58 → +160.47.

Config: `exp11.11_stage4_reversal.yaml`. Same reward profile as Exp 11.10 (no weight changes). Warm-started from the Stage 3 checkpoint, same reasoning as every prior Stage 4 experiment.

**Results (eval, 75M steps — final, `20260914_003101@75M`):**
1. RANDOM/NEUTRAL improved clearly over 11.10 (Win 40.1→**52.7** / 33.1→**59.6**, Çak 18.6→**8.5** / 17.7→**7.1**), OFFENSIVE flat (73.7→73.2).
2. DEFENSIVE collapsed instead (Win 14.4→**4.7**, Defeat 73.2→**90.6**). Repro-traced cause: `distance_reward`'s closing side has no angle awareness — the agent walked straight into a bad-angle merge (offensive_score plateaus ~0.5 the whole approach) while `distance_reward` stayed capped at +0.5 the entire way in, then got WEZ-locked within ~150 steps. Splitting the episode in half showed `offensive_reward` (the reversal bonus) contributes almost nothing during this dangerous phase — `distance_reward` alone drives it. See Exp 12.

### Exp 12: IC randomization for NEUTRAL/OFFENSIVE/DEFENSIVE

**Why:** `_get_initial_conditions` left NEUTRAL/OFFENSIVE/DEFENSIVE almost completely fixed (identical altitude/speed/heading every episode, only a tiny ±0.05rad attitude noise *shared* between both agents) — self-play only ever drilled one exact point per geometry. That's exactly the kind of setup a narrow, non-generalizing shortcut can latch onto (see the `distance_reward` exploit that collapsed DEFENSIVE in Exp 11.11 — a strategy that only had to work at one fixed geometry, not across a distribution). RANDOM, which was already fully varied, never showed that kind of collapse.

More generally: **training and evaluating on a single fixed scenario is not methodologically sound for RL.** On the training side, a fixed IC gives self-play a single point to overfit/memorize rather than a distribution to generalize over — any shortcut that happens to work at that one geometry gets reinforced with nothing to make it fail elsewhere, since elsewhere never occurs. On the evaluation side, deterministic policy + deterministic IC means every one of the "10 episodes" per (checkpoint, scenario) pair in `eval_advanced.py` was literally the same trajectory repeated, not 10 independent samples — which is exactly why we saw two checkpoints only 5M steps apart in the same lineage swing from 10/10 wins to 10/10 losses on NEUTRAL and DEFENSIVE: not real variance, just which side of one knife-edge point that specific checkpoint happened to land on. Neither the training exposure nor the eval statistics were trustworthy under a single fixed scenario.

**Change:** A shared random altitude/speed base (`shared_alt`∈[10000,20000], `shared_vc`∈[350,450] — same range as RANDOM) plus an independent ±25% per-agent deviation; independent per-agent pitch/roll noise (previously both agents shared one draw); and independent ±15° per-agent yaw noise (sized to match the WEZ cone so it can't blur a scenario's identity). The geometry itself (the angular/positional relationship that defines "which scenario") stays fixed — only energy state and attitude vary.

**Verification (100 draws × 3 scenarios, `offensive_score` read from the real physics engine):**

| Scenario | offensive_score (0=worst, 1=neutral, 2=best) | Reading |
|---|---|---|
| NEUTRAL | min=0.96, median=1.00, max=1.07 | Tight band around neutral — clean |
| OFFENSIVE | min=1.45, median=1.79, max=1.96 | Always clearly advantaged, a strong edge even in the worst draw |
| DEFENSIVE | min=0.02, median=0.20, max=0.57 | Always clearly disadvantaged, still below neutral even in the best draw |

None of the 300 draws crossed into a different category (OFFENSIVE never dropped to neutral-or-worse, DEFENSIVE never rose to neutral-or-better), and none started already inside WEZ range at reset.

**Note — comparability:** eval results from before this change (11.6-11.11) and after (12+) are no longer directly comparable — NEUTRAL/OFFENSIVE/DEFENSIVE themselves now represent a wider scenario distribution, not the same fixed point. Same caveat as the `run_folders` composition drift already noted (see Exp 11.10 Results, point 3) — read cross-experiment comparisons with that in mind. (Additionally, a minor bug regarding the opponent's number of collisions was identified and fixed in the eval advanced code.)

### Exp 12.0: Distance Reward Advantage-Gating

**Goal:** Fix the `distance_reward` exploit that collapsed DEFENSIVE in 11.11. See Exp 12 above for the related IC-randomization change, implemented alongside this. (20260914_233128)

**Hypothesis:** `distance_reward`'s closing side pays the same +0.5 cap regardless of angle — closing while badly-angled is rewarded identically to closing while advantaged. Scaling `distance_reward` (both closing and the existing opening-penalty relief) by how disadvantaged the agent currently is, in both angle and energy, should remove the incentive to rush into a bad merge without touching the term once actually advantaged.

**Changes:**
1. `tasks/dogfight/dogfight.py`, formula edit to `distance_reward`
```python
angle_frac = clip(offensive_score, 0, 1)
energy_frac = clip(1.0 + norm_delta_energy / 0.2, 0, 1)
advantage_frac = 1.0 if angle_frac >= 1.0 else (angle_frac + energy_frac) / 2.0
if current_dist < HEAD_ON_CAP_FT:
    dist_reward *= advantage_frac ** 2
```
Quadratic, not linear: cuts hardest exactly at the mediocre "half-improved" plateau where the exploit sat (~75% cut at offensive_score=0.5) while barely touching near-neutral states. Angle-gated (skipped once offensive_score>=1.0) so OFFENSIVE's press-the-advantage pressure is untouched. Energy only matters while angle is still bad, and is *averaged* (not min'd) with angle — a strong energy edge can partially offset a still-recovering angle, instead of one bad factor alone zeroing everything. Replaces 11.11's binary disengage gate (hard 0/1) with one continuous formula covering both directions. K=0.2 taken from the worst `norm_delta_energy` actually observed in the 11.11 DEFENSIVE repros (~-0.15 to -0.2). Verified live: the same repro's dangerous-phase (step 80-160) `distance_reward` total went +39.26 → +4.92.
2. NEUTRAL/OFFENSIVE/DEFENSIVE IC randomization also implemented this round (`_get_initial_conditions`) — see Exp 12 above for the full rationale/verification.

### Exp 12.1: Shrink HEAD_ON_CAP_FT (6000 -> 3500 ft) (20260916_204943)

**Goal:** Reduce NEUTRAL's win-rate drop under Exp 12.0 (11.11@75M: 51.6% -> 12.0@144M: ~34-40%).

**Hypothesis:** `HEAD_ON_CAP_FT` gates both the mutual-headon zero-cap and the advantage-gating over a wide 6000ft band. Measured offensive_score distribution in NEUTRAL (144M ckpt, self-play mirror, 20 episodes) shows the policy compressing toward a "safe near-neutral" zone instead of committing to press an advantage: `[1.05,1.10)` bucket at 8.1% vs 3.4% (11.11) / 5.9% (11.9) -- elevated, new behavior, not present pre-Exp-12. Rollout footage also shows the aircraft don't actually close head-on/straight at each other during these merges, so the full 6000ft gating range is wider than the geometry needs. Shrinking the range should leave the gates active near the real danger zone (WEZ starts at 3000ft) while giving the policy more room to commit to an advantage further out.

**Changes:** 
1- `HEAD_ON_CAP_FT = 6000.0` -> `3500.0` (`tasks/dogfight/dogfight.py`). Same constant drives both gates, so both narrow together; kept a 500ft buffer above the 3000ft WEZ boundary rather than setting it flush.
2- `HEAD_ON_GATE_RAD` 60° -> 30° (same file). 60° was catching moderately-angled merges as "mutual head-on" and zero-capping their closing reward too, not just true nose-to-nose racing -- narrower cone should leave angled merges to the (already existing) continuous advantage-gating instead of the harsher hard zero-cap. 60 is too large.

**Risk to watch:** narrows the range where bad-angle closing is suppressed, so DEFENSIVE Çak% (crash rate) needs to be checked post-run — if it climbs back up, 3500 was too aggressive a cut from 6000.

**Results** (`eval_advanced.py`, fixed shared opponent pool, step-matched: 12.0@74M vs 12.1@75M):

| Senaryo | Model | Win% | Defeat% | Çarp% | Çak% | KarşÇak% | RakipÇak% | TimeOut% | n |
|---|---|---|---|---|---|---|---|---|---|
| RANDOM | 12.0@74M | 47.5 | 27.3 | 3.3 | 6.8 | 0.0 | 10.8 | 4.4 | 1020 |
| RANDOM | **12.1@75M** | **49.1** | 30.1 | 3.1 | 7.1 | 0.2 | 9.2 | 1.3 | 1170 |
| NEUTRAL | 12.0@74M | 38.9 | 31.2 | 1.6 | 10.0 | 0.3 | 15.5 | 2.5 | 1020 |
| NEUTRAL | **12.1@75M** | **50.5** | 31.3 | 4.1 | **6.1** | 0.1 | **7.4** | 0.5 | 1170 |
| OFFENSIVE | 12.0@74M | 61.9 | 13.5 | 1.1 | 7.3 | 0.1 | 14.5 | 1.7 | 1020 |
| OFFENSIVE | **12.1@75M** | **69.2** | 12.8 | 2.4 | 6.9 | 0.0 | 7.8 | 0.9 | 1170 |
| DEFENSIVE | --12.0@74M-- | **26.9** | 48.5 | 2.3 | 8.9 | 0.1 | 11.1 | 2.3 | 1020 |
| DEFENSIVE | 12.1@75M | 23.5 | 54.3 | 2.2 | 9.8 | 0.0 | 9.8 | 0.3 | 1170 |
| TOPLAM | 12.0@74M | 43.8 | 30.1 | 2.1 | 8.2 | 0.1 | 13.0 | 2.7 | 4080 |
| TOPLAM | **12.1@75M** | **48.1** | 32.1 | 2.9 | 7.5 | 0.1 | 8.6 | 0.7 | 4680 |

Net: NEUTRAL +11.6 Win / OFFENSIVE +7.3 Win / RANDOM +1.6 Win / TOPLAM +4.3 Win, DEFENSIVE -3.4 Win (-5.8 Defeat, within existing noise band — see risk note above, not a clear regression). NEUTRAL RakipÇak% also normalized (15.5→7.4, back to the pre-Exp-12 range). Hypothesis confirmed for NEUTRAL/OFFENSIVE/RANDOM/TOPLAM; DEFENSIVE flat-to-slightly-worse, not improved.

### Exp 12.2: Energy Trend Penalty reworked  (20260918_040439)

**Problem:** rollout-debug review of the Exp 12.0/12.1 checkpoint showed the agent choosing wide, low-commitment turns even in winnable engagements — a sharper, harder-G turn would have closed the fight faster, but the old `energy_trend_penalty` taxed *any* sustained energy loss identically regardless of whether it bought anything, so the agent learned to just not spend energy. Same passivity this whole Exp 12 track has been fighting, just from a different reward term.

**Fix:** `energy_trend_penalty` no longer scores energy loss alone. Over the same ~6.7s window it now weighs both the agent's own specific-energy change and its `offensive_score` change together — gaining both is the best outcome, losing both is the worst, and spending energy for a real offensive gain is no longer penalized like before. This shape wasn't a first guess — several rounds of scenario tables and a 3D reward-surface visualization were used to find and fix two real issues before settling here: a hard 0/full cutoff at the boundary (replaced with a continuous weighted average), and an asymmetry where either "spent energy for a real win" or "banked energy while giving up ground" would net-penalize a case that shouldn't be, depending on which signal was weighted higher (offense ended up weighted higher — punishing a committed, decisive win was worse than the smaller reverse leak). That remaining leak (energy gained, offense given up a little, still net positive) is damped 3x rather than cut to a hard 0, since a hard cutoff right at the boundary reintroduces the same cliff problem from scratch.

* Formula (`tasks/dogfight/dogfight.py`): `e = clip(-energy_drop/7000, -1, 1)`, `o = clip(offensive_score_delta/0.7, -1, 1)` (both over the same 100-step window), `combined = 0.4*e + 0.6*o`, damped ÷3 when `e>0 and o<0 and combined>0`, `trend_p = combined * weight`. -> We don't want it to converge there.

Reward/penalty surface (rows = energy change over the window, + lost / - gained; columns = offensive_score change):

| Enerji \ Off | -0.7 | -0.3 | -0.1 | 0 | +0.1 | +0.3 | +0.7 |
|---|---|---|---|---|---|---|---|
| +7000 | -1.000 | -0.657 | -0.486 | -0.400 | -0.314 | -0.143 | +0.200 |
| +3500 | -0.800 | -0.457 | -0.286 | -0.200 | -0.114 | +0.057 | +0.400 |
| 0 | -0.600 | -0.257 | -0.086 | 0 | +0.086 | +0.257 | +0.600 |
| -3500 | -0.400 | -0.057 | +0.038 | +0.200 | +0.286 | +0.457 | +0.800 |
| -7000 | -0.200 | +0.048 | +0.105 | +0.400 | +0.486 | +0.657 | +1.000 |

Config: `exp12.2_stage4_energy_trend_reworked.yaml` — `energy_trend_penalty` raised 0.5→1.0 to compensate for the weighted-average formula diluting the raw energy signal vs the old pure-severity one; every other weight unchanged from 12.0/11.11. Warm-started from the Stage 3 checkpoint, same reasoning as every prior Stage 4 experiment.

**Training trajectory (tensorboard, 0-80M):** `energy_trend_penalty` improved sharply 0-34M (-70 → -22), plateaued 34M-55M, then softened again 55M-80M (-22 → -30s), with DEFENSIVE winrate/`offensive_reward`/`ep_rew_mean` softening over the same window — reminiscent of Exp 11.8/11.9's "stops learning after a while" pattern. Verified with a head-to-head checkpoint test instead (actual match outcomes, not the reward signal): the 80M checkpoint beats its own 55M "peak" self 65%-10%, and beats its own 10M self 90%-0% — so **the regression isn't real**, it's self-play non-stationarity (every 5M steps a new, progressively stronger snapshot joins the league pool, making pool-relative metrics look worse even as absolute skill keeps rising). The same test applied to the previous run (12.0+12.1, `20260916_204943`) showed no real regression there either (LATE 75M beats PEAK 50M 75%-25%), but with a clearly smaller absolute margin than 12.2 (LATE-vs-EARLY 70% vs 12.2's 90%) — both runs keep improving in a healthy way, but 12.2's trajectory is stronger.

**Results (`eval_advanced.py`, cross-play tournament against every checkpoint in the project's history):**

| Scenario | 20260911@50M | 20260914_0031@75M | 20260914_2331@144M | 20260914_2331@45M | 20260914_2331@74M | 20260914_2331@99M | 20260916@75M | **20260918(12.2)@90M** |
|---|---|---|---|---|---|---|---|---|
| RANDOM Win% | 40.5 | 50.6 | 46.0 | 34.3 | 47.5 | 47.9 | 49.1 | **53.9** |
| NEUTRAL Win% | 43.2 | **54.0** | 36.5 | 37.1 | 38.9 | 33.9 | 50.5 | 52.7 |
| OFFENSIVE Win% | 65.4 | 67.4 | 60.3 | 60.0 | 61.9 | 65.1 | 69.2 | **69.9** |
| DEFENSIVE Win% | 33.0 | 23.8 | 25.1 | 18.2 | 26.9 | 27.5 | 23.5 | **32.1** |
| **TOTAL Win%** | 45.5 | 49.0 | 42.0 | 37.4 | 43.8 | 43.6 | 48.1 | **52.1** |
| TOTAL Defeat% | 37.9 | 33.1 | 35.6 | 34.9 | 30.1 | 32.1 | 32.1 | **30.8** |

**Key takeaways:**

- **12.2 has the highest TOTAL Win% (52.1%) of any checkpoint in the project's history** — also the outright best on RANDOM and OFFENSIVE, and essentially tied for best on NEUTRAL with a 75M-old model (54.0).
- **DEFENSIVE recovered for the first time in months**: the entire Exp 11-12.1 lineage had been stuck in the 18-28% band; 12.2 pushes it to **32.1%** — nearly matching the single best point in the whole lineage, the earliest/rawest model (`20260911_124430@50M`, 33.0%).
- In the matchup-average metrics (us vs opponent), 12.2's **"advantage" gap (587.3 vs 400.5, +186.8) and WEZ-time gap (12.1 vs 7.2)** are the largest positive margins in the project's history — it isn't just winning more, it's winning more decisively.
- The same improvement shows up in DEFENSIVE specifically: our own WEZ time (6.9) is the highest in the lineage, and the opponent's WEZ time against us (11.0) is among the lowest — both getting tracked less and tracking back more. Not "solved," but its best state yet.

### Exp 12.3: Temporal observation stack (`use_temporal_stack`)

**Problem:** `energy_trend_penalty` is computed over a ~6.7s window, but the observation only ever exposes ~0.27s of history (the default 4-frame stack `[t-3,t-2,t-1,t]`) — the reward isn't a function of what the agent can see, which plausibly explains why it's historically been slow/inconsistent to learn (11.8, 11.9, and 12.2 itself all plateau/soften after initial gains).

**Fix:** same reward weights as 12.2, unchanged. Only the observation stack's composition changes: `SelfPlayDogfightEnv.use_temporal_stack` swaps `[t-3,t-2,t-1,t]` for `[t-100,t-2,t-1,t]` (`TEMPORAL_STACK_LAGS` in `dogfight.py`) — t-3 dropped as the most redundant of the old 4, the other three stay consecutive to keep short-term momentum estimation intact. t-100 matches `ENERGY_TREND_WINDOW_STEPS` exactly, and since own specific-energy and ATA/AA are already raw obs dims, this hands the network a strict superset of the two hand-computed deltas the reward itself uses. Observation width is unchanged (28×4=112, just a different 4 frames), so this is a plain full warm-start from Stage 3 like every prior Stage 4 experiment — no architecture surgery.

Config: `exp12.3_stage4_temporal_stack.yaml` — `stack_size: 1` (outer SuperSuit `frame_stack_v1` becomes a no-op; the env composes its own 112-dim internally). Verified via smoke tests: correct shapes/alignment for both the learner and the frozen league opponent, in both `use_temporal_stack` on/off (no regression to the existing path). `eval_advanced.py` updated to support evaluating same-format matchups (old-vs-old or new-vs-new); mixed old-vs-new matchups aren't valid yet since `use_temporal_stack` is a single env-wide flag, not per-agent.

**Also bundled in:** `wez_reward`/`danger_penalty`'s Fine Aim multiplier (`FINE_AIM_MAX_MULT`) changed from quadratic to linear in tracking angle. Exp 12.2's own eval telemetry: agent averages ~12 WEZ steps/episode but only 0.7 of those under 3° and 0.1 under 1° — over 94% of WEZ time is spent in the 3-15° band, where the old quadratic curve barely moved (15°→9° only went 1.0x→1.32x). Linear spreads the incentive across the whole cone instead of concentrating it near a 0° lock the agent almost never reaches.

**Result: goal not achieved.** First run (`20260919_024443`, Stage3 warm-start) opened with a severe crash spike (~44% of episodes at step 0, vs 12.2's ~3%) — repurposing the t-3 slot gave the inherited Stage3 weights a meaning they'd never seen, and control degraded until the network relearned it. Crash rate recovered but every quality metric (winrate, `energy_trend_penalty`, `ep_rew_mean`) plateaued hard around 25-45M and stopped improving; head-to-head checkpoint matches confirmed this was real, not just a tougher self-play pool (unlike 12.1/12.2, where the same test showed healthy monotonic improvement) — LATE couldn't beat EARLY convincingly (~45-50% winrate, high draw rate) despite beating PEAK.

Restarted (`20260919_141208`) from the 40M checkpoint with a fresh optimizer/league pool and `reset_log_std: 0.5`, to see if it was stuck rather than structurally capped. This broke past the original plateau (winrate/`energy_trend_penalty` both improved beyond the 40M ceiling) — but then plateaued and declined again on its own, peaking around 25-30M and softening afterward, with the same non-transitive, weak LATE-vs-EARLY head-to-head result recurring. Rollout telemetry explained the mechanism: the agent flies one continuous, uninterrupted altitude/energy bleed per episode (not oscillation) rather than a stable pattern, and `g_limit_penalty` degrades steadily over training (-0.5 for 12.2 vs -6.6 for this run by 36M). Verdict: repurposing t-3 for t-100 carries a persistent structural cost, not just a one-time warm-start transient — moving to an additive design instead of a replacement (Exp 12.3.2).

### Exp 12.3.2: Additive temporal stack (`temporal_stack_lags=(100,3,2,1,0)`) (20260920_085039)

**Hypothesis:** 12.3's failure came from *repurposing* the t-3 slot, not from adding t-100 itself — a network that keeps the original `[t-3,t-2,t-1,t]` block intact and gets t-100 as a genuine 5th frame should warm-start cleanly (no wrong prior) and avoid the non-transitive head-to-head weakness seen in both 12.3 attempts.

**Fix:** `temporal_stack_lags=(100,3,2,1,0)`, 28×5=140-dim obs (up from 112). Warm-started via a one-off "widening surgery": zero-init the new 28 leading input columns of `mlp_extractor.policy_net.0`/`value_net.0`, copy the donor's existing 112 columns unchanged into the trailing block — verified mathematically behavior-preserving (0.0 max action-mean diff vs donor on reset). Donor = Stage3's raw checkpoint (`stage3_widened_seed`), per explicit choice to avoid inheriting any of 12.2's own idiosyncrasies. `VecNormalize.load()`'s obs-shape assertion (blocks loading a 112-dim `.pkl` into a 140-dim venv) fixed with a fallback that copies just `ret_rms` from the old object.

**Results at 90M steps (`ppo_dogfight_89998848_steps`):**

- **PEAK/LATE/EARLY tournament** (same method as 12.2/12.3): LATE-vs-EARLY 55%, LATE-vs-PEAK 60%, PEAK-vs-EARLY 75% — non-transitive weakness still present but improved vs both prior 12.3 attempts (45%, then 50%).
- **Direct 12.2-vs-12.3.2 match** (both @90M, mixed-format via obs slicing, verified 0.0 alignment error), 100 episodes/scenario:

| Scenario | 12.2 win% | 12.3.2 win% | draw% |
|---|---|---|---|
| RANDOM | 25 | **52** | 23 |
| NEUTRAL | 38 | **47** | 15 |
| OFFENSIVE | **57** | 30 | 13 |
| DEFENSIVE | 18 | **73** | 9 |
| **TOTAL** | 34.5 | **50.5** | 15 |

12.3.2 wins head-to-head overall — dominant in DEFENSIVE and RANDOM. By `ic_mode` definition (`_get_initial_conditions`, agent_1=12.2 here), **OFFENSIVE is 12.2's own starting-position advantage** (12.2 begins behind the opponent) and **DEFENSIVE is 12.3.2's** (12.2 begins in front, disadvantaged) — each model wins clearly in its own advantaged starting geometry, 12.3.2's margin (73% vs 18%) being the larger of the two.
- **`eval_advanced.py` cross-play vs the full historical pool:**

| | 12.2@90M | 12.3.2@90M |
|---|---|---|
| TOTAL Win% | **52.1** | 49.5 |
| TOTAL Defeat% | 30.8 | **26.4** |
| Win−Defeat margin | 21.3 | **23.1** |
| DEFENSIVE Defeat% | 49.1 | **41.7** |
| Own crash% / forced opp. crash% | 4.8 / 7.0 | 7.4 / 11.5 |
| Energy margin (us − opponent) | 1296 | 631 |

12.3.2 has lower raw Win% but lower Defeat% too (better net margin), with the DEFENSIVE improvement being the clearest, repeatable gain (also seen in the direct-match result above). Both checkpoints are the **two best in the project's history** by TOTAL Win% — next-best is 48.1%. Cost: a narrower energy margin and more crash-ending matches, consistent with `g_limit_penalty` remaining a persistent weak spot (behavioral ablation confirmed the network does use the t-100 signal, just weighted ~4x lighter than the core 112-dim block). Training ongoing past 90M; no final verdict yet.

### Exp 12.3.3: Recovery-reward gate fix + `reset_log_std=0.5` (`20260921_140802`)

**Hypothesis:** `recovery_reward` (pays for climbing below 5000ft) and `low_altitude_penalty` (only punishes below 3000ft) leave a free 3000-5000ft band — reward for climbing with no penalty for lingering there — that the agent can farm. Closing the gap (`RECOVERY_ALT_THRESHOLD_FT` 5000→3000, matching `low_altitude_penalty`'s own onset) should remove that exploit without touching anything else. `reset_log_std` 0.4→0.5 bundled in as a second, independent change (more warm-start exploration).

**Fix:** Same as 12.3.2 in every other respect — fresh warm-start from `stage3_widened_seed` (not from 12.3.2's own trained weights), same reward weights (`recovery_reward` still 1.0), same `temporal_stack_lags=(100,3,2,1,0)`, same everything else. Only `RECOVERY_ALT_THRESHOLD_FT` and `reset_log_std` changed.

**Gate fix confirmed working, durably:** `recovery_reward` (tensorboard) stayed 1-13 the whole run vs 12.3.2's 26-63 at matching steps — no relapse, the free-reward band is closed.

**45M = best single checkpoint in project history, then real (not just pool-relative) collapse by 95M:**

| | @45M | @95M |
|---|---|---|
| vs dummy bots, TOTAL Win% | **89.6** | 65.8 |
| vs dummy bots, TimeOut% | 8.8 | 31.7 |
| vs historical pool, TOTAL Win% | **53.9** (best ever, beats 12.2's 52.1) | 40.1 |
| vs historical pool, own-crash% | 7.2 | 15.7 |

`g_limit_penalty` worsened monotonically the whole run (-0.30@10M → -1.01@90M, tensorboard). Contrast with 12.2 over the same 45M→90M stretch: 12.2 **improved** (Win% 45.1→52.1, own-crash% 9.5→4.8) — opposite direction, so this isn't generic long-self-play decay, it's specific to this run. Diagnosis: self-play "specialization" — `winrate/overall` (relative to the run's own drifting league pool) stayed healthy (69-74%) the whole time and never flagged the absolute regression.

**PEAK(40M)/LATE(95M)/EARLY(10M) tournament:** LATE-vs-EARLY only 45% — the *worst* of all 4 temporal-stack attempts to date (12.3 orig. 45%, 12.3 restart 50%, 12.3.2 55%, this run 45%).

**Direct match, 12.2@90M vs this run's 45M checkpoint (100 eps/scenario):** TOTAL 37.5% (12.2) vs 49.0% (45M ckpt), consistent with 12.3.2's own 34.5/50.5 result. But per-scenario pattern **inverted** vs the pool-average comparison: OFFENSIVE 12.2 wins 76-19 (pool-average had this run ahead of 12.2, 74.5 vs 69.9), DEFENSIVE this run wins 72-19 (pool-average had it behind 12.2, 26.4 vs 32.1) — non-transitive matchup dynamics, pool-average and head-to-head tell different stories per scenario.

**Root cause of the 45M→95M collapse: unresolved.** `reset_log_std` 0.4→0.5 is only a ~10% std increase (e^0.5/e^0.4≈1.11), too small on its own to obviously explain the swing, and this run changed both the gate fix and `reset_log_std` simultaneously (confounded) on top of self-play's inherent single-seed variance — no isolated test has been run yet. Own-crash rate was already elevated at 45M (7.2% vs 12.2's 4.8%) before the late-run blowup, suggesting the instability was present from early on, not a late-onset event.

### Exp 12.3.4: Add t-50 + `ent_coef=0.001`, `reset_log_std=0.5` (`20260930_010732`)

**Hypothesis:** t-100 alone gives the net change but not the shape of the energy trend; adding t-50 (window midpoint) should let it learn the curvature too. Separately: 12.3.3's `train/std` shrank monotonically and unopposed all run (0.49@1M → 0.105@90M, `ent_coef=0.0`), crossing the Gaussian's zero-entropy point `σ=1/√(2πe)≈0.242` right at 30-40M — matching `train/entropy_loss`'s sign flip there exactly (-0.15@30M → +0.41@40M) — while `train/approx_kl` (0.0057→0.0164) and `train/clip_fraction` (0.039→0.219) both rose in lockstep: each fixed-size gradient step causes a growing relative policy shift as σ shrinks. `ent_coef` adds a `+ent_coef/σ` restoring force to the σ-gradient that strengthens as σ shrinks, so it should stop the collapse instead of letting it run unbounded.

**Changes:** `temporal_stack_lags=(100,50,3,2,1,0)`, 168-dim obs (widened seed `stage3_widened_seed_168`, zero-init t-100/t-50 blocks, 226,695 params vs 140-dim's 212,359). `ent_coef: 0.0→0.001` (calibrated against this project's own loss magnitudes: at `entropy_loss≈2.6`, 90M, `0.001×2.6=0.0026` ≈ same order as `train/policy_gradient_loss`, ~20% of total `train/loss` — a real but non-dominant correction). `reset_log_std: 0.5` (kept at 12.3.3's value rather than reverting to 0.4, since `ent_coef` now provides the restoring force — the long-run equilibrium σ shouldn't depend much on the reset value).

**Results at 55M (`ppo_dogfight_54999296_steps`), vs 12.3.3 (`20260921_140802`, `ent_coef=0`):**

| | 12.3.3@95M | **12.3.4@55M** |
|---|---|---|
| `eval_advanced.py` vs historical pool, TOTAL Win% | 40.1 | **60.8** |
| TOTAL Defeat% | 28.3 | **16.5** |
| TOTAL own-crash% | 15.7 | **4.4** |
| vs dummy bots, TOTAL Win% | 65.8 | **85.8** |

**PEAK(30M)/LATE(55M)/EARLY(10M) tournament:** LATE-vs-EARLY **90%**, LATE-vs-PEAK **75%**, PEAK-vs-EARLY **80%** — fully transitive, the cleanest result of the entire temporal-stack lineage (12.3→45%, 12.3 restart→50%, 12.3.2→55%, 12.3.3→45%), matching or exceeding Exp 12.2's own historical "90/65/80" pattern.

**Same tournament with LATE = 100M (final checkpoint), PEAK(30M)/LATE(100M)/EARLY(10M), n=20/pairing:** LATE-vs-EARLY **85%** (17-2-1), LATE-vs-PEAK **70%** (14-3-3), PEAK-vs-EARLY 65% (13-4-3; the same pair scored 80% in the 55M run above, so ±15 pts is the n=20 noise floor) — still fully transitive after the final 45M steps, no non-transitive regression. PEAK is the tensorboard (self-play-relative) peak: smoothed `winrate/overall` tops out at ~28.7M (0.818), nearest saved checkpoint 30M; it is not the strongest checkpoint (55M beats it 75-15 and 100M beats 55M 62-31, see round-robin).

**Direct round-robin at each run's best checkpoint** (all 4 `ic_mode`s, agent_1 = first-listed model; the first three rows 20 eps/scenario = 80/pairing, the 100M rows 25 eps/scenario = 100/pairing):

| Pairing (A vs B) | A win% | B win% | draw% |
|---|---|---|---|
| 12.3.4@55M vs 12.3.3@45M | **65.0** (B side) | 18.8 | 16.2 |
| 12.3.4@55M vs 12.3.5@30M | **56.2** | 35.0 | 8.8 |
| 12.3.5@30M vs 12.3.3@45M | **51.2** | 41.2 | 7.5 |
| **12.3.4@100M vs 12.3.4@55M** | **62.0** | 31.0 | 7.0 |
| **12.3.4@100M vs 12.3.3@45M** | **69.0** | 20.0 | 11.0 |
| **12.3.4@100M vs 12.3.5@30M** | **60.0** | 34.0 | 6.0 |

(First row: 12.3.3 was agent_1 and lost 18.8%-65.0% to 12.3.4@55M.) Transitive ordering **12.3.4@100M > 12.3.4@55M > 12.3.5@30M ≳ 12.3.3@45M**; the final checkpoint beats its own 55M by 62-31 instead of regressing. Per scenario, 100M vs 55M: RANDOM 19-4, NEUTRAL 14-9, OFFENSIVE 21-1, **DEFENSIVE 8-17** — as agent_1 in DEFENSIVE (the disadvantaged geometry) 100M loses to all three opponents (vs 55M 8-17, vs 12.3.3 8-12, vs 12.3.5 9-13), while winning OFFENSIVE 21-1 / 21-3 / 22-1; sides were not swapped, so read these per-scenario splits as geometry-driven, not model-driven.

**Training curves 55M→100M (tensorboard):**

| | 30M | 55M | 70M | 90M | 100M | 12.3.3@90M |
|---|---|---|---|---|---|---|
| `train/std` | 0.287 | 0.205 | 0.177 | 0.148 | **0.136** | 0.105 |
| `train/entropy_loss` | -0.48 | 0.58 | 1.07 | 1.64 | 1.90 | 2.59 |
| `train/clip_fraction` | 0.103 | 0.117 | 0.133 | 0.132 | 0.179 | 0.219 |
| `rewards/g_limit_penalty` | -1.08 | -3.33 | -5.12 | -5.40 | -3.69 | -1.01 |
| `rewards/recovery_reward` | 2.5 | 5.7 | 18.2 | 22.0 | 14.0 | 2.7 |
| `winrate/overall` | 0.81 | 0.82 | 0.69 | 0.74 | **0.80** | 0.74 |
| `rollout/ep_rew_mean` | 294 | 277 | 148 | 212 | **301** | 221 |

**Verdict: `ent_coef=0.001` slows the entropy collapse, it does not stop it.** `train/std` still falls monotonically (0.205→0.136 over 55M→100M, `entropy_loss` crosses zero at ~40M exactly as in 12.3.3) — it is just ~40% higher than 12.3.3's at the same step (0.148 vs 0.105 @90M) and `clip_fraction` ends lower (0.179 vs 0.219). Despite that, the late-run collapse of 12.3.3 did not reproduce: winrate/`ep_rew_mean` dipped at 70M (0.69/148) then recovered to the run's best at 100M (0.80/301), and the final checkpoint is the strongest in direct play. Two soft spots remain: `g_limit_penalty` is ~3-5x worse than 12.3.3's (bounded, nowhere near 12.3.5's -44), and `recovery_reward` drifted up to 14-22 at 70-100M (vs 12.3.3's ~3) — the gate-fix exploit may be partially reopening late in the run. Not yet measured: `eval_advanced.py` (dummy bots / full historical pool, own-crash%) on the 100M checkpoint — that is the test that exposed 12.3.3's late collapse, so it is the open check.

### Exp 12.3.5: Same as 12.3.4 but `reset_log_std=1.0` (`20260930_180100`)

**Hypothesis:** if `ent_coef=0.001` fixes entropy collapse, does starting from an even wider initial σ (1.0 instead of 0.5) help further, since the long-run equilibrium σ shouldn't depend much on the reset value once `ent_coef` is providing a restoring force?

**Changes from 12.3.4:** only `reset_log_std: 0.5→1.0`. Everything else identical (t-50, `ent_coef=0.001`, same seed).

**Result: clear failure — the hypothesis was wrong.** `train/entropy_loss` never even crosses zero through 90M (stays -3.8→-0.05, i.e. never reaches the "collapsed" regime 12.3.3 hit) — but this run is nonetheless the worst of the three:

| Metric (tensorboard) | 40M | 60M | 90M |
|---|---|---|---|
| `rewards/g_limit_penalty` | **-16.1** | **-41.3** | **-44.7** |
| `rollout/ep_rew_mean` | 186 | **-12.8** | **-75.4** |
| `winrate/overall` | 0.69 | 0.58 | **0.49** (below 50%) |
| `rewards/recovery_reward` | 29.0 | 31.3 | 23.8 (gate-fix exploit partly reopened) |

Too much initial action noise disrupts the warm-started Stage3 policy badly enough that it never re-converges to competent control — a different, worse failure mode than entropy collapse, not prevented by `ent_coef` at all.

**`eval_advanced.py` vs historical pool, TOTAL (30M, this run's actual peak — see tournament below):**

| | 12.3.3@95M | 12.3.4@55M | **12.3.5@45M** |
|---|---|---|---|
| Win% | 40.1 | 60.8 | 51.7–59.1* |
| Own-crash% | 15.7 | 4.4 | 7.8–11.5* |

*\*Depends on whether the historical pool includes 12.3.5's own other checkpoints: without them, Win%=59.1/Çak%=7.8; with them (facing its own earlier/later selves), Win% drops to 51.7 and own-crash rises to 11.5 — this run specifically struggles against itself at other training points, consistent with a generally fragile, low-control-margin policy that a competent opponent (even its own earlier self) exposes more than an average historical opponent does.*

**PEAK(30M)/LATE(85M)/EARLY(10M) tournament:** LATE-vs-EARLY 65%, **LATE-vs-PEAK only 30%** (12/20 draws — mostly inconclusive/chaotic, not clean wins or losses), PEAK-vs-EARLY 80%. Non-transitive: LATE has regressed below its own PEAK, reproducing (and worsening) the exact failure pattern `ent_coef` was supposed to fix.

**3-way round-robin:** 12.3.5@30M (its real peak, not LATE) still beats 12.3.3@45M 51.2%-41.2%, but loses to 12.3.4@55M 35.0%-56.2% and to 12.3.4@100M 34.0%-60.0% (see the 12.3.4 table).

**Verdict: abandon this `reset_log_std` value.** `ent_coef=0.001` alone (12.3.4, `reset_log_std=0.5`) is the better configuration — pushing the initial exploration further does not help once entropy collapse is already handled, it just introduces a worse, uncorrected failure mode.


### Exp 13.0: SB3 vs Sample Factory (sync / async) learning parity on 12.3.2

**Hypothesis:**
- **H1:** Sample Factory in synchronous mode learns as well as SB3 PPO per env step: at 45M and 90M, TOTAL Win% against the fixed historical pool (`eval_advanced.py`) is within ~3-4 pts of SB3, and the 90M head-to-head between the two is 45-55%.
- **H2:** Sample Factory async (policy lag ~100-160 versions in benchmarks) may trail SB3 per env step, but reaches SB3's 90M level far earlier in wall-clock time.
- **Decision rule:** H1 holds -> move training to SF (sync or async per H2). H1 fails -> stay on SB3 and test the known differences below one at a time.

**Why:** throughput work (2026-09-30 / 10-01) took SB3 from 1.1k to ~4.4k fps on a `cpu2dq` node (callback `nan_to_num`, main-process torch threads, per-step infos), and Sample Factory on the same node reaches ~36k fps async / ~20k sync (learner-bound; GPU learner not tried yet). Before relying on that speed, SF must be shown to learn the same task as well.

**Setup:** config `exp13.0_sf_parity.yaml` = Exp 12.3.2 exactly as it ran (run `20260920_085039`'s `config.json`; the 12.3.2 yaml was later edited to `reset_log_std: 0.5`, this uses the original 0.4), except 90M instead of 100M steps. Seed `stage3_widened_seed` rebuilt with `tasks/dogfight/widen_seed.py` from `checkpoints_share/stage3_selfplay` (140-dim, action/value diff vs donor 0.0); the widened zip carries a freshly built policy's optimizer, so both trainers start Adam from scratch. Env code is today's: 12.3.2 + the 12.3.3 recovery gate fix, so the three arms are compared to each other and historical 12.3.2 is only a sanity reference. One run per arm (resource budget):

| Arm | Trainer | Node | Workers / threads |
|---|---|---|---|
| A | SB3 PPO (`ppo_training`) | `cpu2dq` | `--num-cpus 32`, main-process torch threads 16 |
| B | SF sync (`tasks.dogfight_sf.train --no-async-rl`) | `cpu2dq` | 64 workers, learner 32 threads |
| C | SF async (`--async-rl`) | `cpu2dq` | 32 workers, learner 32 threads |

SF is set up to match SB3 where it can: same `DogfightPolicyNet` (SB3 MlpPolicy weights 1:1), rollout = n_steps = 1024 (same GAE horizon), 16 x 16384 minibatches x 5 epochs, clip 0.2, grad norm 0.5, vf coef 0.5, no obs normalization, actions clipped to [-1, 1], league snapshot every 5M steps (`LeagueSnapshotObserver`).

**Known differences (not equalized):**
- Reward scaling: SB3 carries Stage3's `VecNormalize` return stats with clip 10; SF uses its own `normalize_returns` from scratch and no reward clipping.
- League snapshots: SB3 snapshots exactly at each 5M boundary; SF at the first checkpoint after it (up to ~0.5M steps later).
- Arm C collects experience under policy lag.

**Evaluation:** SF league snapshots (every 5M) double as eval checkpoints, converted to SB3 zips for the existing tools. (1) `eval_advanced.py` cross-play vs the historical pool at 15/30/45/60/90M; (2) head-to-head between the arms' 90M checkpoints, 100 eps/scenario; (3) PEAK/LATE/EARLY tournament per arm (12.3.x method); (4) training curves vs env steps and vs wall-clock as secondary evidence only (pool-relative metrics are misleading under self-play).

**Runs (2026-10-02, `cpu2dq`, all 90.2M steps):** A SB3 `models_checkpoints/20261002_040135` (3h50m, ~6.6k fps — the first cluster run with all of A+B+C throughput fixes; it then hung ~5.5h at exit because the vec env was never closed, fixed in `bf504c6`/`2aca434`); B SF sync `dogfight_sf/train_dir/exp13.0_sf_parity_20261002_013646` (1h14m, ~19k fps); C SF async `..._20261002_022213` (46m, ~35k fps, mean policy lag ~90-140 versions).

**Results** (`tasks/dogfight/eval_results/exp13_532476/`, `eval_matchups.py`). The historical pool used by the 12.x tables is mostly pruned / on another account, so the fixed opponents are the four RL checkpoints still available — Stage3 @100M, 12.0+12.1 @75M (`20260916_204943`), 12.2 @90M (`20260918_040439`), 12.3.3 @45M (`20260921_140802`) — plus the 6 scripted bots. Arms compare fairly with each other; absolute numbers are not comparable to the 12.x tables. 320 episodes per row (4 opponents x 4 ICs x 20) -> 95% CI about ±5.5 pts.

| Win% / Win-Defeat vs 4 RL anchors | 10M | 15M | 30M | 45M | 60M | 90M |
|---|---|---|---|---|---|---|
| A SB3 | 33 / -10 | 30 / -6 | 46 / +13 | 56 / +36 | **60 / +43** | 51 / +33 |
| B SF sync | 18 / -31 | 23 / -21 | 42 / +17 | 45 / +13 | 41 / +5 | **55 / +40** |
| C SF async | 27 / -22 | 34 / -10 | 33 / -7 | 43 / +11 | 41 / +10 | **51 / +30** |

All three beat the scripted bots ~88% at 90M. Head-to-head at 90M (200 eps, both seats; rest = draws/crashes/timeouts): A 34.0 vs B 21.5; C 29.5 vs A 23.5; C 33.0 vs B 27.5 — non-transitive (A > B, C > A, C > B). LATE(90M)-vs-EARLY win/defeat: A 42/21 vs 10M, 29/19 vs 45M; B 59/8, 42/21; C 66/13, 31/11.

Training curves (pool-relative, secondary): SB3 is far ahead early (episode reward 120 vs ~52 at 10-20M; win rate 0.62 vs 0.50), peaks 30-60M (0.77) and then regresses (0.70, crash 0.03 -> 0.11, `energy_trend_penalty` -20 -> -38). SF sync catches up by ~45M and stays flat to 90M with the best `energy_trend_penalty` (-18) but the worst `g_limit_penalty` (-1.8 vs SB3 -0.7). SF async trails sync per step until ~75M, then matches it.

**Verdict:**
- **H1 partially holds.** At 90M SF sync is at least as good as SB3 against fixed opponents (55/+40 vs 51/+33, within noise); at 45M it is ~11 pts behind (beyond noise), and SB3 wins their 90M head-to-head. SF learns the task as well, but **starts slower**.
- **H2 holds.** SF async matches SB3 at 90M against the anchors (51/+30 vs 51/+33), beats both other arms head-to-head, and gets there in 46 min vs 3h50m.
- **SB3's late regression is real**, not a pool-relative artifact: 60M -> 90M drops 60/+43 -> 51/+33 against fixed opponents and its LATE-vs-EARLY is the weakest of the three — the 12.3.3 collapse pattern reproduces on this config.
- Likely cause of SF's slow start (untested): SB3 inherits Stage3's `VecNormalize` return stats that the warm-started value head was trained on, while SF's `normalize_returns` starts from scratch, so the value head first has to re-fit a different target scale.
- Single run per arm — every gap above is one seed. **Next:** move training to SF async; first test warm-starting SF's return normalizer (or a short value-only warm-up) against the slow start, with 3 seeds per arm now that a 90M SF run costs < 1 node-hour.


### Exp 14 (Stage 5): sensor/control noise + wind + turbulence robustness training (`20261009_232229`)

**Hypothesis** (STAGE5_DESIGN.md, set before the run; Form-2 Objective 3 / Output 3): warm-starting the clean-trained 12.3.4@100M policy and training it under noise ramped 0 -> 30M should (1) keep its clean play (win rate vs fixed clean opponents and vs the scripted dummy does not fall), (2) cut the noisy-condition losses relative to 12.3.4@100M (higher win rate, fewer own crashes at the training-max noise), and (3) not collapse worse than 12.3.4 (`ent_coef=0.001` already only slows it). If (2) fails, domain randomization alone is not enough for the noise that matters (sensor).

**Changes vs 12.3.5 config:** `init_from_checkpoint` = `20260930_010732`@100M, `reset_log_std: 0.5`, `ent_coef: 0.001`, 100M steps, 256 envs, same reward/obs (168-dim, lags 100/50/3/2/1/0). Per-episode noise from `tasks/dogfight/noise_config.py`, ramped over 30M steps: sensor noise/bias `eps,beta <= 0.1` x per-input std (24 inputs), delay {0,1,2} steps, control bias/noise 0.05, wind `sigma=8 kts`/component, MIL-spec turbulence severity {0..4}. League pool = 4 clean-trained "legacy" opponents (010732@50M/100M/110M, 180100@30M) + a snapshot every 5M; condition mix (clean / learner-noisy / both-noisy): legacy 20/50/30, snapshots <=30M 20/30/50, >30M 20/10/70; scripted dummy 8% of episodes (5% noisy learner). Applied levels matched the design (mean over episodes at full ramp: eps 0.039, delay 0.66, severity 1.25, wind 3.9 kts).

**Training curves (tensorboard, 10M-window means; pool-relative):**

| | 10M | 30M | 50M | 70M | 100M | 12.3.4@100M |
|---|---|---|---|---|---|---|
| `train/std` | 0.427 | 0.293 | 0.222 | 0.177 | **0.136** | 0.142 |
| `train/clip_fraction` | 0.062 | 0.087 | 0.110 | 0.133 | **0.163** | 0.159 |
| `train/approx_kl` | 0.0060 | 0.0076 | 0.0092 | 0.0110 | 0.0134 | 0.0140 |
| `winrate/overall` | 0.611 | 0.530 | 0.497 | 0.483 | 0.433 | 0.738 |
| `outcome/defeated` | 0.133 | 0.162 | 0.193 | 0.218 | 0.211 | 0.110 |
| `outcome/truncation` | 0.199 | 0.241 | 0.269 | 0.260 | 0.278 | 0.074 |
| `outcome/crash` | 0.027 | 0.026 | 0.011 | 0.012 | 0.035 | 0.043 |
| `rewards/g_limit_penalty` | -7.0 | -17.4 | -28.0 | -28.0 | **-31.3** | -4.1 |
| `rewards/action_penalty` | -52.7 | -35.5 | -30.1 | -25.5 | -21.7 | -14.3 |
| `rewards/offensive_reward` | 146.9 | 103.6 | 86.8 | 76.1 | 72.2 | 112.0 |

std crosses 0.242 at 38M (entropy_loss > 0), same trajectory as 12.3.4; `explained_variance` 0.95-0.97, max `approx_kl` 0.0176 (87.8M), no divergence. Winrate/defeat/truncation are not comparable with 12.3.4's (its pool was only its own weaker snapshots; here 4 strong legacy models).

**Pool-relative, last 10M window (90-100M):**

| Condition | Win | Defeat | Truncation | Own crash | Win-Defeat |
|---|---|---|---|---|---|
| clean | 0.481 | 0.183 | 0.288 | 0.018 | **+0.30** |
| learner noisy | 0.430 | 0.236 | 0.271 | 0.028 | +0.19 |
| both noisy | 0.356 | 0.244 | 0.298 | 0.045 | +0.11 |
| scripted dummy, clean / noisy (win) | 0.860 / 0.763 | | | | |

Fixed legacy opponents (the only pool-independent signal), win rate 10M -> 100M: clean 0.600 -> **0.746**, learner-noisy 0.593 -> 0.544, both-noisy 0.591 -> 0.484; clean-vs-noisy gap ~0.12 at 30-40M, ~0.20 at 100M (clean keeps improving, noisy stays flat after the ramp). Own crash 1% at 35-70M, ~3.5% after 75M (with `low_altitude_penalty` and `recovery_reward` both x2).

**Head-to-head, fixed opponents (R55, N110 = 12.3.4@55M/110M; bots aggressive, jinking), noise on the target only, 128 eps/cell (SE ~4.4 pts), deterministic:**

| Win% / own-crash% | N100 (12.3.4@100M) | S30 (Stage 5@30M) | S100 (Stage 5@100M) |
|---|---|---|---|
| clean | 60.2 / 7.0 | **66.4** / 0.0 | 64.1 / 0.8 |
| sensor 0.1 | 45.3 / 6.2 | 46.9 / 4.7 | 46.1 / 2.3 |
| sensor 0.2 (2x train max) | 22.7 / 13.3 | **31.2** / 5.5 | 25.0 / 5.5 |
| delay 2 / delay 3 | 57.8 / 53.9 | **60.9 / 51.6** | 53.9 / 52.3 |
| control (train max) | 58.6 / **10.2** | 61.7 / 0.8 | 61.7 / 1.6 |
| wind 8 kts / turbulence 4 | 64.1 / 66.4 | 63.3 / 68.0 | 64.8 / 62.5 |
| all at train max | 36.7 / 7.8 | **44.5** / 2.3 | 39.1 / 3.1 |
| all at stress (eps 0.2, delay 3, ctrl 0.1, wind 16, sev 6) | 10.2 / 22.7 | 19.5 / 18.0 | 14.8 / 21.9 |

Timeouts are the dominant sensor-noise failure and Stage 5 did not fix them: sensor 0.1 raises timeouts from 4-11% to ~20% for all three models (0.2: ~38%). Vs scripted bots under sensor noise Stage 5 helps: 0.1 -> 62.5 / 70.3 / 73.4, 0.2 -> 34.4 / 48.4 / 39.1 (N100 / S30 / S100). vs RL opponents (clean): win 26.6 / 40.6 / 35.9, own crash 14.1 / 0 / 0, G-limit steps 1.1 / 2.9 / 6.2%. G-limit exceedance (>9 g, all opponents, clean): 0.5 / 1.5 / **2.9%** of steps. Defensive start, clean: defeat 15.6 / 25.0 / **34.4%**. Per-cell n is small (64-128), single seed.

**Verdict:**
- (1) holds: clean play not forgotten (vs legacy-clean 0.60 -> 0.75, dummy 0.86, clean eval 64-66% vs N100 60%).
- (2) holds only partly: the clear gain is **safety** (own crash 7-10% -> 0-3%, incl. control noise), plus +8-14 pts vs bots under sensor noise; win rate vs RL opponents under noise improves little (all-at-train-max +2.4 S100 / +7.8 S30, within noise) and the sensor-noise **timeout** problem (cannot finish the WEZ hold) is unchanged. Wind and turbulence do not affect any model.
- (3) fails: same entropy-collapse trajectory as 12.3.4 (`std` 0.136, `clip_fraction` 0.163). **Training past ~30M did not help and cost something**: S30 > S100 in 7 of 10 conditions, equal in 1 (mean +3.0 pts), G-limit exceedance doubled (1.5 -> 2.9%, 6% vs RL), defensive-start defeats 25 -> 34%, training truncation 24 -> 28%.
- Best Stage 5 candidate so far is the ~30M checkpoint (end of the ramp, 30.4M), not the final one.

**Next:** (a) evaluate the 20-45M checkpoints (5M steps) with the same sweep to pick the checkpoint; (b) fix the entropy collapse as its own experiment; (c) `g_limit_penalty` (-0.5/step flat, weight 1.0) is too weak, needs a design change (needs approval); (d) sensor-noise timeouts (ATA noise vs the 15 deg WEZ gate) are the open problem.


### Exp 14.1: Exp 14 + `ent_coef=0.003` + wind sigma 10 kts (`20261010_163844`)

**Hypothesis:** Exp 14's `train/std` fell 0.43@10M -> 0.136@100M (`clip_fraction` 0.162) and the Stage 5 checkpoints got worse after ~30M; a larger entropy bonus (the gradient on `log_std` is a constant `ent_coef` per action dim) should keep the policy plastic and remove the post-30M decline. Linear extrapolation from `ent_coef` 0 -> 0.001 (std 0.105 -> 0.148 @90M) predicted std ~0.29 @90M for 0.003.

**Changes vs Exp 14:** `ent_coef 0.001 -> 0.003`; wind `sigma_w 8 -> 10 kts` per component (wind has no effect on any model, so it does not confound). Everything else identical. The run was stopped at 58.2M, resumed from the 55M checkpoint with `cont_train` (twice) and ended at 110.07M (437 deduplicated iterations; 55-58M holds points from two trajectories).

**Training curves (10M-window means, tensorboard, pool-relative):**

| | Exp 14 @100M | **14.1 @100M** | 14.1 @110M |
|---|---|---|---|
| `train/std` | 0.136 | **0.207** (predicted ~0.29) | 0.200 |
| `train/entropy_loss` crosses 0 at | 38M | **~65M** | |
| `train/clip_fraction` | 0.162 | 0.127 | 0.129 |
| `train/approx_kl` | 0.0134 | 0.0110 | 0.0120 |
| `winrate/overall` | 0.433 | 0.543 | 0.508 |
| defeat / truncation | 0.211 / 0.278 | 0.174 / 0.215 | 0.173 / 0.212 |
| own crash | 0.035 | 0.030 | **0.059** |
| `rewards/g_limit_penalty` | -31.3 | -23.9 | -29.6 |
| `rewards/offensive_reward` | 72 | 133 | 124 |
| `winrate/opp_legacy_clean` (fixed clean-trained opponents) | 0.746 | 0.674 | **0.579** |
| scripted dummy win, clean / noisy | 0.860 / 0.763 | 0.846 / 0.736 | 0.850 / 0.718 |

The `ent_coef` effect shrinks per step (log-std gain +0.34 for 0 -> 0.001, then +0.21 per 0.001 for 0.001 -> 0.003). The last ~10M show a regression (crash 3.0% -> 5.9%, `low_altitude_penalty` -16 -> -25, legacy-clean win 0.67 -> 0.58). The higher pool-relative winrate vs Exp 14 is NOT a like-for-like gain (different pool).

**Absolute check** (fixed opponents R55, N110 = 12.3.4@55M/110M and bots aggressive/jinking; noise on the target; 10 conditions: clean, sensor 0.1/0.2, delay 2/3, control, wind 8, turb 4, all-at-train-max, all-at-stress; 128 eps/cell, SE ~4.4; the 10-condition mean has SE ~2):

| | N100 (12.3.4@100M) | T30 | T55 | T100 |
|---|---|---|---|---|
| mean win % | 47.6 | **52.2** | 49.3 | 47.4 |
| mean own crash % | 8.7 | 4.8 | 3.2 | 5.2 |
| mean defeat % | 15.9 | 13.2 | 14.4 | 13.1 |
| mean G>9 steps % | 1.1 | 3.3 | 1.9 | 1.7 |
| clean win % | 60.2 | 68.8 | 61.7 | 60.9 |
| vs RL opponents, clean win % | 26.6 | 45.3 | 40.6 | 31.2 |

**Verdict:** `ent_coef=0.003` slows the collapse (std 0.207 vs 0.136, entropy zero at 65M vs 38M) but does **not** remove the "peak at ~30M, then decline" pattern (T30 52.2 > T55 49.3 > T100 47.4; T55 was already worse at std 0.28), so entropy collapse is not the main cause. The 100-110M segment is a further regression; use T30, not the final checkpoint.

### Exp 14.2: noise ramp 30M -> 50M (`20261011_113500`)

**Hypothesis:** both runs peak exactly at the ramp end (30M), where three things coincide: the ramp end, the start of the "mature" pool group (`ramp_steps` is also the pool-group boundary), and the std collapse. Stretching the ramp to 50M moves the first two but not the third: if the best checkpoint moves to ~50M the peak tracks the curriculum/pool schedule; if it stays at ~30M it is optimiser-driven (next: lr decay).

**Changes vs 14.1:** `ramp_steps 30M -> 50M`; severity stages 12.5/25/37.5/50M (were 7.5/15/22.5/30M), delay stages 16.67M/33.33M (were 10M/20M). Same `ent_coef=0.003`, wind 10 kts, pool. Configured for 100M steps, stopped at **65.8M** (checkpoints every 5M up to 64,999,168). ~2,470 fps.

**Training curves** (5M-window means, pool-relative; ramp fraction 0.44 @25M, 0.64 @35M, 0.94 @50M, 1.0 from 55M):

| | 14.2 @25M | 14.2 @35M | 14.2 @50M | 14.2 @65M | 14.1 @65M | Exp 14 @65M |
|---|---|---|---|---|---|---|
| `winrate/overall` | **0.709** | 0.682 | 0.656 | 0.655 | 0.576 | 0.492 |
| defeat | 0.091 | 0.106 | 0.124 | 0.106 | 0.185 | 0.212 |
| truncation | 0.153 | 0.162 | 0.172 | 0.184 | 0.207 | 0.261 |
| own crash | 0.012 | 0.013 | 0.009 | 0.010 | 0.009 | 0.011 |
| `train/std` | 0.341 | 0.309 | 0.276 | 0.250 | 0.245 | 0.182 |
| `train/clip_fraction` | 0.075 | 0.083 | 0.094 | 0.103 | 0.109 | 0.130 |
| `rewards/g_limit_penalty` | -11.1 | -18.8 | -18.4 | **-39.1** | -16.7 | -29.3 |
| `rewards/offensive_reward` | 147 | 146 | 143 | 152 | 141 | 72 |
| vs legacy: clean / learner-noisy / both-noisy | .729/.661/.662 | .723/.632/.666 | .753/.629/.639 | .753/.629/.641 | .703/.572/.571 | .676/.584/.615 |
| dummy win, clean / noisy | .924/.954 | .895/.870 | .923/.855 | .920/.875 | .850/.803 | .895/.804 |
| `ic_defensive` / `ic_offensive` win | .535/.901 | .530/.860 | .485/.850 | .478/.788 | .442/.807 | .398/.712 |

After the ramp ended there is no collapse of the Exp 14 kind (winrate 0.656 -> 0.655), but the offensive/defensive scenario winrates drift down (offensive 0.91 -> 0.79, defensive 0.60@10M -> 0.48) and `g_limit_penalty` keeps growing (-14 @45M -> -39 @65M, the worst of the three runs).

**Noise-level calibration sweep** (N100 vs S30 = Exp 14@30M; 128 eps/cell; wind sigma in kts per component): wind 16 / 32 / 48 kts: N100 win 64.1 / 70.3 / 61.7 (clean 66.4), no effect at any level (a uniform wind only shifts ATA/AA by the crab angle). Turbulence sev 5 / 6: N100 own crash 5.5 -> 10.2 / 11.7%, G>9 steps 0.3 -> 1.0 / 2.2%, S30 crash 3.1 / 3.1% (sev 4 had no effect, so the effect starts at sev 5). Control 0.1: N100 win 48.4 (-18), S30 51.6; control 0.2: crash 41.4 vs 21.1%. Sensor 0.15: 34.4 vs 33.6 (the N100 curve is linear: -15 / -32 / -43 pts at eps 0.1 / 0.15 / 0.2). Delay 4: N100 defeat 31.2 vs S30 21.1 (clean 10.2). So the training max for control (0.05) is below the knee (0.1), sensor exposure is thin at the top (mean eps 0.04, eps >= 0.08 in ~16% of episodes), and the turbulence max 4 sits just below the point where it starts to matter.

### Exp 14 / 14.1 / 14.2 vs the Stage 4 best, 6 scripted bots (checkpoint comparison)

**Setup:** 7 checkpoints vs all 6 scripted bots (straight, weaving, defensive, aggressive, jinking, break_extend) x 4 ICs x 10 eps = 240 eps per (checkpoint, condition): SE ~2-3 pts pooled, ~6 per scenario (n=60), ~7 per bot (n=40). Noise on the target only, deterministic. N100 = 12.3.4@100M (Stage 4 best); S30/S100 = Exp 14 @30/100M; T30/T100 = Exp 14.1 @30/100M; U50/U65 = Exp 14.2 @50/65M. 8,400 episodes in 1431 s.

**Win % (pooled):**

| Condition | N100 | S30 | S100 | T30 | T100 | **U50** | U65 |
|---|---|---|---|---|---|---|---|
| clean | 89.6 | 89.2 | 89.2 | 92.1 | 82.5 | **93.8** | 93.3 |
| sensor eps/beta 0.1 | 65.4 | 72.5 | 65.4 | 77.9 | 62.9 | **79.2** | 75.4 |
| sensor 0.2 | 43.3 | 47.9 | 43.8 | 51.2 | 34.2 | **52.5** | 50.4 |
| all at train max (sensor 0.1, delay 2, ctrl 0.05, wind 8, sev 4) | 54.2 | 60.0 | 57.9 | 66.7 | 53.8 | **75.4** | 68.8 |
| extreme (sensor 0.2, delay 3, ctrl 0.1, wind 16, sev 6) | 16.2 | **28.8** | 25.4 | 27.9 | 25.4 | 25.0 | 27.5 |
| **mean of 5** | 53.7 | 59.7 | 56.3 | 63.2 | **51.8** | **65.2** | 63.1 |

**Timeout % and own crash % (crash incl. collision):**

| Condition | N100 | S30 | S100 | T30 | T100 | U50 | U65 |
|---|---|---|---|---|---|---|---|
| clean timeout | 9.6 | 9.6 | 8.8 | 6.7 | 16.2 | 5.4 | 3.8 |
| sensor 0.2 timeout | 50.0 | 46.2 | 47.1 | 43.8 | 62.5 | 37.1 | 38.8 |
| train-max timeout | 45.4 | 34.6 | 37.5 | 29.6 | 41.7 | 21.7 | 28.3 |
| extreme timeout | 68.8 | 54.6 | 55.4 | 58.8 | 58.3 | 58.3 | 56.2 |
| sensor 0.2 crash | 5.4 | 5.4 | 8.3 | 5.0 | 3.3 | 9.2 | 10.4 |
| train-max crash | 0.0 | 5.4 | 4.6 | 3.8 | 4.6 | 2.1 | 2.9 |
| extreme crash | 15.0 | 16.7 | 19.2 | 13.3 | 16.2 | 16.7 | 14.6 |

**Mean steps to win (15 Hz) / G>9 steps %:** clean 922 / 0.45 (N100), 888 / 0.42 (U50), 893 / 0.50 (U65); train-max 1167 / 0.88 (N100) vs 1012 / 1.37 (U50); extreme 1370 / 2.74 (N100) vs 1112 / 4.08 (U50), 1272 / 4.16 (U65).

**Win % by scenario (n=60/cell):**

| | N100 | S30 | T30 | T100 | U50 | U65 |
|---|---|---|---|---|---|---|
| offensive, clean / train-max | 95.0 / 65.0 | 95.0 / 78.3 | 96.7 / 81.7 | 91.7 / 65.0 | 96.7 / **88.3** | 100.0 / 80.0 |
| random, clean / train-max | 93.3 / 53.3 | 83.3 / 48.3 | 90.0 / 53.3 | 83.3 / 46.7 | 98.3 / **75.0** | 96.7 / 66.7 |
| neutral, sensor 0.1 / extreme | 61.7 / 20.0 | 65.0 / **40.0** | 73.3 / 31.7 | 61.7 / 31.7 | 76.7 / 28.3 | 83.3 / 30.0 |
| defensive, clean / sensor 0.2 | 83.3 / 40.0 | 88.3 / 38.3 | 88.3 / 38.3 | **70.0 / 25.0** | 91.7 / 46.7 | 91.7 / 46.7 |

**By bot (n=40/cell):** `break_extend` is the hardest: clean 75.0 / 77.5 / 70.0 / 67.5 / 75.0 / 80.0 (N100 / S30 / T30 / T100 / U50 / U65) vs 82-100% on the other five bots; under sensor 0.2 it is 17.5-50% and under the extreme condition 7.5-22.5% (no Stage 5 gain on it). Other bots, clean: 90-100% for every checkpoint except T100 (82.5-90.0).

**Verdict:**
- **U50 is the best Stage 5 candidate**: +11.5 pts over N100 on the 5-condition mean (93.8 clean, +14 at sensor 0.1, +9 at 0.2, +21 at train-max) and the fewest timeouts (5.4% clean, 21.7% train-max); U65 63.1 shows no decay 15M later. Differences among U50 / U65 / T30 (<= 2 pts) are within noise.
- The longer ramp helps: on the sensor and combined conditions 14.2 beats Exp 14 and 14.1 by 3-9 pts, and on the 10-condition RL+bot mix its mean is U30 55.2, U50 57.0, U65 54.6 (no decay by 3-5 pts as in 14 / 14.1). "The peak tracks the ramp end" is supported but not proven (run stopped at 65.8M, later checkpoints untested).
- **T100 is worse than Stage 4** (51.8 vs 53.7; clean 82.5): do not use 14.1's final checkpoint.
- Costs: own crash under sensor 0.2 is higher for U50 / U65 (9.2 / 10.4%) than N100 (5.4%); G>9 steps rise with noise (U50 1.0-1.4% at the sensor levels vs N100 0.5-0.8%; ~4% under the extreme condition); training `g_limit_penalty` reaches -39 at 65M.
- Unsolved everywhere: timeouts under sensor noise (37-50% at 0.2), the extreme condition (all 7 checkpoints 16-29% win, 55-69% timeout, 13-19% crash), defensive starts, `break_extend`.


### Exp 14.3: noise ramp 30M -> 75M, 125M steps (`20261013_235619`)

**Hypothesis:** Exp 14.2 (ramp 50M) beat 14 / 14.1 (ramp 30M) and its peak moved from ~30M to ~25-50M. If the peak tracks the curriculum, a 75M ramp should move the best checkpoint to ~50-75M and give an equal or higher plateau than 14.2; if 14.2 was already at the optimum (or the gain came from the extra exposure, not the length), 14.3 will be no better and the late-run decline (std collapse) will come later but with the same size.

**Changes vs 14.2:** `ramp_steps 50M -> 75M`; severity stages 18.75 / 37.5 / 56.25 / 75M, delay stages 25M / 50M; `total_timesteps 125M` (14.2 was stopped at 65.8M and continued to ~115M). Same `ent_coef=0.003`, wind 10 kts, `reset_log_std 0.5`, pool. 25 checkpoints (every 5M) to 125,042,688 steps.

**Training curves** (10M-window means, pool-relative; ramp fraction 0.33 @30M, 0.60 @50M, 0.86 @70M, 1.0 from 90M; 14.2 in brackets):

| | @30M | @50M | @70M | @90M | @110M | @120M |
|---|---|---|---|---|---|---|
| `winrate/overall` | 0.657 (.704) | 0.636 (.664) | 0.583 (.654) | 0.513 (.624) | 0.496 (.579) | 0.487 (.589) |
| defeat | 0.099 (.092) | 0.118 (.116) | 0.152 (.108) | 0.171 (.106) | 0.173 (.128) | 0.167 (.135) |
| truncation | 0.173 (.153) | 0.182 (.176) | 0.201 (.186) | 0.245 (.231) | 0.262 (.259) | 0.278 (.244) |
| own crash | 0.018 (.014) | 0.012 (.009) | 0.021 (.010) | 0.032 (.002) | 0.031 (.002) | 0.035 (.002) |
| `train/std` | 0.347 (.332) | 0.294 (.281) | 0.267 (.246) | 0.244 (.223) | 0.230 (.208) | 0.222 (.203) |
| `train/entropy_loss` | -1.04 (-.92) | -0.50 (-.38) | -0.16 (+.07) | +0.16 (+.41) | +0.38 (+.68) | +0.51 (+.78) |
| `rewards/g_limit_penalty` | -21.8 (-13.5) | -26.3 (-16.4) | -30.7 (-36.1) | -29.5 (-30.6) | -31.3 (-29.9) | -28.7 (-28.3) |
| vs legacy clean | .697 (.702) | .718 (.749) | .710 (.735) | .704 (.741) | .627 (.750) | .677 (.688) |
| vs legacy both-noisy | .654 (.671) | .636 (.632) | .592 (.638) | .528 (.680) | .529 (.638) | .535 (.650) |
| noisy dummy win | .911 (.909) | .903 (.874) | .855 (.832) | .840 (.885) | .776 (.799) | .760 (.790) |

**Verdict:** the longer ramp does **not** help. 14.3 peaks at ~30M (0.657, when the noise is only ~1/3 of its maximum) and declines monotonically to 0.487, 5-10 pts below 14.2 from 70M on; own crash rises to 3.1-3.5% (14.2: 0.2%), the both-noisy legacy rate falls 0.65 -> 0.53 while the clean-vs-legacy rate holds ~0.70. Entropy crosses zero at ~85M (14.2: ~65M), so the std collapse comes later, but the decline starts long before it. "The peak tracks the ramp end" is therefore **refuted**: 14.1 (ramp 30M), 14.2 (50M) and 14.3 (75M) all peak at 25-50M regardless of the ramp length. Single seed per setting; fixed-opponent numbers in the next entry.

### Exp 14 / 14.1 / 14.2 / 14.3 final noisy evaluation (`eval_advanced_noisy.py`, spec `eval_specs/stage5_eval.json`)

**Hypothesis:** (1) Noise-trained checkpoints beat the clean-trained Stage 4 best (N100 = 12.3.4@100M) under training-level noise, with a paired win-rate difference >= +10 pts vs the scripted bots and > 0 vs the RL pool. (2) The gain does not cost clean performance. (3) Under 2x training noise no checkpoint holds up (the training max is the knee). (4) The 50M ramp (14.2) is the best of the three ramps; if 14.3 (75M) is not better, a longer ramp is not the lever.

**Setup:** 12 targets (N50, N100; R30@30/@100 = Exp 14.1; R50@50/70/90/110 = Exp 14.2; R75@50/75/100/125 = Exp 14.3) x (6 bots + 8 pool opponents), scenarios random / neutral / offensive / defensive, 10 eps per cell (bots: n=240 per target/condition; pool: n=320). 2,400 cells = 24,000 episodes. Pool: 5 clean-trained (e1234_30, e1234_85, e1233_45, e122_90, e1232_90) and 3 noise-trained (Exp 14@30M, @100M, Exp 14.1@50M). Paired (common random numbers): per (opponent, IC, episode) the IC, wind, turbulence seeds and biases are identical across targets and conditions. Conditions: **clean**; **train** (target only: sensor eps/beta 0.1, delay 2, ctrl 0.05/0.05, wind 10 kts, turbulence sev 4); **train_both** (same for both aircraft, pool only); **train2x** (0.2/0.2, delay 4, ctrl 0.1/0.1, wind 20, sev 6); **train2x_both**. Bots: clean / train / train2x on the target only; pool: clean / train / train_both / train2x_both. Config `exp12.3.5_stage4_ent_coef`, seed base 20261016. Report `eval_results/stage5_robustness/report_final.md`, data `results_final.jsonl`.

**Vs 6 scripted bots, win % (n=240, 95% CI half-width ~5-6 pts):**

| | N50 | N100 | R30@30 | R30@100 | R50@50 | R50@70 | R50@90 | R50@110 | R75@50 | R75@75 | R75@100 | R75@125 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| clean | 85.4 | 87.5 | 91.2 | 80.8 | **92.9** | 89.6 | 92.5 | 92.1 | 92.5 | 92.5 | **94.6** | 89.2 |
| train | 55.0 | 56.7 | 67.1 | 52.5 | **72.5** | 71.7 | **72.5** | 68.3 | 70.4 | 67.9 | 69.2 | |
| train2x | 18.8 | 11.7 | 21.2 | 15.8 | **27.1** | 20.8 | **27.5** | 23.8 | 22.9 | 16.2 | | |

Paired difference vs N100 (bots): train +11.7..+15.8 for R50 (R30@30 +10.4, R75 +5.8..+13.8); train2x +9.2..+15.8 for R50@50/90. Timeout at train: N100 40.8%, R50@50 26.2%, R50@90 25.0%. Own crash at train <= 5% for every target; at train2x 8-20% (N100 13.8, R50@90 8.3, R50@50 19.6). G>9 steps % (clean / train): N100 0.26 / 0.91, R50@50 0.46 / 1.34, R75@50 0.66 / 2.42.

**Vs the 8-opponent RL pool, win % / own crash % (n=320, CI +-5-6 pts; the paired differences are tighter):**

| | N50 | N100 | R30@30 | R30@100 | **R50@50** | R50@90 | R50@110 | R75@50 | R75@100 |
|---|---|---|---|---|---|---|---|---|---|
| clean win | 30.0 | 44.1 | 40.3 | 46.2 | **52.5** | 43.8 | 46.9 | 50.6 | 46.9 |
| clean own crash | 20.9 | 14.4 | 7.5 | 5.3 | 4.1 | 3.1 | **2.2** | 5.3 | 4.4 |
| train win | 18.4 | 21.2 | 24.1 | 26.6 | **28.8** | 27.8 | 27.8 | 27.8 | 28.8 |
| train_both win | 26.6 | 31.2 | 32.5 | 34.1 | **40.9** | 37.8 | 34.7 | 33.4 | 32.2 |
| train2x_both win | 14.1 | 11.2 | 14.7 | 16.2 | 17.5 | 19.4 | **20.0** | 11.9 | 12.5 |
| train2x_both own crash | 35.6 | 41.9 | 30.3 | 37.5 | 25.0 | 13.4 | **11.9** | 30.9 | 35.3 |
| G>9 steps %, clean / train | 1.4 / 1.9 | 1.7 / 2.9 | 6.7 / 8.1 | 2.8 / 5.5 | 5.4 / 8.7 | 7.6 / 11.5 | 6.2 / 9.9 | 7.9 / 10.2 | 5.0 / 6.9 |

Paired difference vs N100 (pool, win pts): clean R50@50 +8.4 [1.9, 15.0], R75@50/75 +6.6; train R50@90/110 +6.6, R75@50 +6.6, R75@100 +7.5; train_both R50@50 +9.7, R50@70 +8.8; train2x_both R50@110 +8.8, R50@90 +8.1, R50@50/70 +6.2, R30@100 +5.0.

**Outcome mix vs the pool (all targets pooled):** clean: win 45.2, defeat 21.4, own ground crash 3.2, mid-air collision 4.0, opponent crash 14.3%. train2x_both: win 15.2, defeat 10.6, own ground crash 26.9, opponent crash **39.6%** (the noisy opponent crashes more often than our aircraft, so a win there is largely "last one flying").

**Verdict:**
- **(1) holds**, strongest vs bots: +10..+16 pts at training noise (R50 72.5 vs N100 56.7). Vs the RL pool the gain is +6..+10 pts in every noisy condition (single-cell CIs overlap, the paired differences have the same sign in all four conditions).
- **(2) holds**: clean bot win 92-95% for R50 / R75 (N100 87.5); clean pool win 52.5 vs 44.1 for R50@50. The main gain is **safety**: clean own crash vs the pool 14.4% (N100) / 20.9% (N50) -> 2.2-5.3% for R50 / R75; heavy both-noisy own crash 11.9-13.4% (R50@90 / @110) vs 31-42% for N100, N50, R30 and R75.
- **(3) holds**: under 2x training noise every checkpoint wins <= 27.5% vs bots and <= 20% vs the pool; bot timeouts 53-75%, crashes 8-20%.
- **(4) holds**: R50 is the best and most robust family. **R75 is not better** (bots train 67.9-70.4 vs 68-72.5; pool train2x_both own crash 31-36% vs 12-25%), consistent with the Exp 14.3 training curve. R30@30 is close to R50 only at clean / bot conditions; R30@100 is worse than N100 vs bots (80.8 vs 87.5 clean).
- **Best checkpoints:** R50@50 for win rate (best on bots clean / train and on pool clean / train / train_both), R50@90-110 for crash safety in the heavy both-noisy condition. The "peak at 25-50M" pattern holds for all ramps.
- **Costs / unsolved:** G>9 steps rise 3-6x vs N100 (pool: R50@90 7.6% clean / 11.5% train vs N100 1.7% / 2.9%); timeouts under sensor noise (25-30% of bot episodes at training noise); `break_extend`; 2x noise fails for all. The soft g-limit penalty is the candidate fix (not implemented, design approval pending). One seed per training setting, so R50-vs-R75 differences below ~5 pts are within noise.

### Exp 15 (v2 scratch chain): Stage 1.1-1.4 retrained from scratch on the 294-dim observation (`tasks/dogfight_sf_scratch`)

**Status:** run 2026-10-11 on UHEM `cpu2dq` (chain Stage 1.1 -> 1.2 -> 1.4, jobs 536915 / 536918 / 536919, SF synchronous, 64 workers; Stage 1.3 skipped). Configs `tasks/dogfight_sf_scratch/configs/stage1_{1_straight,2_mixed,4_stage4}.yaml` as they were at launch (Stage 1.2 threshold 98%, Stage 1.4 `ent_coef` 0.001; both changed afterwards for Exp 17), runner `slurm_stage.sh`. Results below. Run dirs `~/fighter-rl-v2/tasks/dogfight_sf_scratch/train_dir/stage1_*` (kept on the cluster); evaluation reports in `tasks/dogfight_sf_scratch/eval_results/`.

**Hypothesis** (set before the run): the observation redesign of `inputs.pdf` / `OBSERVATION_DESIGN.md` (re-centred and re-scaled inputs, log-range and sin/cos inputs, `los` / `opp_dir` vectors, `closure_rate`, `ata_rate`, `norm_tti`; lags `(100,50,2,1,0)`; empty enemy / friend slots in 1v1) lets the same four-stage curriculum reach the Exp 12.3.4@100M level at the same step budgets (125M + 100M + 100M + 100M = 425M), and at least matches it on the dimensions the old observation handled worst: lower own-crash rate (the old self-play showed ~20% crashes before the crash-oriented rewards) and fewer timeouts in the WEZ hold. If it only matches, the observation work is neutral and the value is the multi-agent-ready layout; if it falls short at equal budget, the larger / re-scaled input costs sample efficiency (the `t-3` lag removal and the 294-vs-168 width are the first suspects).

**Update (2026-10-11): chain = Stage 1.1 -> 1.2 -> 1.4, reward fully on, early exit.** Stage 1.3 is dropped (1.3 and 1.4 are both league play against the same kind of opponents), so Stage 1.4 (the Exp 12.3.4 config, 100M) warm-starts from Stage 1.2's final policy; its league pool therefore starts from a dummy-trained policy instead of a league-trained one. All stages use the full Exp 12.3.4 reward set (every term on, `survival_reward` 0) instead of Exp 7.1's weights, so the whole chain trains with the final reward from the start. Stage 1.1 / 1.2 end early: every 5M steps the newest snapshot plays the straight dummy (1.1) / all six scripted bots (1.2) deterministically, 10 episodes per bot and initial-condition cell, and 3 evaluations in a row at 100% wins (1.1: 40 episodes) / >= 98% pooled wins (1.2: 240 episodes) end the stage (`early_exit` in the config; `total_timesteps` stays the cap). Actions are 4-dim (rudder). The hypothesis below is unchanged, but its budget (425M) is now an upper bound.

**Changes vs the original chain:** observation only (28-dim x stack -> 294-dim v2 layout), plus Sample Factory instead of SB3 (1024 steps x 256 envs everywhere), Stage 1.1-1.3 use Exp 7.1's reward weights with the terms added later zeroed, but the reward *code* is today's, not Exp 7.1's: `action_penalty` coefficient 0.1 instead of 0.03 (3.3x), `wez_reward` scaled 1-3x by aim quality (and withheld while the opponent has a WEZ on us), a reversal bonus (`REVERSAL_SCALE` 50) inside `offensive_reward`, head-on cap and advantage gating on `distance_reward`, `delta_energy_reward` paid only above 3000 ft; none of these has a weight to zero. So the chain is not a reproduction of the old reward, and comparisons with the old stage numbers are confounded by it (Exp 16 compares its two arms under the same reward), Stage 1.4 = the `20260930_010732` config (ent_coef 0.001, reset_log_std 0.5, mixed ICs). Warm start between stages from `final_policy.pt` (weights only; the originals also carried optimizer state).

**Measure:** per-stage training curves (win / defeat / crash / truncation against each stage's own opponents), then win rate against the six scripted bots (obs-independent) at the end of 1.2 and 1.4, compared with the original Exp 8 / 12.3.4 numbers. Comparison against the old league checkpoints needs the `obs_version` adapter (Stage 1.5), not built yet.

**Results.**

*Stage 1.1 (cold start vs the straight dummy, early exit).* The training win rate vs the dummy goes 0.00 (1.6M) -> 0.65 (3.4M) -> 0.95 (7.1M) -> ~1.00 (10M); crashes 0.99 at the start -> 0 from ~3M. Early exit (3 deterministic evaluations in a row at 40/40 wins) fired at the 15.47M snapshot; the stage ended at 15.99M steps after 14 min wall-clock (~19.5k fps), all three evaluations 40/40. For comparison Exp 7.1 (old observation, SB3) needed ~40M steps for 79% and ~80M for 97% training winrate (see Exp 16 for the observation A/B).

*Stage 1.2 (six scripted bots, warm start).* The training win rate is 0.98-0.99 from the first million steps (the Stage 1.1 policy already beats the mixed bots), crash 0, timeout 1-2%; Exp 8 (old Stage 2) needed ~20M steps to reach 0.95 from a straight-only policy. The 98% early-exit gate was never met three times in a row: 19 evaluations (240 episodes each) between 95.8% and 99.2%, 6 of them >= 98%, longest streak 2, so the stage ran to the 100M cap (100.4M steps, 1 h 25 min). Every failure of every evaluation was a collision (4-10 / 240), concentrated in the `neutral` (head-on) start and not in the bot's behaviour (it collides with `straight` and `weaving` too; replayed: 14 of 16 collisions in `neutral`, closure ~1700 ft/s, 23-28 steps from 3000 ft to impact). Cause: `ic_mode` was `random` in this stage (head-on starts are rare in training) while the evaluation weights the four geometries equally. Final evaluation 235 / 240. Policy entropy fell steadily 3.07 -> 0.97 (50M) -> 0.29 (75M) -> -0.06 (100M): action std ~0.56 -> ~0.24 (`ent_coef` 0), i.e. the stage over-trained and collapsed its exploration (the 1.4 `reset_log_std` 0.5 is what repairs it).

*Stage 1.4 (Exp 12.3.4 config: full reward, symmetric-WEZ league, mixed ICs, `ent_coef` 0.001, `reset_log_std` 0.5; 100.4M steps, 1 h 33 min, ~17.8k fps).* League (pool-relative) training curves, 10-window means:

| step (M) | 5 | 20 | 40 | 60 | 80 | 100 |
|---|---|---|---|---|---|---|
| win | 0.26 | 0.46 | **0.57** | 0.54 | 0.54 | 0.53 |
| defeat | 0.63 | 0.37 | 0.35 | 0.37 | 0.39 | 0.39 |
| own crash | 0.03 | 0.03 | 0.01 | 0.01 | 0.003 | 0.01 |
| episode reward | -81 | +75 | **+98** | +84 | +88 | +86 |
| win, `defensive` start | 0.08 | 0.12 | 0.10 | 0.09 | 0.11 | 0.12 |
| `collision_penalty` | -4.5 | -3.9 | -3.0 | -4.3 | -4.9 | -3.7 |
| `g_limit_penalty` | -5.4 | -5.5 | -1.9 | -2.2 | -1.3 | -1.6 |
| entropy (equiv. std) | 2.70 | 2.12 | 1.59 | 1.22 | 0.95 | 0.67 (0.29) |

The pool-relative win rate sits on a plateau (0.51-0.58) from 30M on and is not a measure of strength (self-play: the pool keeps up); the `defensive` start stays ~11% because it is a structural disadvantage against an equal opponent. Mutual head-on collisions did not go away (`collision_penalty` -2.6 at 40M back to -5 at 90M).

*Evaluation with the 78-checkpoint historical pool (the pool behind the 12.3.4 / 12.3.5 tables, rebuilt from the old report by `make_pool.py`; pre-v2 opponents are played through the legacy-observation adapter) and the six bots, 10 episodes per cell, deterministic* (`eval_matchups.py`, `eval_summary.py`, reports `S12_final / S14_35M / S14_final_eval_results.txt`, summary `eval_summary_20261011_all.md`):

| | vs the pool (78 x 4 ICs x 10 = 3120 ep.): Win / Defeat / collision / own crash | vs the pool, `defensive` start Win | vs the 6 bots Win | bots, `neutral` start Win (collision) | Fine <3 deg aim time, pool (steps) |
|---|---|---|---|---|---|
| Stage 1.2 final | 78.3 / 4.9 / 4.0 / 9.2 | 45.6 | 98.3 | 93.3 (6.7) | 2.2 |
| Stage 1.4 @35M | 81.6 / 4.4 / 5.8 / 4.5 | 61.8 | 94.6 | 83.3 (16.7) | 1.1 |
| **Stage 1.4 final (100M)** | **84.8 / 2.5 / 5.8 / 3.2** | **69.1** | **98.3** | 95.0 (5.0) | **3.5** |

Reference (same pool definition, EXPERIMENTS.md 12.3.x tables): 12.3.4 @55M 60.8 / 16.5 / (collision 2.7) / 4.4; 12.3.3 @95M 40.1 / 28.3 / - / 15.7. The v2 Stage 1.4 final wins 84.8% of the pool episodes with 2.5% defeats and 3.2% own crashes, beating every pool run (Win 74.8-90.3% per run; weakest vs 12.3.4's 30-45M checkpoints, 58-72%); the long-standing weak spot, the `defensive` start, went 45.6 -> 61.8 -> 69.1 across the three checkpoints. The remaining weaknesses: collision 5.8% (head-on `random`/`neutral` starts, 7-11%) and, on the bots, `straight` 95% (2 collisions in 40).

**Verdict:** the hypothesis holds on the measured dimensions, with large caveats. The v2 chain reached a competence level above the old 12.3.4 reference at less than half the budget (15.99M + 100.4M + 100.4M = 216.8M steps vs 425M; Stage 1.1 reached its gate in 16M steps), with fewer own crashes (3.2% vs 4.4%) and far fewer defeats (2.5% vs 16.5%), and the defensive start improved steadily. NOT comparable one-to-one: (1) the 12.3.4 numbers are against a pool that contained its own earlier checkpoints, the v2 models are not in it; (2) different reward code, observation, action (rudder) and trainer; (3) 10 episodes per cell, single seed per stage, one evaluation point per checkpoint (95% interval on the 3120-episode totals roughly +-1.3 points before correlation within cells); (4) no PEAK / LATE / EARLY tournament, no head-to-head against the old best checkpoints in both seats, no noise evaluation yet. The hypothesis' second half (fewer timeouts) holds: 0.1% timeouts vs the pool, 0% vs the bots.

**Problems found (carried into Exp 17 and the IMPORTANT NOTES):** (a) every v2 policy saturates the aileron and rolls continuously (see the 2026-10-11 note; the Rerun replays of the 90M model vs 12.3.4@55M show it); (b) head-on (`neutral`) collisions persist, caused in Stage 1.2 by the missing head-on starts in its `random` ICs and in Stage 1.4 by the unresolved chicken game; (c) the 98% early-exit gate was too strict for Stage 1.2 (changed to 96% for Exp 17), which then over-trained and collapsed its exploration; (d) Stage 1.4's entropy keeps falling (equivalent std 0.29 at 100M) although `ent_coef` is 0.001 (Exp 17 raises it to 0.003).

### Exp 16 (observation A/B): is the v2 observation why Stage 1.1 learns ~10x faster? (`exp16_obs_ab_v1` vs `stage1_1_straight`)

**Status:** 5M-step arms done (UHEM jobs 536909-536913 + `v2_smoke_536901`); the pre-registered gate is not resolved yet (v1 never reached 0.5, see Result). Both arms use `tasks/dogfight_sf_scratch` (Sample Factory, 1024 steps x 256 envs, straight dummy, Exp 7.1 reward, 3-dim action: `use_rudder: false`), `--total-steps 5000000`, seeds 0, 1, 2 each. v2 arm = `exp16_obs_ab_v2` (= `stage1_1_straight` as run for Exp 15, 3-dim action; seed 0 already exists: `v2_smoke_536901`, 5.5M steps), v1 arm = `exp16_obs_ab_v1` (`obs_version: v1`, the original 28 features x 4 stacked frames, verified identical to the original env's observation by `test_v1_matches_original_env`).

**Why:** the first v2 run (Exp 15, Stage 1.1) reached winrate 0.57 at 2.6M and 0.97 at 5.2M steps vs the straight dummy; Exp 7.1 (old observation, SB3, 64 envs) needed ~40M for ~79% and ~80M for ~97%. The two setups differ in several things at once (observation, trainer, env count, stack composition, env code since July), so the speed-up cannot be attributed.

**Hypothesis** (set before the run): the observation is the main cause. The old observation had no signed direction to the target (`ATA` is an unsigned angle; no `los_y`/`los_z`) and no rate signals (`closure_rate`, `ata_rate`), so discovering which way to turn is what made early learning slow; the v2 inputs supply it directly. Prediction: in the same Sample Factory / 256-env setup the v1 arm is clearly slower than v2.

**Measure:** per seed, env steps until the training winrate (`winrate/straight`, 10-window mean) first reaches 0.5 and 0.9; also `outcome/crash`, `train/entropy` and `rewards/*` curves.

**Decision gates** (pre-registered, thresholds are a judgement call): median steps-to-0.5 of v1 >= 3x that of v2 -> the observation is the main cause. v1 within 1.5x of v2 -> trainer / env count / env code explain it, not the observation. In between -> both contribute. Three seeds per arm give a rough read of seed variance, not a significance test; 5M steps only says something about early learning, nothing about the plateau, `std` or jitter (SF does not log `train/std`).

**Result (5.2M steps, 3 seeds per arm, `winrate/straight` = training winrate vs the straight dummy):**

| Run | steps to 0.5 (10-window mean) | winrate @2.5M | winrate @5.2M | avg dist (ft, last 10) | truncation | crash |
|---|---|---|---|---|---|---|
| v2 seed 0 | 3.67M | 0.57 | 0.97 | 18.8k | 0.08 | 0.00 |
| v2 seed 1 | not before the last points | 0.01 | 0.83 | 18.9k | 0.58 | 0.00 |
| v2 seed 2 | 4.46M | 0.05 | 0.92 | 18.2k | 0.19 | 0.00 |
| v1 seed 0 | never | 0.00 | 0.00 | 52.8k | 0.82 | 0.14 |
| v1 seed 1 | never | 0.00 | 0.00 | 62.7k | 0.88 | 0.00 |
| v1 seed 2 | never | 0.00 | 0.00 | 56.1k | 0.95 | 0.00 |

All v2 seeds learn within 5.2M steps (0.83-0.97 winrate, mean distance down to ~18k ft), though when it takes off varies a lot between seeds (0.57 vs 0.01 at 2.5M). All three v1 seeds are at 0.00 winrate at 5.2M, flying without closing in (mean distance 53-63k ft, 82-95% timeouts; episodes start at ~45-56k ft). Policy entropy is the same across arms (~3.7-3.8). Exp 7.1 (old observation, SB3, 64 envs) was at the same place at 5M (victory 0.2%, mean distance 46k ft) and reached 6.6% at 20M, 79% at 40M, so v1 under Sample Factory / 256 envs learns no faster than the original trainer did.

**Verdict (partial):** direction as predicted: with trainer, env count, reward and env code held equal, v1 is far slower than v2 (0/3 vs 3/3 seeds learning by 5.2M). The 3x gate cannot be evaluated because v1 is censored at 5.2M (the lower bound on its steps-to-0.5 is only ~1.2x the v2 median of ~4.5M). Not isolated by this experiment: which part of the v2 observation matters (signed direction `los`, rate features, rescaling, the lag set). Next: extend the v1 arm to 20M steps (3 seeds, ~20 min each); if v1 still has not reached 0.5 by ~14M (3x the v2 median) the gate says the observation is the main cause. Then optionally split the v2 observation (e.g. v1 + `los`/rate features) to find which inputs carry it.

**Note (2026-10-11):** the chain configs (`stage1_*`) now run with the rudder as a 4th action channel (`use_rudder: true`, the default; observation `rud` then carries the actuator-lagged rudder command). Exp 15's Stage 1.1 smoke run and both Exp 16 arms were run before that, with the 3-dim action; `use_rudder: false` reproduces them. No reward term sees the rudder (the action penalty uses aileron and elevator only).

**Correction (2026-10-11) to the Exp 16 hypothesis wording:** "no signed direction to the target (`ATA` unsigned, no `los_y`/`los_z`)" overstated it. The old observation had `norm_delta_alt` (world-frame vertical offset), of which `los_z` is a body-frame, range-normalised version, so vertical direction had a partial counterpart. What the old observation really lacked: left/right bearing (`los_y`; ATA unsigned, no yaw), the rival's heading (`opp_dir_*`) and the rate signals (`ata_rate`, `closure_rate`). Input importance of the three v2 Stage 1.1 policies (5.2M steps, gradient x std and ablation, `importance.py` in the session scratchpad): the genuinely new inputs (`opp_dir_*`, `los_y`, `ata_rate`, `closure_rate`) carry ~16-22% of the importance, the reformulations (`los_z`, log inputs, `off_*`, `los_x`, `norm_tti`) another ~24-30%; the single most used input is `los_z` (~10%). The A/B result itself (v1 0/3 vs v2 3/3 seeds learning by 5.2M) is unchanged; which v2 input matters is not isolated by it.

### Exp 17: raw-action overshoot penalty, stronger roll penalty, closing reward only in Stage 1.1, Stage 1.2 threshold 96%, Stage 1.4 `ent_coef` 0.003 (v2 chain from scratch)

**Status:** redesigned 2026-10-11 after a first launch was stopped (see "First launch, stopped" and "Revised design" at the end of this entry); the new design is configured (`exp17_stage1_*.yaml`) and NOT launched yet. The text between here and "First launch" describes the first design; where it differs, the revised design wins. Configs `exp17_stage1_{1_straight,2_mixed,4_stage4}.yaml`, code `env_wrapper.DogfightSFEnv` + `action_bound_penalty` config field (default 0). Next experiment after Exp 15.

**Runs (UHEM `cpu2dq`, worktree `~/fighter-rl-exp17` @ `123218a`, run dirs `tasks/dogfight_sf_scratch/train_dir/exp17_stage1_*`, wandb offline):** jobs 536929 (Stage 1.1) -> 536930 (Stage 1.2, `afterok`) -> 536931 (Stage 1.4, `afterok`), submitted 2026-10-11. Exp 15's Stage 1.4 (job 536919) was still running at submission.

**Why:** see "IMPORTANT NOTES" (2026-10-11): the v2 chain's policies hold the aileron mean far outside [-1, 1] and roll continuously; the env's clip removes every gradient that could correct it.

**Hypothesis** (to be frozen before launch): a small penalty on the part of the *raw sampled action* beyond the bound, `-c * sum_channels max(0, |a_raw| - 1)^2`, gives the policy a gradient to keep its mean inside the bound, because the penalty is computed on the unclipped sample while the clipped action still drives the physics. With it, (1) the raw aileron mean stays near or inside the bound (median abs <= ~1.0, share of steps with abs > 1 well below the 46-83% above), (2) rolls per episode against the `straight` bot fall from ~15 to the old lineage's level (<= ~7; 12.3.4@55M: 5.1), and (3) none of that costs competence: Stage 1.1 still early-exits (<= ~20M steps), Stage 1.2 stays >= 0.97 against the bots, and the 78-pool Win% of the Stage 1.4 @35M checkpoint stays within ~3 points of the 81.6 measured for the saturated run (collision% not worse than its 5.8). If (1) holds but (3) fails, the roll was doing tactical work and the penalty trades skill for realism; if (1) fails, the saturation has another cause (exploration noise, initial std) and the next step is the std.

**Change (one variable):** the penalty only. Everything else as Exp 15 (chain Stage 1.1 -> 1.2 -> 1.4 from scratch, same reward set, early exit, 4-dim action, seeds, hyperparameters).

**Second change, a training-length knob (decided 2026-10-11): the Stage 1.2 early-exit threshold goes from 98% to 96%** (`min_win_rate: 0.96` in `stage1_2_mixed.yaml`; Stage 1.1 stays at 100% over 40 episodes). Reason: in Exp 15 the 98% gate was never met three times in a row (19 evaluations, 6 of them >= 98%, longest streak 2), so Stage 1.2 ran to the 100M cap, its win rate sat on a 97-99% plateau from ~20M on, and its entropy collapsed (std ~0.24 at the end). Replayed on the Exp 15 evaluations, 96% would have ended the stage at 20.4M steps (evaluations at 10.5M / 15.5M / 20.4M: 97.5 / 96.7 / 98.3%). It changes how long Stage 1.2 trains, not what is optimised, but it is a second difference from Exp 15: Stage 1.2 will be ~80M steps shorter and its final policy less collapsed, so compare Exp 17's Stage 1.2 / 1.4 against Exp 15 at matching steps, not only at the end. (Exp 17's own configs will be written from `stage1_*`; the threshold is already changed there.)

**Design as noted (open points marked):**
- Implemented where the raw sample is still available: the Sample Factory env wrapper (`DogfightSFEnv.step`), before its clip. The clipped action keeps driving the physics; the penalty is added to the reward and logged per episode (`rewards/action_bound_penalty`) together with a saturation metric (mean abs raw aileron).
- Config field `action_bound_penalty` (coefficient `c`), default 0 so existing configs behave as before. Proposed value 0.1: a mean of 1.95 with std 0.22 costs ~0.09 per channel and step (comparable to the ~0.3 per-step reward scale), an overshoot of 0.1 costs ~0.001 (negligible).
- **Decided at launch: throttle excluded, c = 0.1.** Permanent full throttle is a legitimate optimum at the bound; the penalty covers aileron (action index 0), elevator (1) and rudder (3) only (`test_action_bound_penalty` checks the exact penalty, the throttle exemption and that c = 0 leaves the reward untouched). One coefficient only; a second value is cheap if needed (Stage 1.1 reaches its early exit in ~15M steps).
- New per-episode metrics (logged for every run, c = 0 included): `rewards/action_bound_penalty` (negative sum), `metrics/raw_aileron_abs_mean` (mean abs of the raw aileron *sample*), `metrics/raw_aileron_over1_share` (share of steps with abs raw aileron > 1).

**Measure:** `behavior_check.py` (to be written from the session scratch scripts): raw action mean statistics per channel (median/p90 abs, share abs > 1 and > 2) and full rolls per episode split by range (< 3k, 3-10k, > 10k ft) against `straight`, `aggressive` and a fixed RL opponent (12.3.4@55M), for Stage 1.1 / 1.2 / 1.4 checkpoints of the new chain and the Exp 15 chain; the usual pool evaluation (`make_pool.py` 78-pool + bots, `eval_matchups --pool ... --report-dir`, `eval_summary.py`) at 35M and the final checkpoint of Stage 1.4; win / collision against the bots; training curves incl. the two new metrics.

**Decision gates (pre-registered):** all of (1)-(3) above hold -> keep the penalty as the default for the v2 chain and re-run the multi-agent stages on it. (1) holds, (3) fails -> record the skill/realism trade-off and try c at half the value. (1) fails -> diagnose the std (initial `log_std`, entropy) before touching the reward again.

**Third change, an exploration knob (decided 2026-10-11): Stage 1.4 `ent_coef` 0.001 -> 0.003** (`stage1_4_stage4.yaml`; Stages 1.1 / 1.2 stay at 0). What the record says about the entropy coefficient:
- Exp 6 (`ent_coef=0.01`, ReLU): `train/std` exploded 1.0 -> 7.6 by 120M, unbounded; Exp 7.1 (`0.0`): std plateaued at 0.14 but exploration is exhausted in league play (Exp 9: std 0.059, near-deterministic). Exp 10 / 11 therefore planned "a small `ent_coef` (~0.001-0.002) rather than a larger one-shot kick".
- Exp 12.3.4 (`0.001`) "slows the entropy collapse, it does not stop it": std 0.148 vs 0.105 at 90M, entropy_loss still crosses zero at ~40M; the late collapse of 12.3.3 did not reproduce. Exp 12.3.5 (reset_log_std 1.0 instead of 0.5) was worse: too much initial noise, the warm-started policy never re-converged ("not prevented by `ent_coef` at all").
- Exp 14.1 (`0.003`, config `exp14.1_stage5_ent_coef.yaml`) has checkpoints (`20261010_163844`, to 55M) but **no results entry**. Its policy std, read straight from the checkpoints' `log_std` (mean over action dims; checkpoint within 3M of the mark):

| run | ent_coef | 10M | 20M | 30M | 40M | 55M | 70M | 85M | 100M | log-std decay per 1M (10M->55M) |
|---|---|---|---|---|---|---|---|---|---|---|
| 12.3.3 | 0 | 0.395 | 0.311 | 0.255 | 0.214 | 0.168 | 0.136 | 0.111 | - | -0.019 |
| 12.3.4 | 0.001 | 0.404 | 0.335 | 0.286 | 0.249 | 0.204 | 0.177 | 0.155 | 0.136 | -0.015 |
| Exp 14 | 0.001 | 0.376 | 0.318 | 0.273 | 0.235 | 0.198 | 0.167 | 0.147 | 0.130 | -0.015 |
| Exp 14.1 | **0.003** | 0.395 | 0.345 | 0.313 | 0.288 | **0.258** | - | - | - | **-0.009** |
| 12.3.5 (reset 1.0) | 0.001 | 0.755 | 0.604 | 0.501 | 0.425 | 0.358 | 0.309 | 0.273 | - | -0.017 |

  So each step up in `ent_coef` slows the std decay without stopping it: at 55M std is 0.168 / 0.204 / 0.258 for 0 / 0.001 / 0.003 (+21% and +54% over no bonus), and the log-std decay rate drops ~20% (0.001) and ~50% (0.003). A rough linear fit of the rate against `ent_coef` crosses zero near ~0.006 (an extrapolation from two points, not a measurement); Exp 6's runaway at 0.01 lies beyond it. 0.003 is therefore inside the range where the decay is slow but the std does not run away, and it is the one value we have a run for. Exp 14.1's performance was never evaluated: it is not known whether the slower collapse also helps (the point of that run: Stage 5 checkpoints got worse after ~30M at 0.001).
- Stage 1.4 in Exp 15 (`ent_coef=0.001`, `reset_log_std 0.5`) ran at std ~0.35 at 46M and ~0.32 at 65M, in line with the 12.3.4 row.

**Confound to track:** this makes three differences from Exp 15 (the overshoot penalty, the Stage 1.2 threshold, Stage 1.4 `ent_coef`). The `ent_coef` and the penalty interact: a larger std makes the raw samples overshoot more at a given mean, so the penalty gets a stronger gradient. If the three together work, the attribution needs an ablation (penalty alone with `ent_coef=0.001`); the cheapest is a second Stage 1.4 arm with `ent_coef=0.001` started from the same new Stage 1.2 checkpoint.

**First launch, stopped (2026-10-11).** Design as above (overshoot penalty 0.1, Stage 1.2 threshold 96%, Stage 1.4 `ent_coef` 0.003), worktree `~/fighter-rl-exp17` @ `123218a`, jobs 536929 (Stage 1.1) -> 536930 (1.2) -> 536931 (1.4), run dirs archived as `aborted_exp17_stage1_*` on the cluster. Stopped by the user while Stage 1.4 had run 3 minutes, to redesign the reward (below). What it produced:
- Stage 1.1: early exit at the 30.4M snapshot (final 30.7M steps, 26 min): evaluations 5.5M 100%, 10.5M 100%, 15.5M 95% (2 failures in 40 episodes, which reset the streak), then 100% x3. The training curve was the same as Exp 15's (0.96 at 5M, 0.99 at 7M); the exit was later only because of that single 95% evaluation.
- Stage 1.2: early exit at 15.47M (evaluations 97.5 / 97.5 / 97.1%, all >= 96%; Exp 15's 98% gate ran to 100M), 14 min.
- The penalty did what it was built for in Stage 1.1: raw aileron mean median abs 1.04 (p90 1.26, max 1.56) vs Exp 15's Stage 1.1 policy 0.78 (p90 1.16, max 1.76), i.e. pinned at the bound with 55% of samples beyond it (50% is expected at mean = bound), no drift (training-time `raw_aileron_over1_share` 0.24 -> 0.48, `rewards/action_bound_penalty` -66 at 3M -> -5.4). But rolls per episode vs the `straight` bot did not fall: 19.8 vs 17.3 (10 episodes). The penalty only stops the drift past +-1; at the bound the aileron is still at full deflection. So prediction (2) of the hypothesis (rolls <= ~7) did not hold in Stage 1.1; whether the drift of Exp 15's later stages (0.84 -> 1.95 in Stages 1.2 / 1.4) is prevented was not tested (Stage 1.4 stopped).

**Revised design (the new Exp 17; configs `exp17_stage1_{1_straight,2_mixed,4_stage4}.yaml`).** Everything of the first design stays (raw-action overshoot penalty `action_bound_penalty` 0.1 on aileron / elevator / rudder; Stage 1.2 early-exit threshold 96%; Stage 1.4 `ent_coef` 0.003) and two reward changes are added:
1. **`roll_penalty` weight 1.0 -> 5.0 in all stages** (the weight in the config, i.e. the `-0.1 * (max(0,|ail|-0.25)^2 + max(0,|elev|-0.25)^2) * (1 - closeness)` term is 5x stronger: about -0.28 per step at full aileron and -90 per episode for the current behaviour instead of -18). The value is a proposal: the aileron ablation says speed is worth more than 18 per episode; 5x is a first guess at "worth less than 90", not a calibrated number. Still only active beyond ~6000 ft (the `(1 - closeness)` factor) and on the clipped action.
2. **Closing reward (`distance_reward`: `clip(d_distance / 80, +-0.5)`, with its head-on cap and advantage gating) is on in Stage 1.1 only and zero in Stages 1.2 and 1.4.** Reasoning: it is the dense signal that lets a cold start find the target (Exp 4/5 history: no kills without a shaped approach), but it pays for closing in at any speed and kept paying in the last 45 steps before head-on collisions (median +9.5 over those steps), and a fast kill is already rewarded by the time penalty, the discount and the victory. What stays as an implicit closing incentive: `offensive_reward` is multiplied by `closeness` (zero beyond 30k ft, full inside ~6000 ft), `wez_reward` and the victory; the opening penalty of `distance_reward` also goes with it.

**Launch (2026-10-11):** worktree `~/fighter-rl-exp17` @ `7c21d3c`, jobs 536935 (Stage 1.1) -> 536936 (Stage 1.2, `afterok`) -> 536937 (Stage 1.4, `afterok`), `roll_penalty` weight 5.0, wandb offline, run dirs `tasks/dogfight_sf_scratch/train_dir/exp17_stage1_*` (the stopped first launch is in `aborted_exp17_stage1_*`).

**Risks to watch (new design):** (a) Stage 1.2 / 1.4 may lose the approach behaviour or slow down (steps per episode, timeouts; Stage 1.2 start: win rate vs the bots must stay >= 0.96, the first evaluations at 5.5M show it), (b) a policy that stops rolling may lose kill speed (steps / episode vs the Exp 15 chain), (c) fewer closing incentives may reduce head-on collisions or may let the agent hang at range (distance at the end / mean distance metric), (d) the weight 5.0 may be too weak or too strong: check rolls per episode (`behavior_check.py` to be written from the scratch scripts `rolls.py`, `sat.py`, `ail_abl.py`) against `straight` / `aggressive` and the aileron ablation curve (win and steps vs k) before and after, (e) seven differences from Exp 15 in total (overshoot penalty, roll weight, closing reward off after 1.1, Stage 1.2 threshold, Stage 1.4 `ent_coef`, plus the already-listed ones): attribution needs ablation arms if the result is good.

**Revised decision gates (pre-registered):** keep the hypothesis gates (1)-(3) above for the overshoot penalty and add: rolls per episode vs the `straight` bot <= ~7 (12.3.4@55M: 5.1; Exp 15 chain: 10-20; first Exp 17 Stage 1.1: 19.8) with the aileron ablation showing a smaller gain from full deflection (steps at k = 0.25 vs k = 1 less than the +70% of Exp 17's first Stage 1.1); Stage 1.2 vs the bots >= 0.96 and Stage 1.4 78-pool Win% within ~3 points of Exp 15's final (84.8) with collision% not worse than 5.8; if the rolls fall but the kill gets much slower or the pool score drops by more than ~5 points, record the speed / realism trade-off and try `roll_penalty` 2.0.

**Results (2026-10-11), 78-pool and bot evaluation** (same pool definition as Exp 15, rebuilt by `make_pool.py`; 10 episodes per cell, deterministic; `eval_matchups.py` + `eval_summary.py`; reports `E17_s12_eval_results.txt`, `E17_s14_final_eval_results.txt`, raw `pool78_e17_20261011.json`). `E17_s12` = Stage 1.2 final, `E17_s14_final` = Stage 1.4 final.

| | vs the pool (3120 ep.): Win / Defeat / collision / own crash | vs the pool, `defensive` start Win | vs the 6 bots Win (collision) |
|---|---|---|---|
| Exp 15 Stage 1.2 final | 78.3 / 4.9 / 4.0 / 9.2 | 45.6 | 98.3 |
| Exp 17 Stage 1.2 final | 70.7 / 8.1 / 3.6 / 14.0 | 39.1 | 97.9 (2.1) |
| Exp 15 Stage 1.4 final | 84.8 / 2.5 / 5.8 / 3.2 | 69.1 | 98.3 |
| **Exp 17 Stage 1.4 final** | **86.6 / 2.8 / 2.5 / 1.1** | **60.1** | **96.2 (3.8)** |

Exp 17 Stage 1.4 final by starting geometry (Win / Defeat / collision / crash): random 91.8 / 1.0 / 3.6 / 0.3, neutral 94.6 / 0.3 / 3.3 / 0.3, offensive 99.9 / 0.1 / 0 / 0, defensive 60.1 / 9.7 / 2.9 / 3.7. Per pool run Win 80.5-90.5% (weakest vs the 12.3.4 run `20260930_010732`, hardest single opponent its 30M checkpoint at 58%). Mean aim time per pool episode: WEZ 15.1 vs 1.3 steps for the opponent, Fine <3 deg 1.8, VeryFine <1 deg 0.2.

**Reading against the pre-registered gates:**
- Gate "Stage 1.4 78-pool Win% within ~3 points of Exp 15 (84.8) with collision% not worse than 5.8": **met** (86.6, collision 2.5, own crash 1.1 vs 3.2). Collision% more than halved and own crashes dropped by two thirds.
- Stage 1.2 vs the bots >= 0.96: met (97.9% in this evaluation), but the Stage 1.2 policy is weaker against the pool than Exp 15's (70.7 vs 78.3 Win, own crash 14.0 vs 9.2). Stage 1.2 ended early at the 96% gate, as intended, so it is less trained than Exp 15's 100M-step version; Stage 1.4 made up for it.
- Bots: Stage 1.4 final 96.2% vs 98.3% in Exp 15, with 3.8% collisions (neutral start 8.3%); not worse by more than the sampling noise of 240 episodes, but head-on collisions are not solved.
- **Not worse, but a regression:** the `defensive` start fell from 69.1 to 60.1 (defeat 9.7%, timeouts 2.2% overall). Together with the late-run `offensive_reward` collapse seen in the training metrics this matches the pre-registered risk (c) (no closing reward after Stage 1.1). Two untested explanations: the passive circling of a policy that no longer gains from closing, or the stronger opponent pool of the late league. Not decided.
- Stage 1.1 never reached its 100% gate and ran to the 125M cap (entropy collapse), unlike the first Exp 17 launch idea; recorded as a cost of the cold start without the exit.

**Not yet measured:** rolls per episode, raw aileron mean and the aileron ablation for the Exp 17 policies (the main goal of the overshoot penalty and the weight 5.0). Without them the roll hypothesis is neither confirmed nor rejected; the lower crash / collision rates are consistent with it but are not proof. To do: `behavior_check.py` from the scratch scripts (`sat3.py`, `ail_abl.py`).

**Training-curve analysis (2026-10-11, TensorBoard of the Exp 17 and Exp 15 runs, `train/action_stddev_*`, `rewards/*`, `winrate/*`):**

*Stage lengths.* Stage 1.1: 125.3M steps, never reached the 100% gate (125M cap; Exp 15: 16.0M). Stage 1.2: **25.4M steps**, early exit at the 96% gate (evaluations 15.5M / 20.4M / 25.4M: 97.5 / 99.2 / 98.8%; Exp 15 ran the full 100.4M). Stage 1.4: 100.4M. Chain total 251M steps (Exp 15: 216.8M).

*Policy std (mean over the action channels), Exp 15 vs Exp 17.*

| Stage 1.4 step | Exp 15 (`ent_coef` 0.001) | Exp 17 (`ent_coef` 0.003) |
|---|---|---|
| 5M | 0.475 | 0.477 |
| 25M | 0.398 | 0.418 |
| 55M | 0.340 | 0.402 |
| 100M | 0.297 (min 0.18, max 0.37) | 0.414 (min 0.20, max 0.64) |

The higher `ent_coef` keeps the mean std flat (~0.40) from 55M on instead of falling, as predicted; but the lowest channel falls as far as in Exp 15 (0.20 vs 0.18), the mean is held up by the highest channel (0.37 -> 0.64; which channel was not separated). Stage 1.2: Exp 17 starts at std 0.21 against 0.57 in Exp 15, because Exp 17's Stage 1.1 ran to 125M and its entropy collapsed (std 0.21 at the end; Exp 15's Stage 1.1 ended at 16M with 0.61). Stage 1.1 at 15M: 0.51 vs 0.63. So Exp 17's Stage 1.2 inherited a collapsed policy, which is a candidate (not isolated) for its weaker pool score (70.7 vs 78.3 Win, own crash 14.0 vs 9.2); Stage 1.4's `reset_log_std` 0.5 resets that for the next stage.

*`offensive_reward` collapse in Stage 1.4 (Exp 17 only).* Per-episode mean, +-2.5M window: 50M +4.9, 70M +3.0, 80M -45.7, 85M -107, 100M -111 (Exp 15 stays at +9..+14 for the whole run). Episode length 426 (70M) -> 595 (100M) (Exp 15: 443), truncation 4-5% -> 9%, while Win rate vs the league pool (0.58-0.64), `victory_reward` and `wez_reward` stay unchanged, the average distance falls only slightly (14.7k -> 13.6k ft). The term is `(offensive_score - 1) * closeness`, negative whenever the agent is inside ~30000 ft without the angular advantage, so the agent spends long stretches at close range in a not-ahead geometry in episodes it still wins at the same rate. Not explained. Candidates: (1) without the closing reward (zero after Stage 1.1) the policy settles into close-range turning fights instead of closing the angle, (2) late league snapshots are harder, (3) the 5.0 roll weight suppresses long-range rolling and leaves close-range turning as the only way to point. Exp 15 did not show it, so (1) and (3) are the differences. Test planned, not run: play the 50M and 100M snapshots against pool opponents and compare time inside 30000 ft, ATA/AA and the term per step (a Rerun replay of 100M vs 50M, `watch.py`, was started to look at it). Isolating the cause needs a new Stage 1.4 arm with the closing reward back on, which is a new experiment.

*Raw aileron (Stage 1.4 training).* Mean |raw aileron| 0.46 -> 0.26, share of |raw| > 1 from 8% to 3% between 5M and 100M: the overshoot penalty keeps the policy out of the clip dead zone. `roll_penalty` per episode -22 -> -8 (not close to zero); rolls per episode and the aileron ablation are still unmeasured.

*Aim-time metrics of the final checkpoint (78-pool, 3120 episodes; steps per episode, 15 steps = 1 s; WEZ = <3000 ft and ATA <15 deg):*

| start | WEZ own / opp | Fine <3 deg own / opp | VeryFine <1 deg own / opp |
|---|---|---|---|
| random | 16.8 / 1.3 | 1.7 / 0.1 | 0.2 / 0.0 |
| neutral | 16.8 / 1.1 | 2.1 / 0.1 | 0.3 / 0.0 |
| offensive | 16.0 / 0.0 | 2.3 / 0.0 | 0.1 / 0.0 |
| defensive | 10.6 / 3.0 | 1.1 / 0.1 | 0.1 / 0.0 |
| all | 15.1 / 1.3 | 1.8 / 0.1 | 0.2 / 0.0 |

Against the six bots (240 episodes): WEZ 16.5, Fine 10.5, VeryFine 3.7 steps. The win is mostly a 15-degree WEZ win: against the pool the VeryFine aim time is 0.2 steps (the pool evades), against the bots 3.7. Compared with Exp 15 (Fine pool-mean: Stage 1.2 final 2.2, Stage 1.4 final 3.5), Exp 17's Fine aim time is lower (1.8 for both finals) although the Win rate is higher, i.e. the Exp 17 final kills with less precise aim. Note that our WEZ (15 deg) is much looser than the AlphaDogfight Trials' (2 deg cone aperture, 500-3000 ft; Pope et al., arXiv 2105.00990).

*Verdict of Exp 17 so far:* the overshoot penalty and the 96% / `ent_coef` 0.003 changes did what they were meant to on the measured dimensions (aileron saturation down, collisions 5.8 -> 2.5%, own crashes 3.2 -> 1.1%, pool Win 84.8 -> 86.6%), at the cost of (a) a 125M Stage 1.1 with an entropy collapse that weakened Stage 1.2, (b) the `defensive` start 69.1 -> 60.1, (c) the unexplained `offensive_reward` collapse after 75M and (d) less precise aim. Roll count and aileron ablation are still to be measured before the roll hypothesis can be judged.

### Exp 18: Exp 17 with a 32-step WEZ hold (`tracking_steps_to_win` 16 -> 32), v2 chain from scratch

**Status:** launched 2026-10-11 on UHEM `cpu2dq`: worktree `~/fighter-rl-exp18` @ `4b99127`, jobs 537172 (Stage 1.1) -> 537173 (Stage 1.2, `afterok`) -> 537174 (Stage 1.4, `afterok`), `slurm_stage.sh`, wandb offline, run dirs `tasks/dogfight_sf_scratch/train_dir/exp18_stage1_*` in that worktree. Configs `tasks/dogfight_sf_scratch/configs/exp18_stage1_{1_straight,2_mixed,4_stage4}.yaml`; the only differences to `exp17_stage1_*` are the run names / warm-start paths and `tracking_steps_to_win: 32`. Results not yet in.

**Change (decided by the user, 2026-10-11):** the number of consecutive WEZ steps that ends an episode as a kill doubles, 16 (the original `tracking_time > 15`) -> 32 steps (~2.1 s at 15 Hz; the user's "32 saniye" was read as 32 steps). Implemented as the env parameter `tracking_steps_to_win` (default 16, so every earlier config and checkpoint evaluation is unchanged) and the config field of the same name; it also decides the frozen opponent's kill under `symmetric_wez`, so both sides play the same rule. The counter itself is unchanged (+1 in WEZ with no opponent WEZ, -1 otherwise, floor 0), the WEZ is still 3000 ft and 15 degrees, the `wez_reward` shape is unchanged. Test `test_tracking_steps_to_win`. Everything else is Exp 17: `action_bound_penalty` 0.1, `roll_penalty` 5.0, closing reward only in Stage 1.1, Stage 1.2 early exit 96%, Stage 1.4 `ent_coef` 0.003, Stage 1.1 early exit at 100% over the straight bot, cold start, chain 1.1 -> 1.2 -> 1.4.

**Hypothesis:** a 2.1 s hold instead of ~1.1 s forces a steadier lock (not a passing snap) and so raises the Fine (<3 deg) and VeryFine (<1 deg) aim time per episode against the same opponents, while the win rate against the 78-pool stays within ~3 points of Exp 17's (86.6) and the collision rate does not rise above Exp 17's (2.5% pool, 3.8% bots). It is disproved if the aim times do not move (the policy only takes longer to get the same snap), or if the pool Win% falls by more than ~5 points, or if timeouts rise clearly (Exp 17: 2.2% pool).

**Expected side effects / risks:** (a) longer episodes (Exp 17 ~500 steps) and a longer wait before the early-exit gates are met; Stage 1.1 already ran to its 125M cap in Exp 17 (entropy collapse, which weakened Stage 1.2) and may do so again, the 100% gate is only harder with a longer hold; (b) the defender's window to break the lock is twice as long, so `defensive` starts may win less; (c) with `symmetric_wez` the opponent also needs 32 steps, so defeats become rarer too and Win/Defeat are not comparable one-to-one with Exp 17; (d) the evaluation harness uses the same env, so all Exp 15 / Exp 17 numbers must be compared with the rule difference in mind (an Exp 17 policy evaluated under 32 steps would be the fair baseline; not run).

**Evaluation plan:** the same as Exp 17: 78-pool + 6 bots (`eval_matchups.py`, config `exp18_stage1_4_stage4`, so the 32-step rule applies), aim-time metrics, collision / crash rates, training curves vs Exp 15 / Exp 17 at matching steps.

### Exp 19: nose-based 3-degree kill cone, graded WEZ reward / danger, 5-step kill, +-300 outcomes (observation v3), v2 chain from scratch

**Status:** implemented 2026-10-12 from the user's `yapılacaklar.pdf`; submitted the same day on UHEM `cpu2dq`: worktree `~/fighter-rl-exp19` @ `4c057d2`, jobs 537616 / 537617 / 537618 (first launch, stopped at ~42M steps of Stage 1.1, see 6c), **relaunched from scratch the same day** at `a83bfbb` with jobs 537634 (Stage 1.1) -> 537635 (Stage 1.2, `afterok`) -> 537636 (Stage 1.4, `afterok`), `slurm_stage.sh`, wandb offline, run dirs `tasks/dogfight_sf_scratch/train_dir/exp19_stage1_*` in that worktree. Configs `tasks/dogfight_sf_scratch/configs/exp19_stage1_{1_straight,2_mixed,4_stage4}.yaml`; apart from the changes below they are the Exp 17 configs (`action_bound_penalty` 0.1, `roll_penalty` 5.0, closing reward only in Stage 1.1, Stage 1.2 early exit 96%, Stage 1.4 `ent_coef` 0.003, Stage 1.1 exit at 100% over `straight`, cold start, chain 1.1 -> 1.2 -> 1.4). Exp 18's 32-step hold is dropped (the PDF asks for 5 steps).  **Finished 2026-10-13: results below.**

**This is one bundled task redefinition, not a single-variable experiment** (the user chose "hepsi bir arada, tek paket"): the individual effects cannot be separated, and Win% is not comparable with Exp 15 / 17 / 18. The baseline for the new rules is Exp 17 / 18 evaluated under them (`configs/exp19_eval_v2obs.yaml`: Exp 19 rules with the v2 observation; eval only).

**Changes (switch `engagement_rules: v2` in the env, observation `v3`):**
1. **Nose-based angles.** ATA (and the opponent's ATA, AA = pi - opponent ATA) are measured from the aircraft nose (body x axis from the Euler angles) instead of the velocity vector. This applies to every term that uses ATA / AA (offensive reward, head-on gate, advantage gating, eval aim metrics), not only the WEZ. The step cache keeps the velocity-based angles for the legacy observation builders of pre-v2 opponents.
2. **Kill cone 500-3000 ft, 3 deg** (was 0-3000 ft, 15 deg). The aim metrics keep their meaning: WEZ = <15 deg, Fine <3 deg, VeryFine <1 deg, all now nose-based and from 500 ft.
3. **Graded WEZ reward** (only inside 500-3000 ft): `reward = ramp(opponent ATA) * aim(own ATA)`, ramp 0 below 10 deg, linear to 1 at 20 deg; aim = 8 + 2 * (3 - ATA) inside the cone (8 at 3 deg, 10 at 2, 12 at 1, 14 at 0), outside the cone linear from 3 at 3 deg to 0 at 20 deg. **Danger penalty** (only inside 500-3000 ft, by the opponent's ATA): 0 above 30 deg, linear to -4 at 6 deg, linear to -12 at 0 deg (linear, as decided). Assumption not spelled out in the PDF: the opponent ramp scales the guidance part too, so there is no WEZ reward at all while the opponent holds us inside 10 deg.
4. **Kill = 5 consecutive kill-cone steps** (`tracking_steps_to_win` 5, ~0.33 s; was 16). A step counts only if we are in range, inside 3 deg, and the opponent's ATA is >= 10 deg (item 6: while the opponent holds us inside 10 deg our WEZ does not count; the counter decays as before). The same rule decides the frozen opponent's kill under `symmetric_wez`.
5. **Outcome rewards +-300:** `victory_reward`, `defeat_penalty`, and (user decision) `collision_penalty` and `crash_penalty` weights 3.0 (-300 each; collision must not be cheaper than a defeat). `out_of_bounds_penalty` stays -50, the other weights are unchanged.
6. **Closing reward** (`distance_reward`, Stage 1.1 only) pays nothing positive inside 1000 ft.
6b. **Stage 1.2 `reset_log_std` 0.5** (user decision, 2026-10-12, added after the chain was submitted but before Stage 1.2 started): a one-shot std kick at the start of Stage 1.2, because Exp 17's Stage 1.2 inherited a collapsed std of 0.21 from its 125M Stage 1.1 (Exp 15: 0.57 at the same point) and was weaker against the pool afterwards (Win 70.7 vs 78.3). This is a second difference to Exp 17 / 18 in the chain's middle stage, not isolated from the rules change.
6c. **Mixed initial conditions in Stages 1.1 and 1.2** (user decision, 2026-10-12; `ic_mode: mixed`: random 55 / offensive 10 / neutral 15 / defensive 20 %; Exp 17's Stages 1.1-1.2 used `random` only, Stage 1.4 was already mixed). Reason: in the first Exp 19 Stage 1.1 run (stopped at ~42M steps, run dir kept as `aborted_exp19_stage1_1_straight`) the deterministic early-exit evaluation (4 ICs, equal weight) failed 1-2 of 40 episodes every time (8 evaluations, 5.5M-40.4M, never 40/40; all collisions but one crash, mostly the head-on `neutral` start) although the stochastic training win rate was ~1.00 and the training collision rate ~0: the training ICs (`random`) hardly contain head-on merges, the evaluation has 25% of them. A determinism check on the 35M snapshot (240 episodes vs `straight`) gave 2.1% collisions deterministic vs 1.7% stochastic, so determinism is not the cause. The first run is also the evidence for the Stage 1.1 numbers of Exp 19 above (win ~1.0 from 12M, g-limit penalty 3-5x Exp 17's, std 0.50 at 20M vs 0.44).
7. **Observation v3:** the 22-dim enemy block gets two extra features, `tanh(ATA / 8 deg)` for our nose and for the enemy's nose (24-dim; total input 294 -> 308 with the default lags), and its ATA / AA are nose-based. v2 policies cannot be played in a v3 env (different input width).
The PDF numbering skips items 5, 7 and 8; nothing was implemented for them (not confirmed whether they were dropped on purpose).

**Hypothesis:** with a kill that needs a real 3 deg nose lock, no WEZ credit while the opponent holds us, and a collision as expensive as a defeat, the policies keep their Win% against the bots and the pool under the new rules while the head-on collision rate falls clearly below Exp 17's (pool 2.5%, bots 3.8%; Exp 18: 13.8% / 3.3%) and the VeryFine (<1 deg) aim time rises above Exp 17's. It is disproved if the collision rate does not fall (the reward change does not touch the chicken-game merge), or if Stage 1.1 cannot reach its 100% gate (the 3 deg kill is too sparse even with the guidance term), or if the pool Win% under the new rules ends far below Exp 17's baseline measured under the same rules.

**Risks:** (a) cold start with a 3 deg cone: the guidance reward (3 -> 0 over 3-20 deg) and the offensive reward must carry Stage 1.1; (b) the per-step reward is now much larger (WEZ up to +14, danger down to -12, outcomes +-300), `normalize_returns` rescales it but the relative weights against the shaping terms changed (roll / action / g-limit penalties are relatively smaller); (c) a larger `danger_penalty` close to the opponent may push the policy away from the merge (timeouts); (d) Exp 17's policies reach ~93% against the bots under these rules in a first 120-episode check (`exp19_eval_v2obs.yaml`, 5 episodes per cell), so the bots alone no longer separate good from bad policies, the pool does; (e) `watch.py`'s fighting scene and the eval harness use the new rules only through the config.

**Evaluation plan:** 78-pool + 6 bots (`eval_matchups.py`, config `exp19_stage1_4_stage4`) for Exp 19; the same pool with `exp19_eval_v2obs` for Exp 17 / 18 finals as the baseline; aim times, collision / crash rate, training curves.


**Results (2026-10-13).** Run dirs `tasks/dogfight_sf_scratch/train_dir/exp19_stage1_*` in `~/fighter-rl-exp19` on UHEM (relaunch jobs 537634 / 537635 / 537636, all `COMPLETED`; first launch kept as `aborted_exp19_stage1_1_straight`). Evaluation `eval_results/pool78_e19_20261013.json`, `E19_s14_final_eval_results.txt`; checkpoint `eval_pool/targets/e19_s14.pt` (final Stage 1.4).

*Stage lengths.* Stage 1.1: 125.3M steps (cap; the 100% gate over `straight` was never met, 1h44). Stage 1.2: **16.3M steps** (early exit, 3 evaluations in a row >= 96% vs all bots: 5.5M 100%, 10.5M 100%, 15.5M 99.2%; Exp 17: 25.4M, Exp 18: 100.4M). Stage 1.4: 100.4M. Chain total ~242M steps (Exp 17: 251M, Exp 18: ~326M). Stage 1.2 was shorter than in both earlier chains, consistent with the std kick (6b) and the mixed ICs (6c), which cannot be separated from each other or from the new rules.

*Stage 1.1 (relaunch with mixed ICs).* 24 early-exit evaluations (40 deterministic episodes vs `straight`, 5.5M-120.3M): never three 40/40 in a row. Streak reached 2/3 three times (25.4M -> 30.4M 97.5%, 40.4M -> 45.4M 97.5%, 55.3M -> 60.3M 97.5%), each time broken by one collision (NEUTRAL or DEFENSIVE). From ~100M the evaluations got worse (105.4M 95%, 110.4M 95%, 115.3M 92.5% with 3 collisions, 120.3M 95%), so the final Stage 1.1 policy is a regressed one. Training (stochastic): win ~0.98-0.99 from 7M, NEUTRAL 0.94-0.98 (the hardest start), collision 1-1.9% of episodes from 7M on (`collision_penalty` / 300), 0.8-1.5% after 42M, no downward trend after that, std 0.86 -> 0.31 at 63M, `g_limit_penalty` jumped from ~-1.7 to -7 around 37-42M and came back to ~-1.4; `wez_reward` rose from ~70 to ~105 per episode. The mixed ICs made the head-on starts visible in the training win rate (random-IC Stage 1.1 of the first launch showed ~0% collisions in training and 1-3 per 40 in the evaluation); a determinism check on a 35M snapshot (240 episodes) gave 2.1% collisions deterministic vs 1.7% stochastic, so the plateau is not an artefact of deterministic actions.

*Stage 1.4 training, collision share of episodes (= -mean `collision_penalty` / penalty per collision; league self-play opponents):*

| Window | Exp 17 (16-step) | Exp 18 (32-step) | Exp 19 |
|---|---|---|---|
| 0-10M | 5.7% | 17.8% | 27.9% |
| 20-30M | 2.4% | 14.6% | **3.7%** (dip) |
| 50-60M | 2.8% | 12.1% | 10.0% |
| 90-100M | 2.0% | 11.5% | **12.4%** |

Exp 19's training collision rate fell to 3.7% at 20-30M and then rose steadily to ~12% (last 5M: 11.9%); Exp 17 stays at ~2.4%, Exp 18 at ~12%. League win rate peaked at 30-50M (overall 0.68, NEUTRAL 0.77) and ended at 0.63 / 0.68; DEFENSIVE 0.34 -> 0.11. The collisions are therefore not reduced by the new rules in self-play; hypothesis not supported there. (Not separated: whether the rise comes from the league becoming more aggressive or from the stage's long training.)

*78-pool and bot evaluation of the final Stage 1.4 policy, new rules (`exp19_stage1_4_stage4`, deterministic, 10 episodes per cell):*

| | Exp 17 s14 (old rules) | Exp 19 s14 final |
|---|---|---|
| Pool Win / Defeat | 86.6 / 2.8 | 79.4 / 1.3 |
| Pool collision / own crash | 2.5 / 1.1 | 2.9 / 1.2 |
| Pool opponent crash / timeout | 4.9 / 2.2 | 11.3 / 3.7 |
| Pool `defensive` start Win | 60.1 | 35.8 (defeat 5.4, collision 5.8, crash 4.1) |
| Bots Win / collision | 96.2 / 3.8 | 98.3 / 1.7 (4 collisions in 240) |
| Pool Fine <3 deg / VeryFine <1 deg (steps) | 1.8 / 0.2 | 4.3 / 1.3 (nose-based from 500 ft: not comparable) |

Per start in the pool (Win / Defeat / collision / crash): random 89.5 / 0 / 3.1 / 0.3, neutral 93.7 / 0 / 2.2 / 0.5, offensive 98.7 / 0 / 0.8 / 0, defensive 35.8 / 5.4 / 5.8 / 4.1. Per pool run Win 71.8-81.4% (weakest again 12.3.4, `20260930_010732`). The rule change makes the Win and Defeat columns incomparable with Exp 15 / 17 (the baseline of Exp 17 / 18 under the Exp 19 rules, `exp19_eval_v2obs.yaml`, has not been run); the collision, crash and aim-time columns are only roughly comparable.

*Why the policy collides or crashes (780 + 1560 DEFENSIVE / NEUTRAL episodes of the final policy vs all 78 pool opponents, 10 each; scratch scripts, not in the repo).*
- *Is a quick crash / ram cheaper than a long bad fight?* In the DEFENSIVE start, episodes that survive to the 180 s truncation return -879 on average (down to -1800; mainly `offensive_reward` -595), a defeat -446, a crash -331, a collision -112. In undiscounted terms the -300 terminal penalty looks cheaper than bleeding, but PPO (`gamma` 0.99, ~100-step horizon) only prefers it when the sustained reward is <= -3 per step.
- *Own crashes (29 of 780 DEFENSIVE episodes, 3.7%):* none before step 481, median step 1530; the mean reward over the last 100 steps before the end is -0.22/step (0% of them <= -3); 83% are in a clear dive 20 steps before the end (elevator at -1.00 for 100+ steps, Nz ~8.5, we are behind the opponent (opponent ATA 117 deg), `danger` 0, `offensive` +0.21): a failed pull-out while manoeuvring low, not an escape. Hypothesis (quick crash for escape) not supported.
- *Collisions, DEFENSIVE (26, 3.3%):* reward before the collision is positive (+1.2/step, none <= -3), episode return -112; in the last 30 steps the policy is behind the opponent (opponent ATA ~88 deg), own ATA ~10 deg, `wez_reward` +52, `danger` 0, closing ~51 ft/step (~765 ft/s) at 400-550 ft: it presses a tail-chase and overshoots through the 500 ft WEZ floor without braking. The `proximity_penalty` (200-500 ft) only applies when the opponent's ATA < 90 deg, and the TTC term only for mutual head-on, so a chase from behind has no early signal at all.
- *Collisions, NEUTRAL (10, 1.3%):* 7 of 10 are the first head-on pass (step 129-134), both noses within ~7 deg; the reward before is -5/step (70% <= -3: `danger` -49 over 30 steps, no WEZ reward because the opponent holds us inside 10 deg) but a pass costs about the same danger without the extra -300, so there is no incentive to ram; the policy simply does not break the mutual lock in time (closing ~1750 ft/s, the TTC penalty starts at TTC < 3 s ~ 5000 ft and is only -1.1 at 2 s).
- Deliberate ramming is not supported by these data; two real gaps: no braking signal on tail-chase overshoot, and a late, weak signal in the head-on merge.

*Verdict.* The hypothesis is **not supported on its collision part**: in the pool the collision rate is 2.9% (Exp 17: 2.5%), against the bots 1.7% (small sample: 4 vs 9 collisions of 240), and in Stage 1.4's self-play training it rises from 3.7% to 12%. The aim-time part is consistent (Fine 1.8 -> 4.3, VeryFine 0.2 -> 1.3 steps) but not comparable because the angles and ranges changed. Pool Win is lower under the new rules (79.4), the DEFENSIVE start is clearly worse (35.8 vs 60.1), and the opponent-crash share more than doubled (the pool opponents were trained for the 16-step 15-degree rules, not for these). Stage 1.1 never met its gate, but Stage 1.2 exited after 16M steps. Open: the Exp 17 / 18 baselines under the new rules; whether a TTC / braking signal on tail-chase overshoot (and an earlier head-on TTC onset) reduces the DEFENSIVE collisions; why the self-play collision rate rises after 30M steps. Viewer: `watch.py` now draws the checkpoint names, the kill progress, the per-step reward and the 3 degree kill cone (commits `cd76c4f`, `df09c6b` and the reward label).

### Exp 20: 45-degree opponent lock (`opp_lock_deg` 10 -> 45) + 200-500 ft proximity penalty in every aspect (`proximity_all_aspects`), v2 chain from scratch

**Status:** redesigned 2026-10-13. The first launch (only the 45 degree rule, jobs 538047 / 538048 / 538049 @ `7fb196b`) was stopped by the user at ~43.5M steps of Stage 1.1 and its run dir kept as `aborted_exp20_stage1_1_straight`; its results are below and are the reason for the second change. New launch 2026-10-13 on UHEM `cpu2dq`: worktree `~/fighter-rl-exp20` @ `6084eef`, jobs 538065 (Stage 1.1) -> 538066 (Stage 1.2, `afterok`) -> 538067 (Stage 1.4, `afterok`), `slurm_stage.sh`, wandb offline, run dirs `tasks/dogfight_sf_scratch/train_dir/exp20_stage1_*`. Configs `tasks/dogfight_sf_scratch/configs/exp20_stage1_{1_straight,2_mixed,4_stage4}.yaml` = the Exp 19 configs (including the Stage 1.2 `reset_log_std` 0.5 and the mixed ICs in Stages 1.1 / 1.2) with exactly two changes, `opp_lock_deg: 45` and `proximity_all_aspects: true`. **Stopped by the user on 2026-10-13 at 54.3M steps of Stage 1.1** (538065 cancelled, 538066 / 538067 never started); results and reasons in the last section below.

**Changes (both decided by the user, 2026-10-13):**
1. **45 degree opponent lock.** Under `engagement_rules` v2 a kill-cone step only counts when the opponent's nose is at least `opp_lock_deg` away from us (Exp 19: 10 deg, now 45 deg), for both sides (`symmetric_wez`), and the WEZ reward ramp moves with it (0 at 45 deg, full from 55 deg; Exp 19: 10 -> 20; kill and reward stay consistent: no WEZ reward in the opponent's forward 45 deg). The danger penalty (opponent ATA < 30 deg) is unchanged. Env / config parameter `opp_lock_deg` (default 10 = Exp 19), test `test_opp_lock_deg`.
2. **The existing 200-500 ft proximity penalty now applies in every aspect.** This is the `close_severity` part of `proximity_penalty`: inside 200-500 ft the penalty is `-10 * (500 - distance) / 300` per step (0 at 500 ft, -10 at 200 ft, weight 1.0). Until Exp 19 it applied **only while the opponent's ATA < 90 deg**, i.e. it was switched off when we are behind the opponent; with `proximity_all_aspects: true` that condition is dropped, so a tail chase drifting inside 500 ft is penalised too. Nothing else changes: same band, same shape and size, the TTC term of the same penalty (mutual head-on only, onset 3 s) is untouched, the collision penalty stays -300. Size of the effect: drifting from 500 to 200 ft at 100 ft/s costs about -225 in total; a head-on pass through the band at 1750 ft/s about -15. Env / config parameter `proximity_all_aspects` (default false = Exp 19 and earlier), helper `SelfPlayDogfightEnv.proximity_close_severity`, test `test_proximity_all_aspects`. (A terminal 500 ft "bubble" that ends the episode was discussed and not chosen.)

**Why the 45 degree rule:** the Exp 19 analysis (780 NEUTRAL episodes vs the 78-pool) showed that 95% of head-on starts end in a kill at ~2500 ft during the approach, because the pool opponents do not point back (opponent ATA ~41 deg at 3000 ft). The policy learned "hold the nose on target and take the kill in the approach"; when that kill does not come (own ATA 3.5 deg, just outside the cone, or the opponent pointing back) the same reflex carries it into the merge, it starts to turn only inside 2000 ft and collides (CPA median 179 ft). In self-play the opponents do point back, no one can score, and Stage 1.4's training collision rate rose to 12%. Only 35% of those head-on kills had the opponent's ATA >= 45 deg at 3000 ft, so the rule removes about two thirds of the quick forward-quarter kills.

**Why the second change: results of the first launch (45 degree rule only, Stage 1.1, stopped at ~43.5M).**
- *Early-exit evaluations* (40 deterministic episodes vs `straight`): 5.5M 92.5% (3 collisions), 10.5M 95% (2), 15.5M 95% (2), 20.4M 97.5% (1), 25.4M 92.5% (3), 30.4M 100%, 35.4M 100%, 40.4M 97.5% (1); never three 40/40 in a row and every failed episode was a collision.
- *Training vs Exp 19's Stage 1.1* (same 2M windows): collisions 2.6-3.4% of episodes vs 1.1-2.0% from 8M on, NEUTRAL win 0.90-0.91 vs 0.94-0.95, episodes ~850-890 vs 695-770 steps, `danger` -5.0..-5.6 vs -3.0..-4.3; overall win and std the same.
- *Kill geometry* (15.5M snapshots of both runs vs `straight`, 100 episodes per start): Exp 19 took its head-on kills in the approach (opponent ATA at the kill 35 deg, closest approach before the kill 2542 ft, 8% within 1000 ft, 123 steps); the 45 degree rule turned them into tail kills after a merge (opponent ATA 174 deg, closest approach 618 ft, 77% within 1000 ft, 535 steps), with 8 vs 4 collisions per 100. The rule removed the approach kill and made a close merge mandatory in every head-on start.
- *Collision geometry* (25.4M snapshot, 300 episodes vs `straight`): 5 collisions, **none head-on**: 3 from behind (own ATA 0.7-10 deg, opponent ATA 165-175 deg, closing only 42-200 ft/s, kill counter 0) and 2 crossings. In the tail chase the policy drifts inside 500 ft, where there is no kill, no WEZ reward and, because of the ATA < 90 deg condition, no proximity penalty either, until the -300 at 200 ft. Change 2 closes exactly that gap.

**Hypothesis:** with no forward-quarter kill and a penalty for drifting inside 500 ft in any aspect, the policy neither presses nose-on into the merge nor rams a target from behind, so the collision rate falls clearly below Exp 19's (Stage 1.1 training ~1-2%, Stage 1.4 training 12% at the end, pool 2.9%) and the tail-chase collisions of the first launch disappear, while the win rate against the bots and the pool stays meaningful (lower than Exp 19's 79.4% pool Win, because the easy forward-quarter kills are gone). Disproved if the collision rate does not fall, or if the policy no longer finds kills (Stage 1.1 cannot pass its gate, pool Win collapses towards the timeout level).

**Risks:** (a) Stage 1.1 against the `straight` bot needs a merge and a turn onto the tail for every head-on start (longer episodes, see the first launch); (b) more timeouts; (c) defensively, turning the nose into the attacker (own ATA < 45 deg) now blocks the opponent's kill entirely, which may make "turn into the threat and hold" a strong but passive defence; (d) the proximity term now also costs a close tail position inside 500 ft, where no kill counts anyway, so it should only push the policy back to 500-3000 ft; (e) the evaluation (78-pool, bots) is comparable to Exp 19 except for these two rules.

**Evaluation plan:** as Exp 19 (78-pool + 6 bots under the Exp 20 rules, aim times, collision / crash rate, training collision trend), plus the head-on study (NEUTRAL, all 78 opponents x 10), the DEFENSIVE collision study and the collision-geometry classification (head-on / tail / crossing) for direct comparison with Exp 19 and the first launch.

**Results of the relaunch and stop (2026-10-13; Stage 1.1 only, stopped at 54.3M steps).**

*Early-exit evaluations* (40 deterministic episodes vs `straight`): 5.5M 95% (2 collisions, NEUTRAL), 10.5M 100%, 15.5M 97.5% (1, DEFENSIVE), 20.4M 100%, 25.4M 97.5% (1, DEFENSIVE), 30.4M 97.5% (1, OFFENSIVE), 35.4M 100%, 40.4M 97.5% (1, NEUTRAL), 45.4M 100%, 50.3M 97.5% (1, NEUTRAL). From 20M on the results alternate between 40/40 and 39/40 with one collision; the streak never got past 1/3, so the 100%-three-in-a-row gate was out of reach. Over the first four evaluations (5.5-20.4M) the relaunch had 3 failed episodes, the first launch (45 degree rule only) 8 and Exp 19 7.

*Training (stochastic, 10M windows; collision share = -mean `collision_penalty` / 300):*

| Window | Run | Win | NEUTRAL | DEFENSIVE | Collisions | `proximity_penalty` | Episode length | `g_limit_penalty` | std |
|---|---|---|---|---|---|---|---|---|---|
| 10-20M | Exp 20 relaunch | 0.970 | 0.959 | 0.973 | 2.7% | -8.7 | 753 | -12.5 | 0.61 |
| | Exp 20 first launch | 0.974 | 0.918 | 0.989 | 2.3% | -7.2 | 802 | -2.0 | 0.59 |
| | Exp 19 | 0.983 | 0.956 | 0.994 | 1.6% | -4.1 | 693 | -1.7 | 0.60 |
| 20-30M | Exp 20 relaunch | 0.990 | 0.990 | 0.976 | 0.9% | -4.9 | 704 | -8.8 | 0.49 |
| | Exp 20 first launch | 0.976 | 0.950 | 0.980 | 2.3% | -5.2 | 715 | -4.0 | 0.48 |
| | Exp 19 | 0.986 | 0.961 | 0.990 | 1.4% | -3.5 | 632 | -1.8 | 0.48 |
| 30-40M | Exp 20 relaunch | 0.984 | 0.984 | 0.974 | 1.6% | -5.1 | 676 | -7.2 | 0.42 |
| | Exp 20 first launch | 0.992 | 0.965 | 0.994 | 0.8% | -4.3 | 663 | -1.9 | 0.41 |
| | Exp 19 | 0.981 | 0.970 | 0.972 | 1.8% | -3.0 | 643 | -4.2 | 0.40 |
| 40-50M | Exp 20 relaunch | 0.992 | 0.993 | 0.992 | 0.75% | -3.1 | 652 | -3.6 | 0.38 |
| | Exp 20 first launch (to 43.5M) | 0.989 | 0.981 | 0.994 | 1.1% | -3.2 | 664 | -1.4 | 0.38 |
| | Exp 19 | 0.990 | 0.971 | 0.981 | 1.0% | -2.9 | 632 | -4.3 | 0.36 |
| 50-54M | Exp 20 relaunch | 0.989 | 0.985 | 0.990 | 1.1% | -2.5 | 646 | -2.3 | 0.36 |
| | Exp 19 (50-60M) | 0.990 | 0.972 | 0.990 | 0.96% | -3.2 | 615 | -2.0 | 0.33 |

The NEUTRAL (head-on) start became the best of the three runs (win 0.98-0.99), but the overall training collision rate is not lower than Exp 19's (both ~1% from 40M on). The aspect-independent proximity term was visibly paid (-8.7 early, then falling as the policy stayed out of the 200-500 ft band more), and the `g_limit_penalty` rose to -12..-17 per episode around 10-20M (other runs -2..-4) and came back to ~-2 by 50M (not explained; possibly sharp manoeuvres to leave the band).

*DEFENSIVE collision study* (25.4M snapshot, 400 DEFENSIVE episodes vs `straight`; 396 wins, 4 collisions; wins pass at a median minimum distance of 2133 ft, only 5% inside 500 ft): two **crossings during the turn back towards the bot** (steps 179-193: own ATA 30-43 deg, opponent ATA 11-43 deg, closing 1000-1350 ft/s, elevator held at -1 for 100+ steps with no evasive input, own speed down to 180 kt in one case, a 5200 ft dive onto the bot in the other) and two **tail overtakes** (steps 554-610: behind the bot at ~150 kt more speed, own ATA 5-9 deg so no kill counted, full throttle until ~60 steps before, closing 250-320 ft/s; throttle cut and aileron inputs only inside ~600 ft). In all four the mutual head-on TTC term never fired (one angle always outside its 30 deg gate) and the 200-500 ft band penalty started only 0.1-1.2 s before the impact. This is the design input of Exp 21 (closest-point-of-approach warning in any geometry).

*Side finding, roll (corrected 2026-10-13).* Rolls per episode vs `straight` (40 mixed-start episodes per policy, deterministic; full rolls = cumulative |roll angle| / 360), for every stage final available:

| Experiment | Stage 1.1 | Stage 1.2 | Stage 1.4 | per 1000 steps (1.1 -> 1.4) | raw \|aileron\| > 1 (share of steps, 1.1 / 1.2 / 1.4) |
|---|---|---|---|---|---|
| Exp 15 | 12.9 | 14.8 | 17.0 | 18.0 -> 24.6 | 19% / 43% / 63% |
| Exp 17 | 11.8 | 11.9 | 11.1 | 16.0 -> 14.1 | 22% / 24% / 23% |
| Exp 18 | 14.1 | 12.6 | 13.7 | 17.8 -> 15.9 | 30% / 21% / 30% |
| Exp 19 | 11.9 | 8.4 | 10.8 | 17.1 -> 13.8 | 25% / 23% / 33% |
| Exp 21 | 12.6 | - | - | 16.6 | 32% / - / - |

The roll habit is already learnt in Stage 1.1 against the straight bot (~12 per episode, 55-77% of the rolling beyond 6000 ft) and stays flat or falls slightly in the later stages; only Exp 15 (no overshoot penalty) rolled more with every stage. All are above the 12.3.4@55M reference (5.1) and Exp 17's pre-registered gate (<= ~7). **Correction:** an earlier version of this paragraph said the aileron was no longer saturated; that was measured on `DogfightPolicyNet.predict`, which clips the action to [-1, 1]. Measured on the raw network output, the deterministic aileron command is beyond +-1 in 20-33% of the steps for every Exp 17-21 policy (Exp 15's Stage 1.4: 63%): the overshoot penalty reduced the saturation but did not remove it. Unexplained: Exp 17's training metric `raw_aileron_over1_share` ended at ~3% (sampled actions, mixed opponents), far below this 23% (deterministic mean, straight bot). Where the rolling happens (Exp 21 Stage 1.1 final, 60 episodes): 58% at 6000-30000 ft, where `roll_penalty` applies but only costs ~-21 per episode, 24% at 3000-6000 ft, where it is zero, 4% inside 3000 ft. Not addressed yet.

**Why stopped / verdict:** the Stage 1.1 plateau (one collision in every second evaluation; NEUTRAL solved, DEFENSIVE / tail and crossing collisions left) made the gate unreachable before the 125M cap, and Exp 21 (this config plus the CPA warning) was already running in parallel, so the user stopped Exp 20 to save the remaining ~70M steps of Stage 1.1 and the two later stages. Partial verdict on the hypothesis: the 45 degree rule removed the head-on press (head-on collision type gone, NEUTRAL win 0.99), but together with the aspect-independent 200-500 ft term it did **not** bring the collision rate below Exp 19's; the remaining collisions are crossings and tail overtakes that a distance band cannot catch in time. Consequence for Exp 21: it can be compared with Exp 20 only on Stage 1.1 up to 54M; there is no Exp 20 Stage 1.2 / 1.4 baseline.


### Exp 21: closest-point-of-approach (CPA) collision warning in any geometry (`collision_risk: cpa`), on top of Exp 20, v2 chain from scratch

**Status:** launched 2026-10-13 on UHEM `cpu2dq`, in parallel with Exp 20 (same chain, so the two differ only in `collision_risk`): worktree `~/fighter-rl-exp21` @ `0551dab`, jobs 538093 (Stage 1.1) -> 538094 (Stage 1.2, `afterok`) -> 538095 (Stage 1.4, `afterok`), `slurm_stage.sh`, wandb offline, run dirs `tasks/dogfight_sf_scratch/train_dir/exp21_stage1_*` in that worktree. Stage 1.1 finished (gate met at 30.4M, see below); Stages 1.2 / 1.4 running. Configs `tasks/dogfight_sf_scratch/configs/exp21_stage1_{1_straight,2_mixed,4_stage4}.yaml` = the Exp 20 configs (45 degree opponent lock, 200-500 ft proximity penalty in every aspect) with one change, `collision_risk: cpa`.

**Change (designed with the user, 2026-10-13):** the early-warning part of `proximity_penalty` is replaced. Until Exp 20 it was a time-to-collision term for a mutual head-on only (both noses < 30 deg, TTC = distance / closure < 3 s, `-10 * ((3 - TTC) / 3)^2`). Now it is a closest-point-of-approach term in every geometry: with `r` the opponent's relative position and `v` its relative velocity (NED, ft and ft/s, the same vectors the reward already uses), assuming both aircraft keep their velocity,
- `t_cpa = -(r . v) / |v|^2` (time to the closest approach, from minimising `|r + v t|^2`), `d_cpa = |r + v t_cpa|` (the miss distance);
- severity `f * g` with `f = ((5 - t_cpa) / 5)^2` for `0 < t_cpa < 5 s` (0 otherwise, also when diverging) and `g = clip((800 - d_cpa) / (800 - 200), 0, 1)` (1 at the 200 ft collision radius, 0 for a miss of 800 ft or more);
- `proximity_penalty = -10 * max(band, f * g)` per step, where `band` is the unchanged 200-500 ft term (every aspect, Exp 20). Weight, collision penalty (-300) and everything else as Exp 20.
Code: `SelfPlayDogfightEnv.cpa_severity`, env / config parameter `collision_risk` (`ttc` default = Exp 20 and earlier, `cpa`), test `test_cpa_severity`; the in-env value was checked step by step against the offline design on two recorded collisions (difference 0.000).

**Why (the design data):** Exp 20's Stage 1.1 (relaunch) keeps losing one evaluation episode in two to a collision, now never head-on: in 400 DEFENSIVE episodes of its 25M snapshot vs `straight` the 4 collisions were 2 crossings during the turn back towards the bot (own ATA 30-43 deg, opponent ATA 11-43 deg, closing 1000-1350 ft/s, no evasive input) and 2 tail overtakes (behind the bot at ~150 kt more speed, own ATA 5-9 deg so no kill, full throttle until ~60 steps before, closing 250-320 ft/s). The mutual head-on TTC term never fired in any of them (one angle always outside its 30 deg gate), and the 200-500 ft band penalty starts only 0.1-1.2 s before the impact, too late at these closing speeds. Applied offline to 694 victories and 6 collisions of that policy (all four starts), the chosen CPA term starts 2.9-3.9 s before each collision (1100-6800 ft away), adds about -200 over a collision approach, penalises 18% of the victories by on average -13, and every penalised victory really passed within 1000 ft of the bot within the next 3 s (no false alarm beyond 2000 ft); during a kill it costs -0.5 on average. A wider variant (onset 5 s, 1000 ft, linear) gave 16% false alarms and was rejected; the narrower 500 ft variant penalises only true collision courses. Design plots: session scratch `cpa_design.png`.

**Hypothesis:** an early, geometry-independent warning that only fires on a real collision course lets the policy learn to break off a crossing and to manage overtake (throttle back, lag) before the 500 ft band, so the collision rate falls clearly below Exp 20's at matching steps (Stage 1.1 training ~1-3%, evaluation ~1 in 40 episodes), Stage 1.1 meets its three-in-a-row gate, and the Stage 1.4 self-play collision rate stays far below Exp 19's 12%. Disproved if the collision rate does not fall below Exp 20's, or if the warning makes the policy avoid the merge / the tail altogether (fewer kills, longer episodes, more timeouts), or if in self-play the straight-line extrapolation produces many false alarms (penalised victories that never came within 1000 ft).

**Risks:** (a) straight-line extrapolation in a turning fight: measured only against the straight bot so far, to be re-measured on Stage 1.4 self-play data; (b) the term may reward staying out of the 500-3000 ft kill band if the opponent closes on us; (c) total per-step proximity penalty up to -10 now applies more often, which interacts with the `g_limit_penalty` rise seen in Exp 20 (sharp manoeuvres to leave the band).

**Evaluation plan:** as Exp 20, plus the same offline check of the CPA term on Stage 1.4 self-play episodes (false-alarm rate) and the collision-geometry classification.

**Stage 1.1 result (2026-10-13): the 100% gate was met at 30.4M steps, the first time in the v2 chains.** Early-exit evaluations (40 deterministic episodes vs `straight`): 5.5M, 10.5M and 15.5M 95% each (the same two episodes, one NEUTRAL and one DEFENSIVE, collided three times in a row: the evaluation uses fixed seeds, so this was one systematic case per start, not noise), then 20.4M 100%, 25.4M 100%, 30.4M 100% -> streak 3/3, stage stopped at 30.7M steps and exported `final_policy.pt`; Stage 1.2 (538094) started automatically. For comparison, Exp 17, both Exp 19 launches and both Exp 20 launches never met this gate (Exp 17 / 19 ran to the 125M cap, Exp 20 was stopped at 43.5M / 54.3M with one collision in every second evaluation).

*Training (stochastic, 5M windows; collision share = -mean `collision_penalty` / 300), vs the Exp 20 relaunch and Exp 19 at the same steps:*

| Window | Run | Win | NEUTRAL | DEFENSIVE | Collisions | `proximity_penalty` | Episode length | `g_limit_penalty` | std |
|---|---|---|---|---|---|---|---|---|---|
| 0-5M | Exp 21 | 0.41 | 0.33 | 0.36 | 5.7% | -41.4 | 1477 | -6.0 | 0.92 |
| | Exp 20 | 0.41 | 0.32 | 0.36 | 5.2% | -20.3 | 1503 | -5.7 | 0.92 |
| | Exp 19 | 0.42 | 0.35 | 0.37 | 4.5% | -4.9 | 1465 | -6.4 | 0.92 |
| 5-10M | Exp 21 | 0.97 | 0.92 | 0.99 | 1.8% | -21.2 | 910 | -2.7 | 0.76 |
| | Exp 20 | 0.96 | 0.91 | 0.98 | 3.6% | -10.3 | 895 | -4.6 | 0.76 |
| | Exp 19 | 0.97 | 0.95 | 0.98 | 2.2% | -4.8 | 879 | -2.0 | 0.76 |
| 10-15M | Exp 21 | 0.99 | 0.94 | 1.00 | 1.2% | -15.9 | 752 | -2.7 | 0.64 |
| | Exp 20 | 0.97 | 0.95 | 0.98 | 2.8% | -9.0 | 766 | -9.2 | 0.64 |
| | Exp 19 | 0.98 | 0.95 | 0.99 | 1.8% | -4.4 | 720 | -1.7 | 0.64 |
| 15-20M | Exp 21 | 0.99 | 0.98 | 1.00 | 0.7% | -10.4 | 709 | -4.1 | 0.54 |
| | Exp 20 | 0.97 | 0.97 | 0.97 | 2.6% | -8.3 | 740 | -15.9 | 0.57 |
| | Exp 19 | 0.98 | 0.96 | 0.99 | 1.5% | -3.7 | 667 | -1.8 | 0.56 |
| 20-25M | Exp 21 | 0.99 | 0.98 | 1.00 | 0.8% | -9.5 | 696 | -4.1 | 0.48 |
| | Exp 20 | 0.99 | 0.99 | 0.98 | 0.9% | -5.1 | 721 | -8.8 | 0.51 |
| | Exp 19 | 0.98 | 0.97 | 0.99 | 1.5% | -3.3 | 635 | -1.9 | 0.50 |
| 25-30M | Exp 21 | 1.00 | 0.99 | 0.99 | **0.3%** | -7.1 | 682 | -3.2 | 0.44 |
| | Exp 20 | 0.99 | 0.99 | 0.97 | 1.0% | -4.7 | 688 | -8.8 | 0.46 |
| | Exp 19 | 0.99 | 0.96 | 0.99 | 1.3% | -3.7 | 630 | -1.7 | 0.45 |

Reading: from 5M on Exp 21 has the lowest training collision rate in every window (1.8 -> 1.2 -> 0.7 -> 0.8 -> 0.3%; Exp 20 0.9-3.6%, Exp 19 1.3-2.2%), only the first 5M (while the new term is being learnt, `proximity_penalty` -41) is slightly worse. All starts are at 0.98-1.00 win from 15M on (NEUTRAL was 0.92-0.94 at 5-15M, then caught up). The `g_limit_penalty` stays at the Exp 19 level (-2.7..-4.1) instead of Exp 20's -9..-16, consistent with the guess that Exp 20's hard manoeuvres came from leaving the 500 ft band late; an early warning avoids them. `proximity_penalty` (now the combined band + CPA term, not logged separately) falls from -41 to -7 per episode as the policy stops flying collision courses; it stays above the other runs partly because the CPA term exists at all. Episode length as Exp 20 (~680-700, ~50 steps longer than Exp 19, the 45 degree rule), std on the same curve in all three runs (0.92 -> 0.44; Stage 1.2 re-inflates it to 0.5).

Partial reading of the hypothesis (Stage 1.1 only, against the straight bot): supported so far: collisions clearly below Exp 20 and Exp 19, the gate met, no g-load side effect, no loss of kills. The decisive test is Stage 1.4 (self-play; Exp 19's training collision rate rose to 12% there), plus the planned false-alarm check of the CPA term on self-play episodes.

### Exp 22 (Stage 1.5, team training): 2v1 / 3v1 / 2v2 / 3v2 / 2v3 / 3v3 on top of the Exp 21 final, anchored self-play league (`exp22_team`)

**Status:** submitted 2026-10-15 on UHEM `cpu2dq`: worktree `~/fighter-rl-exp22` @ `da72aa0`, job 539039 (`slurm_stage.sh`, STAGE=exp22_team, 14 h limit, 64 workers sync), run dir `tasks/dogfight_sf_scratch/train_dir/exp22_team`; the 26 anchor checkpoints copied into the worktree's `eval_pool/`. The first submission (539037 @ `bb0a59e`, never started) was cancelled for a bug: only the blue learner had its untrained team-input weights zeroed, so the red 1v1 policies (the league seed snap_0 and the 14 v2 / v3 anchors) flew with random weights on the now non-zero friend / extra-enemy inputs (fixed: `team_start_policy`, test `test_team_start_policy`). Pending at submission: every node of every partition drained since 2026-10-14 16:41 (`ELEKTRIK_KESINTISI`, a power outage; some `ALTAY_II` / `BOZUK`); the job starts when they return. Smoke test after the fix (local, 0.8M valid samples, the Exp 21 final as blue = the starting point): team win 0.73 (vs league 0.62, anchors 0.86, bots 1.00), per scenario 1v1 0.36, 2v1 0.93, 3v1 1.00, 2v2 0.68, 3v2 0.78, 2v3 0.48, 3v3 0.78; draws 0.03, friendly collisions 0.05 per episode, 104 s average episode. Design: `TEAM_TRAINING_DESIGN.md` (decisions by the user 2026-10-14 / 15). Config `tasks/dogfight_sf_scratch/configs/exp22_team.yaml`.

**Setup:**
- **Learning:** shared-policy IPPO. Every blue aircraft is a Sample Factory agent running the same policy, with its own observation (v3: the designated target with history, the 2 nearest other enemies, the 2 nearest friends) and no central critic. Warm start from the Exp 21 Stage 1.4 final (`e21_s14.pt`). The first-layer weights of the extra-enemy / friend inputs, never trained in 1v1 and still at their random init, are zeroed, so the policy starts exactly 1v1-identical (`test_zero_team_inputs`). `reset_log_std` none, `ent_coef` 0.003, other PPO settings as Exp 21 Stage 1.4.
- **Env:** `TeamDogfightEnv` (`team_dogfight.py`).
  - Each episode draws one scenario: 2v1 / 3v1 / 2v2 / 3v2 / 2v3 / 3v3 at 15% each, plus 1v1 at 10%.
  - Episodes are 450 s.
  - Team starts are neutral / offensive / defensive / random (the mixed IC weights), each team in vic or line-abreast formation with 1500-6000 ft spacing.
  - Engagement rules are Exp 21's (v2, 3 deg / 500-3000 ft kill cone, 5-step kill, `opp_lock_deg` 45, proximity in every aspect, CPA).
  - Every enemy can be killed (a kill counter for every shooter-enemy pair).
  - Shaping and WEZ reward apply only against the designated target. The target is chosen nearest 50% / most threatening 25% / random 25%, redrawn every 10-20 s and when the target dies.
  - Danger comes from the most threatening enemy; proximity and CPA from the closest call among all other aircraft, friends included.
  - A collision with any aircraft, friend or enemy, is -300 and kills both.
- **Team reward:** +50 to every other living blue per blue kill, -50 to them per blue loss, +100 to the living blues when the red team is gone without a red crash (an opponent crash stays neutral, as in 1v1).
- **Red team, one draw per episode:**
  - 60%: the run's own league snapshots (every 5M; snap_0 = Exp 21 final).
  - 30%: one of 26 anchor checkpoints. The scratch chain's Exp 15-21 policies (v2 and v3 observations) and the middle and last checkpoint of each of the six old pool78 runs (Exp 11.11-12.3.5, SB3). Each red policy gets the observation it was trained on.
  - 10%: the six scripted bots, a behavior per red, each reacting to its nearest living blue. `scripted_controls` was refactored to a per-aircraft function, and the 1v1 traces of all 6 behaviors are identical before and after.
- **Sample Factory:**
  - 3 agent slots per env. Dead and empty slots (the third slot in 2-blue scenarios) report `is_active=False` and are masked.
  - `env_steps` count only valid samples, so `total_timesteps` 200M = 200M real agent samples. Sample Factory itself would also count the masked slots, ~40% of all slots.
  - 128 envs x 3 slots x 1024 rollout = 24 x 16384 samples per update (sync mode).
- **Checks:**
  - N = M = 1 regression: in compat mode with the team terms off, the team reward code gives the 1v1 env's rewards, reward components, dones and observations at every step (6 seeds: victory, defeat, timeouts).
  - The wrapper's slot rules (`test_sf_wrapper_slots`), every red kind and observation format (`test_red_kinds`).
  - A local smoke training run.
- **Metrics:** `team/{win,loss,draw}`, overall, per scenario (`team/2v1_win` ...) and per red kind (`team/vs_league_*`, `vs_anchors_*`, `vs_bots_*`); kills, losses, friendly / enemy collisions, crashes, red crashes and episode length per episode; plus the per-blue 1v1 metrics (`rewards/*`, `outcome/*`, `rewards/team_reward`). The 1v1 bot evaluation every 50M stays as a regression monitor.

**Hypothesis:** the 1v1 engagement policy carries over to team fights, and shared-policy IPPO with team-shared terms and an anchored league teaches it to use numbers and to avoid friends:
- (a) against the anchors, with 2 or 3 blues vs fewer or equal reds, the team win rate rises clearly above where it starts (the Exp 21 final flying in teams, measured at the start of the run and with `eval_team.py`);
- (b) friendly collisions stay rare (< 2% of episodes) without a curriculum, since the CPA warning already covers friends;
- (c) the 1v1 bot evaluation stays near the Exp 21 final, with no forgetting thanks to the 10% 1v1 share;
- (d) unlike Exp 21 Stage 1.4, self-play does not drift into passivity: the timeout (`team/draw`) share stays low because the anchors keep the league honest.

Disproved if:
- the team win rate against the anchors does not improve over the Exp 21 final in teams;
- friendly collisions dominate the losses;
- the 1v1 bot win rate drops clearly;
- or draws / timeouts rise above ~30%.

**Risks:**
- (a) credit noise from the team terms (a blue rewarded for a teammate's kill);
- (b) target reassignment every 10-20 s breaks up engagements;
- (c) frozen red teams that are too weak lead to overfitting to easy wins (hence the league);
- (d) the wasted simulation of masked slots, ~1.6x more CPU per real sample than the counted steps suggest.

**Evaluation plan:** `eval_team.py` (to be written during the run): the blue policy deterministic, 50-100 episodes per scenario against (a) the Exp 21 final in teams, (b) the old pool, (c) the scripted bots in teams. Baseline: the Exp 21 final itself as blue in the same matchups.

**Results (2026-10-16 / 18).** The run finished: 200.2M valid samples in 6 h 23 min (job 539039). The training-curve numbers below come from the TensorBoard summaries read on UHEM on 2026-10-16 (not re-read since; the run directory is only on the cluster); the cross-evaluation was recomputed from the local `eval_results/e22_cross_50M_20261016.json`.

*Training curves (pool-relative, stochastic):*
- team win vs the anchors flat at ~0.88 from start to end; vs the scripted bots 0.91 -> 0.93;
- per scenario: 2v3 0.35 -> 0.42, 2v2 0.62 -> 0.69, 3v3 flat at ~0.70;
- friendly collisions 0.056 -> 0.046 per episode;
- `log_std` stayed at its warm-start value (-0.81).

*1v1 regression monitor (six scripted bots, every 50M):* 50M 97.1%, 100M 98.8%, 150M 97.5%, final (200M) 95.8% with 4.2% collisions.

*Use of the team inputs* (permutation importance on the 95M snapshot): the policy uses the second enemy and the first friend slot only modestly (~0.22 action std when shuffled, vs ~1.2-2.6 for the target's features); the value head relies on them more.

*Cross-evaluation of the 50M-interval snapshots* (each pair 100 team episodes, scenario mix and starts as in training, both sides swapped; score = win 1, draw 0.5, from each checkpoint's side):

| | vs 0M | vs 50M | vs 100M | vs 150M | vs 200M | mean | friendly coll. / ep (as blue) | crashes / ep (as blue) |
|---|---|---|---|---|---|---|---|---|
| 0M (= Exp 21 final, team inputs zeroed) | - | 0.54 | 0.47 | 0.45 | 0.47 | 0.481 | 0.055 | 0.07 |
| 50M | 0.46 | - | 0.43 | 0.50 | 0.42 | 0.451 | 0.055 | 0.12 |
| **100M** | 0.53 | 0.57 | - | 0.53 | 0.51 | **0.535** | **0.025** | **0.04** |
| 150M | 0.55 | 0.50 | 0.47 | - | 0.54 | 0.516 | 0.035 | 0.055 |
| 200M | 0.53 | 0.58 | 0.49 | 0.46 | - | 0.516 | 0.085 | 0.085 |

No steady progression after 100M: 100M has the best mean score and the fewest friendly collisions and crashes, 200M the most. In every later 1v1 evaluation (Eval X1: Han tree, AMLB, both protocols) 100M is clearly ahead of 200M, which times out more (more passive).

*Against the hypothesis:*
- (a) team win vs the anchors did not rise (flat ~0.88), and the deterministic `eval_team.py` baseline was never written: **not shown**;
- (b) friendly collisions ~0.05 per episode in training (0.025-0.085 per blue team in the cross-eval), above the 2% target: **not met**, though they never dominate the losses;
- (c) the 1v1 bot win rate stayed at 95.8-98.8%: **holds** (no forgetting);
- (d) draws stayed low (0.5-3% in the cross-eval): **holds**.

**Verdict:** partial. Team training kept the 1v1 skill and produced a better 1v1 policy at 100M (E22@100 is our strongest model in every 1v1 evaluation since, see Eval X1), but the team-play gains are small and flat after ~100M. Likely bottlenecks: the target assignment sits outside the policy (it cannot pick or keep its own target), and the team reward does not credit each aircraft's own contribution. Side effect seen in Eval X1: E22@100 presses head-on merges harder than E21 (more 200 ft collisions against a non-yielding opponent). Missing: `eval_team.py` (deterministic team evaluation with the Exp 21 final as baseline).

### Eval X1 (external benchmarks): Han et al.'s decision tree and NASA's AMLB against E21 / E22@100 / E22@200 (2026-10-18)

**Status:** evaluation only, no training. Local runs on 2026-10-18 (`tasks/dogfight_sf_scratch/eval_han.py`, results and markdown reports under `tasks/dogfight_sf_scratch/eval_results/{han,aml}/`, specs under `tasks/dogfight_sf_scratch/eval_specs/`). Targets: E21 = `eval_pool/targets/e21_s14.pt` (Exp 21 final), E22@100 / E22@200 = the Exp 22 snapshots at 100M / 200M. All episodes deterministic and paired (the seed depends only on the episode index, so every target meets the same starts).

**Opponents (both eval-only, never seen in training):**
- **Han et al. decision tree** (arXiv 2407.01571; `tasks/dogfight/han_bot.py` by a teammate, `HAN_BASELINE.md`): 8 variants `han_<SP><ES><YY>` (self-protection / escape / yo-yo switches), ported into the scratch env (`opponent_behavior="han_*"`).
- **AMLB**, the IF => THEN Adaptive Maneuvering Logic (NASA CR-4160, 1988; `aml_bot.py`, `AML_BASELINE.md`): REACTB's lead / lag / pointing / tail-chase-evasion logic, dive recovery from the report's `RECAGB` table, JSBSim-measured F-16 load-factor tables (`aml_tables.py`); `aml_b_bfm` adds SELCTB's basic fighter maneuvers (climb, diving overshoot, vertical overshoot).

**Hypothesis** (not written down before the runs, recorded here afterwards; it is the expectation the runs were set up to test): E22@100, our strongest 1v1 policy in every internal evaluation, beats a published rule-based opponent it has never seen and stays at or above the published learned agent's numbers (Han's DDQN, Table I mean win 66.4%) under that paper's own protocol; the ordering E22@100 > E21 > E22@200 of the Exp 22 cross-evaluation holds. Disproved if E22@100 falls below 66.4% under the authors' protocol or a classic bot kills it regularly.

**Protocols:**

| Name | Kill rule | Collision / ground | Time | Starts | Notes |
|---|---|---|---|---|---|
| v2 (200 ft) | our training rule: 500-3000 ft, nose ATA < 3 deg, 5 steps in a row (decaying), no kill while the other's nose is within 45 deg | 200 ft at the step end / 1000 ft | 180 s | `han` (paper generator clipped to 10-20k ft, M 0.5-0.9, > 2220 m apart) x40 + our random x30 / neutral / offensive / defensive x10 | the teammate's bot settings (15 Hz decisions, 1500 m protection) |
| v1 | old rule: < 3000 ft, velocity ATA < 15 deg, 16 steps, face-shot rule | 200 ft / 1000 ft | 180 s | as above | comparable with the teammate's old-model numbers |
| v2 + 50 ft | v2 | **50 ft on the closest approach within the step** (`collision_radius_ft`) / 1000 ft | 180 s | as above | |
| Han rules, 1 deg | paper text: 100-1000 m, **nose** ATA <= 1 deg, 1 s of damage in total | 33 ft / 33 ft | 300 s | `han_full` (paper: 3-8 km, M 0.3-0.9) x100 | bot protection 1000 m; superseded by han_code |
| **han_code (1:1)** | **the authors' code** (github.com/Han-Adam/Dogfight, `train/Env`): ATA < 2 deg from the nose (`heading` = body x axis), 100 < d < 1000 m, 1 s cumulative, both sides shoot, no face-shot rule | 10 m (tie) / 10 m, stall alpha > 45 deg = crash, no out-of-bounds | 300 s | `han_full` x400 | bot decides once per second, attitude tracking inside 3 km (`train/Env/strategy.py`), 1000 m protection, binary throttle; **their bookkeeping** (`train/transform.py`): at the time limit the side with less damage taken wins |

Only deliberate difference in han_code: the aircraft (JSBSim F-16 with its FBW instead of the authors' Stevens & Lewis model, the bot's PID gains retuned to it by the teammate).

**Results, Han decision tree** (win %, all 8 variants pooled unless noted; Table I = Han's DDQN against the same 8 variants, mean 66.4 / loss 21.6 / tie 12.0):

| Protocol | E21 | E22@100 | E22@200 | Notes |
|---|---|---|---|---|
| v2 (200 ft) | 61.8 (L 1.8) | 61.4 (L 0.0) | 33.8 (L 5.5) | E22@100 collides in 22.8% (ties); `han` starts only: 55.0 / 57.2 / 37.5 |
| v1 | 62.2 (L 14.2) | 62.9 (L 12.0) | 35.6 (L 25.5) | `han` starts: 54.4 / 63.4 / 35.3; the bot kills under the 15 deg rule |
| v2 + 50 ft | 64.0 (L 2.0) | **74.6** (L 1.5) | 37.5 (L 5.5) | collisions 22.8 -> 1.0% (E22@100); `han` starts: 57.5 / **74.7** / 42.5, per variant (111..000) E22@100 85 85 82 82 70 68 62 62 |
| Han rules, 1 deg | 57.5 (kill 29.4, bot crash 28.1) | 83.8 (kill 51.2, bot crash 32.5) | 53.6 | timeouts 34.6 / 12.1 / 44.1 (1 deg held for 1 s is hard); a first run with a velocity-based ATA (wrong, see below) was stopped |
| **han_code (1:1)** | Han W **91.6** / L 5.9 / T 2.5 (strict 87.2: kill 70.3, bot crash 17.0) | Han W **92.8** / L 5.0 / T 2.2 (strict 92.2: kill 78.3, bot crash 13.9) | - | per variant 89-94% for both, vs Table I 53-86%; the bot's kills (4.0-4.2%) come from the same 16-17 starts in all 8 variants, mostly within 12-24 s |

**Results, AMLB** (win %):

| Protocol | E21 | E22@100 | E22@200 |
|---|---|---|---|
| v2 + 50 ft, 400 episodes | 86.8 (L 1.0, timeout 12.2) | **96.2** (L 0.0, timeout 3.5) | 86.0 (L 3.2) |
| han_code, 400 episodes | Han W 97.2 (strict 93.8; bot crash / stall 12.2) | Han W **98.8** (strict 97.8) | Han W 97.8 |
| `aml_b_bfm`, v2 + 50 ft, 100-episode pilot | 95 | 100 | - |

**Analyses:**
- *Collisions under v2 (200 ft):* all 182 collisions of E22@100 were head-on merges at the first close pass, from only 26 distinct starts (20 of them in all 8 variants): 1 s before impact both noses within ~4-8 deg, closure ~1600 ft/s, our nose inside the 3 deg cone in 94 of them (no kill possible: the bot's nose is within 45 deg), the CPA / proximity warning only ~2.3 s before impact, throttle cut late. E21 turned 82 of these episodes into kills (26 collisions); E22@100's team training made it more willing to press head-on merges. With a realistic 50 ft radius (the F-16 is 49 ft long, 31 ft span) they become close passes and mostly kills; the 200 ft radius (4 lengths) inflates collisions.
- *ATA definition:* the authors' `heading` is `rotation_body2earth[:, 0]`, the nose (their model is 6-DOF), so the nose-based ATA is right; a velocity-based ATA (first Han-rules run, stopped after 7 cells, kept as `..._velocityATA_partial_...`) halved our kills because the nose and the velocity differ by the angle of attack in a turn.
- *Paper vs code:* the paper says ATA <= 1 deg, the code uses < 2 deg; the code's evaluation (`train/`) never selects position tracking inside 3 km (commented out); the paper's Table I uses 400 episodes, `transform.py` loops over 100.
- *Bot crashes (Han tree):* triggered by the escape maneuver (split-S when we sit on its tail and it is lower), at full throttle (M 0.9-1.16); the height protection fires at -50..-89 deg pitch, 700-1270 ft/s sink, 3-5 s before impact, too late for the JSBSim F-16, which also has to roll upright first (the paper's point-mass model rolls instantly). Partly the tree's real weakness (Han's own agent found "Dive and Chase"), partly the 6-DOF port.
- *Why the scores jump between protocols (E22@100 vs the tree: 74.6% under v2 + 50 ft, 92.2% under han_code):* the 45 deg lock (the tree keeps its nose on us and blocks our kill: under v2 the timeouts had our WEZ time ~0 and the bot's ~38 steps), 300 s instead of 180 s, cumulative damage; the 2 deg cone (vs 3) works the other way. Timeouts fell from 21.6% to 3.2%.
- *Why AMLB is weaker than the tree:* its tail-chase evasion (rho - 90 deg, re-decided every second) is a predictable climbing spiral that turns its nose away from the attacker (our kill is not blocked); its pointing algorithm (the only shot) gets ~1% of the time. The execution layer was checked (roll error closes in 0.3-0.7 s after each decision, commanded g achieved). The BFMs do not help (tail-chase evasion 19-33% -> 43%), consistent with CR-4160, which added them to reduce predictability and tested the diving overshoot only against a straight-flying target.
- *Why both classic bots lose so clearly:* our policy flies the stick at 15 Hz up to ~9 g, the Han agent and tree pick maneuvers under a 5 g / alpha 20 deg guidance limit; the kill rules reward the fine nose aim our policies were trained for (v2 WEZ reward peaks at 0 deg).

**Verdict:** hypothesis holds. Under the authors' own protocol E22@100 wins 92.8% (their bookkeeping) against the decision tree, above Table I's DDQN (66.4% mean, 53-86% per variant), and 98.8% against AMLB; the classic bots kill it in at most ~5% of the episodes. Order E22@100 > E21 > E22@200 everywhere (E22@200 is the most passive: most timeouts). Not a like-for-like algorithm comparison: different agent classes (continuous 15 Hz control and the full g envelope vs 8 macro-maneuvers under 5 g), different aircraft model, the tree's 6-DOF crashes. Next external benchmarks: Han's DDQN itself (`test/Record9/445_Q_Net.pth`, 13 -> 512 -> 256 -> 8, its maneuvers flown by `HanBot`), a LAG (liuqh16/LAG) 1v1 NoWeapon agent trained with its published config, a g-limited ablation of our policy.

**Human play** (`play.py`, mouse aim, real-time, against E22@100): from head-on starts 1 win in 36 episodes (30 losses, mostly by kill, 5 draws); the replays show the policy holding its nose on the human through the merge and killing when the human breaks away (human ATA 50-126 deg, the policy's 1-3 deg at 1.6-2.9k ft): it plays the 45 deg lock. From offensive starts with the lock off, 2 human wins in 5 finished episodes.

### Exp 23 / 23.1 / 23.2: Stage 5 noise training of the v2 line from E22@100 (2026-10-19 .. 25)

**Status:** finished; noise is set aside for now (back to it after the E24.3 self-play work). Configs `exp23_stage5_e22` (Exp 23; `exp23_stage5_e21` is the E21 arm), `exp23_1_stage5_e22_gate`, `exp23_2_stage5_e22_weighted`; 100M steps each (UHEM `cpu2dq`, 1 h 43 min for 23.2), single seed per run. Evaluation: `eval_specs/exp23*_han_v2_noise.json` (Han tree, opponent lock off, 300 s with the 180 s outcome recorded, 100 paired starts x 8 variants, noise clean / 1/2 / 1x / 2x), `exp23*_bots_noise.json` (six scripted bots), the lock-on bridge and han_code; tables and plots in `eval_results/exp23_1_six/`, `exp23_2_six/`.

**Hypothesis:** training the E22@100 policy under sensor / control noise, wind and delay (Exp 14.2's schedule) makes it robust to noise without losing the clean level; and the late-training decline (peak 30-50M, then worse against external opponents) is caused by the league pool: (23.1) snapshots that cannot beat the Han tree dilute it, a timeout costs nothing; (23.2) every pool member should be drawn by how well it plays and the bots should shoot back. Disproved if the 100M model is below the clean E22@100 at every noise level, or the decline stays.

**Changes:** Exp 23 = noise training only. Exp 23.1 = + `truncation_penalty` (-100 on a timeout) + the pool gate (each 5M snapshot is played against the Han tree in the clean env and joins the pool only at >= 60%; seed opponents at >= 50%). Exp 23.2 = + opponents drawn with weight max(Han win - 0.5, 0.02), no admission bars, the pure / lead pursuit bots with `bot_wez` at a 20% bot share; seeds e21_s14, e22_150M, e19_s14 (the 294-dim e17b seeds crashed the first launch: a seed's first layer must match the learner's 308 inputs, now tested).

**Results (Han + scripted bots, 300 s, win % clean / 1/2 / 1x / 2x):**

| model | clean | 1/2 | 1x | 2x |
|---|---|---|---|---|
| E22@100 (no noise training) | 84.9 | 83.0 | 83.9 | 75.6 |
| Exp 23 final | 79.3 | 74.2 | 75.1 | 73.9 |
| Exp 23.1 @50M / final | 87.3 / 77.9 | 86.4 / 78.6 | 88.3 / 76.1 | 82.1 / 77.9 |
| Exp 23.2 @60M / final | 83.5 / 80.8 | 76.6 / 80.2 | 80.4 / 81.9 | 80.0 / 80.5 |

han_code (180 s, clean / 1x / 2x): E22@100 93.2 / 89.5 / 68.9; Exp 23 82.8 / 69.9 / 61.8; 23.1 final 85.6 / 79.8 / 65.1; 23.2 final 89.9 / 88.5 / 73.8.

**Findings:** (a) plain noise training (Exp 23) did not beat the clean model at any level. (b) The gate and the weighting shrink the late decline (clean total 87.3 -> 77.9 in 23.1, 83.5 -> 80.8 in 23.2) and the 23.2 final is flat over the noise levels (80-82) and above E22@100 at 2x (+5), but its peak is lower and later than 23.1's. (c) The clean loss against E22@100 sits almost entirely in the **defensive starts** (Han 300 s, clean: E22@100 90%, 23.1 85 -> 75 -> 0 at 30 / 50 / 100M, 23.2 35 -> 15 -> 10 -> 0 at 30 / 50 / 60 / 100M; the other start sets are at or above E22@100): without them the 23.2 final is above E22@100 at every level (total 300 s 83.8 / 83.2 / 85.4 / 83.2 vs 82.6 / 82.6 / 82.2 / 74.2). In training the defensive win rate is 7-12% throughout, so the skill is forgotten, not learnt. (d) A cell has only 100 distinct starts (the 8 Han variants share them and play pairwise alike), so the standard error is ~4-5 points: dips such as 1/2 below 1x are not established; a repeat needs ~400 starts.

**Random starts only (Han + scripted bots, 300 s, 390 episodes per cell; Han alone 240, in brackets; win % clean / 1/2 / 1x / 2x):**

| model | total | Han only |
|---|---|---|
| E22@100 | 79.5 / 81.5 / 78.5 / 76.2 | 66.7 / 70.0 / 65.0 / 61.2 |
| Exp 23 final | 76.4 / 70.3 / 78.5 / 77.9 | 61.7 / 51.7 / 65.0 / 65.0 |
| Exp 23.1 @50M | 80.0 / 87.2 / 86.2 / 84.4 | 67.5 / 79.2 / 77.5 / 74.6 |
| Exp 23.1 final | 75.6 / 74.1 / 75.4 / 79.2 | 60.4 / 57.9 / 60.0 / 66.2 |
| Exp 23.2 @60M | 85.6 / 76.9 / 85.4 / 84.1 | 78.3 / 63.3 / 76.7 / 74.6 |
| Exp 23.2 final | 80.8 / 79.2 / 81.3 / 84.6 | 68.8 / 66.7 / 69.6 / 75.8 |

In the random starts there is no defensive loss: the 23.2 final is at E22@100's level clean and +8 at 2x (total), timeouts 0.3 / 3.1 / 0.0 / 8.7%; the late decline is smaller than in 23.1 (23.1: @50M -> final -4 to -10 points, 23.2: @60M -> final -5 clean, 0 at 2x). The 1/2 dip shows again for several models (23.2 @50M and @60M, Exp 23) and stays unexplained with 240 Han episodes per cell.

**Verdict:** partly confirmed. The pool gate / weighting address the decline in part (the final is much closer to the peak) and give noise-robust finals, none beats the best clean checkpoint, and the defensive forgetting is open. Next: the defensive starts (more of them, winnable opponents there), a KL anchor, checkpoint selection by a held-out score; noise training resumes after the E24.3 self-play work.

### Exp 24: head-on shots back (5 deg lock), 50 ft collision, bots that shoot back (pure / lead pursuit), v2 chain from scratch

**Status:** submitted 2026-10-22 on UHEM `cpu2dq`: worktree `~/fighter-rl-exp24` @ `88231c7`, jobs 544315 (Stage 1.1, `cpu2dq`, 64 workers; gate met at 15.5M steps, 15 min) -> 544337 (Stage 1.2) -> 544338 (Stage 1.4, `afterok`), `slurm_stage.sh` (sync, wandb offline). Stages 1.2 / 1.4 run on **`a100q`** (64 cores, the A100 unused, billed 2x CPU-hours) with `NUM_WORKERS=64`, 5 h / 6 h limits: when Stage 1.1 ended its `cpu2dq` node went to another user's 24 h job within 12 s, and Slurm estimated Stage 1.2's `cpu2dq` start at 2026-10-23 21:40 (~43 h, every `cpu2dq` node busy). Before that move they were resubmitted on `cpu2dq` with `NUM_WORKERS=128` (544318 / 544319; first submitted as 544316 / 544317 with 64), cancelled before they started. The 128-worker reasoning: in Stage 1.1 the 64 workers each sat at ~55% CPU (idle while the learner updates) and the node's load was ~73 of 128 cores; `num_vec_envs` stays 256 (2 envs per worker), so the samples per update and the science are unchanged, only the rollout phase is shorter (estimated up to ~1.35x overall). Stage 1.1 ran at ~19.5k FPS (Exp 21's: ~20k), run dirs `tasks/dogfight_sf_scratch/train_dir/exp24_stage1_*` in that worktree. At submission the partition had no idle node (58 allocated, 25 draining, 3 down), so Stage 1.1 waits for resources. Local smoke test before the launch: Stage 1.1, 0.8M steps at ~4.4k FPS on 8 workers, bot evaluation and `final_policy.pt` written. Configs `tasks/dogfight_sf_scratch/configs/exp24_stage1_{1_straight,2_mixed,4_stage4}.yaml` = the Exp 21 chain configs (Stage 1.1 -> 1.2 -> 1.4, Stage 1.3 skipped, warm starts through each stage's `final_policy.pt`) with the changes below. Designed with the user on 2026-10-21 / 22. Run like Exp 21 (`slurm_stage.sh` per stage, `afterok` chain).

**Why (the data that led here):**
- E22@100 exploits the 45 deg opponent lock (`opp_lock_deg` 45, Exp 20-23). A shot only counts while the opponent's nose is more than 45 deg off us, so the policy turns every merge into a nose-on-nose pass where neither side can be shot. Human play from head-on starts with the lock on: 1 win in 36. With the lock off: 5 of 12, most rounds decided by 6-10 s jousts at the first merge.
- Against simple bots that can shoot (Eval X1 setup, the Exp 24 rules below), E22@100 loses often. Bot wins out of 200 paired episodes: 20% for `pure_pursuit` with AMLB's load law, 37.5% for the tuned `lead_pursuit` (E21: 23%, E22@200: 43%). Under its own training rules the same bots almost never kill it (1%), and the aggressive one forces 37% timeouts and 19% collisions.
- 200 ft at the step end is a large collision radius for an F-16 (32.7 ft wingspan, 49 ft length): 22.8% of E22@100's episodes against the Han tree ended in a collision under it, 74.6% wins with 50 ft vs 61.4% with 200 ft (Eval X1).
- Before Exp 24, no bot that can shoot us ever appeared in training: outside league mode `symmetric_wez` was off, so in Stages 1.1 / 1.2 the bots could only lose (crash, collision, timeout). In E21's evaluation against the six bots, 333 of 336 cells show 0 defeats.

**Changes (all three stages unless noted):**
1. **`opp_lock_deg: 5`** (was 45). A kill still does not count while the opponent's nose is within 5 deg of us, so the pure joust (both noses on each other) stays blocked; any other frontal shot counts. The WEZ reward ramp keeps its 10 deg width (5 -> 15). The lock is above the 3 deg kill cone, so a mutual kill is impossible (the same-step mutual-hold tie of `d740e74` only applies at lock <= 3 deg). The danger penalty (opponent ATA 30 -> 6 deg: 0 -> -4, below 6: down to -12) is unchanged; with 5 deg it now matches the real threat.
2. **`collision_radius_ft: 50`**, tested on the closest approach within each step (relative position linearly interpolated between the step ends), since one step covers ~107 ft at a 1600 ft/s closure. Was: < 200 ft at the step end.
3. **Proximity band and CPA warning shifted by -150 ft with the radius, widths kept:** band `proximity_inner_ft` / `proximity_outer_ft` 50 / 350 (was 200 / 500, -10 per step at the inner edge), CPA `cpa_full_ft` / `cpa_zero_ft` 50 / 650 (was 200 / 800), onset 5 s unchanged. A x1/4 scaling (band 50-125 ft) was rejected: thinner than one step's travel at the merge, so almost no warning before a collision. The band now ends below the 500 ft start of the kill range.
4. **`bot_wez: true`:** every bot has our kill rule (5 steps in the 3 deg cone, 500-3000 ft, the 5 deg lock), so a bot can win; a bot kill is our defeat (-300). The six old bots hold altitude and rarely point their nose within 3 deg, the pursuit bots attack.
5. **Two new bots** (`pursuit_bot.py`, `scripted_behaviors` in Stages 1.2 / 1.4; Stage 1.1 keeps only `straight`): AMLB's flight layer (maneuver-plane turn at the measured F-16 load limits, nose pointing for the shot, dive recovery, AMLB throttle) without its decision tree.
   - `pure_pursuit`: aims at the opponent's current position (AMLB's airspeed-oriented load factor, intercept-circle cap, pointing within 30 deg).
   - `lead_pursuit`: beyond 10,000 ft aims 1.5 s ahead of the opponent, inside it pure pursuit; max load factor, intercept-circle cap, pointing within 45 deg. Tuned for the most bot wins against E22@100 under these rules: 216 + 64 settings x 40 paired episodes, then the leaders x 200 episodes against E22@100, E21 and E22@200 (37.5 / 23.0 / 43.0% vs the untuned 19.5 / 16.5 / 23.5%). The switch range mattered most (3000 / 5000 / 8000 ft: 23 / 27 / 36% mean bot wins), then max g and, at long switch ranges, keeping the intercept cap; lead time, pointing angle and full throttle had no clear effect. The top settings at 40 episodes (48%) fell to ~35% at 200 (winner's curse).

**Stages:**

*Stage 1.1 (`exp24_stage1_1_straight`):* cold start against `straight`, which can now shoot (changes 1-4). Otherwise as Exp 21 Stage 1.1: distance reward on, `ent_coef` 0, mixed starts (random 55 / offensive 10 / neutral 15 / defensive 20%), 125M cap, early exit when 3 evaluations in a row (every 5M, 10 deterministic episodes per start) win 100% against `straight`. Expected to change little: the straight bot only kills an agent that flies in front of it.

*Stage 1.2 (`exp24_stage1_2_mixed`):* warm start from Stage 1.1, `reset_log_std` 0.5, the bot drawn per episode from **8** (the six + `pure_pursuit` + `lead_pursuit`), all of them able to kill (changes 1-5). Closing reward off. Early exit: 3 evaluations in a row at >= 96% pooled wins over the 8 bots (320 episodes per evaluation, was 240 over six), 100M cap. The first stage where the policy meets attackers: it has to learn to defend and to win head-on merges against an opponent that is pointing at it.

*Stage 1.4 (`exp24_stage1_4_stage4`):* warm start from Stage 1.2, league self-play with `symmetric_wez` (both sides kill under the 5 deg lock), `ent_coef` 0.003, `reset_log_std` 0.5, 100M steps, 5% of the episodes against a bot drawn from the 8 (they can kill, as in every league-scripted episode).

**Hypothesis:** without the 45 deg rule to hide behind, and with attackers in Stage 1.2, the chain learns a policy that wins head-on geometries instead of avoiding them:
- (a) the Exp 24 final beats E22@100 head to head under the Exp 24 rules (score > 0.5 over paired starts) and cuts the tuned `lead_pursuit` bot's wins from 37.5% (against E22@100) to below 15%;
- (b) it stays within ~5 points of E22@100 against the Han tree and AMLB under the Eval X1 protocols (v2 with 50 ft, `han_code`), so the head-on skill does not cost the general skill;
- (c) collisions (now < 50 ft) fall below E22@100's rate under the 50 ft rule, with no rise of the near misses below 200 ft (the proximity terms still apply from 350 / 650 ft);
- (d) head-on jousts do not take over: fewer than half of the kills in Stage 1.4 and in evaluation happen with the opponent's nose within 30 deg of us.

Disproved if the final does not beat E22@100 under these rules, if `lead_pursuit` still wins > 30%, if the Han / AMLB win rates drop by more than ~5 points, or if collisions or near misses rise above E22@100's.

**Risks:**
- (a) Stage 1.2's 96% gate over 8 bots of which two shoot back may be unreachable (E22@100 itself wins only 38.5% of 200 episodes against `lead_pursuit`, loses 37.5%, the rest timeouts); the stage would then run to its 100M cap. A lower gate or a per-bot gate is the fallback.
- (b) Bots that win early may push the policy to evasion and timeouts instead of fighting (watch `outcome/timeout` and the bot-kill share in Stage 1.2).
- (c) `lead_pursuit` was tuned against E22@100; it may be weaker against a policy with other habits.
- (d) The pursuit bots pull up to ~10 g (controller overshoot above the 9 g table limit) and get no g penalty, our policy does above 9 g. E22@100 spent 6.8% of its steps above 9 g against the aggressive bot.
- (e) Head-on kill share: not logged yet. Measuring (d) needs the opponent's nose angle at the kill in the episode summary (a small env change, design pending).

**Evaluation plan:**
- per stage, the early-exit bot evaluations (now including the pursuit bots and bot kills);
- the final against E22@100 head to head under the Exp 24 rules and under the lock off (`opp_lock_deg` 0);
- the tuned `lead_pursuit` and `pure_pursuit` (200 paired episodes, the sweep's protocol);
- the Eval X1 protocols (Han tree v2 + 50 ft and `han_code`, AMLB);
- the collision-geometry classification of Exp 21.

**Next (planned):** a team stage on top of the Exp 24 final, a 1v1 -> 3v3 curriculum (design pending; first `eval_team.py` and the team env's 50 ft swept collision and pursuit-bot support).

**Interim check (2026-10-22, Stage 1.4 snapshot @ 15.5M, offline, 60 paired episodes per opponent, Exp 24 rules, mixed starts; script in the session scratchpad):** kill geometry = the angle between the victim's nose and the line to the killer at the kill (< 30 deg = the victim was pointing at the killer, a head-on kill).

| Opponent | W / L / collision / other | our kills head-on (< 30 deg) | 30-90 deg | > 90 deg |
|---|---|---|---|---|
| E22@100 | 46 / 12 / 0 / 2 | 31% (14/46) | 48% | 22% |
| `lead_pursuit` | 27 / 7 / **22** / 4 | 11% (3/27) | 52% | 37% |
| `pure_pursuit` | 44 / 4 / **10** / 2 | 20% (9/44) | 30% | 50% |
| AMLB | 57 / 0 / 2 / 1 | 53% (30/57) | 18% | 30% |

- Head-on kills stay a minority except against AMLB (its evasion often points its nose at us): hypothesis (d) holds so far, AMLB aside.
- E22's 12 kills on us all came with our nose > 30 deg off it (shot from the side or behind, not in a joust). The pursuit bots' kills on us mostly came with our nose 5-10 deg off the bot: they hold the nose on us just outside our 5 deg lock.
- **Collisions against the pursuit bots: 37% of the episodes against `lead_pursuit`, 17% against `pure_pursuit`**, vs 0-2 in 40 against the same bots in Stage 1.2's evaluations. Stage 1.4's self-play (bots in 5% of the episodes) appears to forget collision avoidance against opponents that never give way. Threatens hypothesis (c); to be rechecked on later snapshots and the final.

**Second check (snapshot @ 40.4M, same protocol and paired starts as the 15.5M check):**

| Opponent | Snapshot | W | L | collision | timeout | our kills head-on (< 30 deg) |
|---|---|---|---|---|---|---|
| E22@100 | 15.5M | 46 | 12 | 0 | 1 | 31% |
| | 40.4M | 46 | 13 | 0 | 1 | 24% |
| `lead_pursuit` | 15.5M | 27 | 7 | 22 | 4 | 11% |
| | 40.4M | 23 | 8 | 17 | 12 | 21% |
| `pure_pursuit` | 15.5M | 44 | 4 | 10 | 2 | 20% |
| | 40.4M | 32 | 4 | 15 | 9 | 40% |
| AMLB | 15.5M | 57 | 0 | 2 | 1 | 53% |
| | 40.4M | 57 | 0 | 2 | 1 | 45% |

Against E22@100 and AMLB unchanged (12 of E22's 13 kills on us with our nose > 90 deg off it: shot from behind, normal BFM). Against the pursuit bots no recovery of the collisions (17 / 15 of 60) and more timeouts (2-4 -> 9-12), fewer wins against `pure_pursuit` (44 -> 32). All 8 `lead_pursuit` kills on us with our nose 0-10 deg off it (the bot holding its nose on us just outside our 5 deg lock).

**Passivity drift in Stage 1.4 (training curves, per-episode means per 5M window, 0 / 10 / 20 / 30 / 40M).** Correction (found 2026-10-22 while building Exp 24.1): the training metrics had no collision bucket, so `outcome/truncation` ("timeouts") below includes the collisions (fixed in `episode_metrics.py` from Exp 24.1 on). The real timeout share is `outcome/truncation` minus the collision share (-`collision_penalty` / 300): at 40M about 16.3 - 8.6 = ~7.7%, so the passivity is milder than first read and the collisions are the larger problem; the external checks (`classify`) always counted them apart.
- timeouts 1.1 / 8.0 / 10.4 / 13.7 / 16.3% (defensive starts 0.9 / 20 / 26 / 26 / 31%); pool win rate 0.50 / 0.74 / 0.77 / 0.70 / 0.68; mean distance 13.9k / 14.6k / 15.1k / 15.0k / 15.3k ft;
- `collision_penalty` -1.7 / -10.6 / -13.9 / -21.2 / -25.7 (about 0.6% -> 8.6% of the self-play episodes end in a collision), `proximity_penalty` -39 / -61 / -65 / -85 / -81;
- `danger_penalty` -66 / -64 / -69 / -112 / -94, `offensive_reward` +8 / +25 / +10 / -42 / -43; `time_penalty` -11 / -14 / -15 / -16 / -15 (it is -0.025 per step, at most ~-67 per 180 s episode).

Likely causes (analysis, not tested):
1. Against an equal copy of itself, engaging is worth about 0 (+300 / -300 at even odds) minus a collision risk that costs both sides -300, while a timeout costs ~-15: not committing is the rational answer (the distance and the timeouts grow together).
2. Under the 5 deg lock a frontal shot is a collision course: the 5-step hold in 500-3000 ft at ~1600 ft/s closure covers ~530 ft, so a failed shot ends close and pointed at the opponent; the 50 ft rule and the band shifted to 350 ft let the policy commit to such passes, and the failed ones become collisions.
3. `danger_penalty` applies whenever the opponent's nose is within 30 deg, regardless of whether it can kill; in self-play the opponent points at us often (the penalty grew to -112) and staying away is the cheapest way to avoid it (`offensive_reward` turned negative).
4. Nothing in the league punishes waiting: the pool fills with cautious copies, and the bots that cannot be waited out (the pursuit bots) are 2/8 of 5% = 1.25% of the episodes.

**Planned for the next run (decided by the user, 2026-10-22; not implemented yet):** the bot mix inside bot episodes becomes **1/3 `lead_pursuit`, 1/3 `pure_pursuit`, 1/3 the six old bots** (1/18 each), instead of uniform over the 8 (1/8 each). Needs weighted bot sampling (a config key for per-bot weights; today `scripted_behaviors` draws uniformly). And the bot share of Stage 1.4's league episodes (`scripted_prob`) goes from 5% to **10%** (decided by the user, 2026-10-22). `scripted_prob` is only an env constructor argument today (default 0.05; the noise config can override it), not an experiment-config key, so it needs one, plus the weighted bot sampling above. **And a timeout penalty** (decided by the user, 2026-10-22): a fixed penalty for the learner when the episode is truncated (180 s timeout), so passivity is no longer nearly free (today only `time_penalty`, ~-15 per episode). Value to be decided in the design, -50 to -100 was suggested (a timeout counted as a mutual loss is the alternative). The bot change targets the collisions and the bot skill, the timeout penalty the passivity; tested together in the next run.

### Exp 24.1: a timeout costs as much as a defeat, collisions -400, two thirds of the bot episodes against the pursuit bots, Stage 1.2 gate per bot, v2 chain from scratch

**Status:** submitted 2026-10-22 on UHEM `a100q` (64 cores, billed 2x; no idle `cpu2dq` node): worktree `~/fighter-rl-exp24_1` @ `a35a9a0`, jobs 544357 (Stage 1.1) -> 544358 (Stage 1.2, `afterok`) -> 544359 (Stage 1.4, `afterok`), `slurm_stage.sh` with `NUM_WORKERS=64`, 5 / 5 / 6 h limits. Designed with the user the same day, after Exp 24's Stage 1.4 checks. Configs `tasks/dogfight_sf_scratch/configs/exp24_1_stage1_{1_straight,2_mixed,4_stage4}.yaml` = the Exp 24 configs with the changes below; chain 1.1 -> 1.2 -> 1.4 from scratch. Local smoke test (Stage 1.1, 0.8M steps): training, bot evaluation and `final_policy.pt` fine.

**Why:** in Exp 24's Stage 1.4 self-play the policy lost what Stage 1.2 had learned against the attacking bots (snapshots 15.5 / 40.4 / 50.3M against `pure_pursuit`: 44 / 32 / 20 wins of 60; collisions ~35% against both pursuit bots), self-play collisions rose from ~0.6% to ~9%, and real timeouts to ~8% (more from defensive starts). Causes (Exp 24, "Passivity drift"): against an equal copy of itself engaging is worth ~0 minus a shared collision risk while a timeout cost only ~-15; nothing in the league punishes waiting (the pursuit bots were 2/8 of 5% = 1.25% of the episodes).

**Changes (all stages unless noted):**
1. **`time_penalty` weight 1.0 -> 2.962963:** -0.0741 per step, -200 over a full 180 s episode (2700 steps); also charged in won episodes (a 600-step win: -44 instead of -15), so faster kills pay.
2. **New `truncation_penalty`: -100** when the episode ends by time (not when it ends in that step anyway). With 1, a timeout costs -300 = a defeat. New reward component, weight 0 by default: configs that omit it keep their reward exactly (`OPTIONAL_REWARD_WEIGHTS`).
3. **`collision_penalty` weight 3.0 -> 4.0 (-400):** with a timeout now as bad as a defeat, a collision at -300 would have cost nothing extra to a policy about to time out; -400 keeps it the worst outcome.
4. **Bot draws (Stages 1.2 / 1.4, new key `scripted_weights`):** 1/3 `lead_pursuit`, 1/3 `pure_pursuit`, 1/3 the six old bots (1/18 each); was uniform 1/8.
5. **Stage 1.4 bot share (new key `scripted_prob`): 15%** of the league episodes (was the env default 5%).
6. **Stage 1.2 early exit (new key `min_bot_win_rate`):** every bot >= 90% over its 40 episodes (10 per start set), 3 evaluations in a row (was pooled >= 96%, which Exp 24 met with `lead_pursuit` at 85-90%).
7. **Training metrics:** collisions get their own `outcome/collision` bucket instead of counting as `truncation` (a logging fix, the reward is unaffected).
Rules, observation, network and hyperparameters as Exp 24 (5 deg lock, 50 ft swept collision, shifted proximity / CPA, `bot_wez`).

**Hypothesis:** pricing passivity like a defeat and keeping the attacking bots in a sizeable share of the training removes the two drifts Exp 24's Stage 1.4 showed:
- (a) Stage 1.4's real timeouts stay below 5% (Exp 24: ~8% at 40M) without a rise in collisions;
- (b) Stage 1.4 keeps the bot skill: against the tuned `lead_pursuit` and `pure_pursuit` (the 60-episode check of Exp 24) at 50M and 100M at least 70% wins and fewer than 10% collisions (Exp 24 at 50.3M: 28-33% wins, ~35% collisions);
- (c) self-play collisions stay below Exp 24's (~9% at 40-50M);
- (d) against E22@100 and AMLB at least Exp 24's level (45-46 / 51-57 of 60), and head-on kills stay a minority.
Disproved if Stage 1.4 still loses the pursuit bots (< 50% wins at 100M), if collisions do not fall, or if the time pressure produces reckless play (more defeats and crashes than Exp 24 against E22@100).

**Risks:** (a) the stronger time penalty also charges Stage 1.1 / 1.2, so the chain is not a single-variable change against Exp 24 (accepted: six changes tested together, as decided); (b) a -300 timeout may push to early, risky commits (watch defeats and crashes); (c) the per-bot 90% gate may be slow to reach against the pursuit bots (the stage would run to its 100M cap).

### Exp 24.2: Exp 24.1 with a 200 ft collision radius in training (evaluated at 50 ft), Exp 21's proximity band and CPA warning, v2 chain from scratch

**Status:** submitted 2026-10-22 15:47 on UHEM `a100q` (every partition fully allocated; Slurm's estimated start 18:22, `cpu2dq` 19:57): worktree `~/fighter-rl-exp24_2` @ `0542df4` (moved from `9a6b985` before the jobs started, for the 50 ft evaluations), jobs 544687 (Stage 1.1) -> 544688 (Stage 1.2, `afterok`) -> 544689 (Stage 1.4, `afterok`), `NUM_WORKERS=64`, 5 / 5 / 6 h limits. Decided by the user the same day. Configs `tasks/dogfight_sf_scratch/configs/exp24_2_stage1_{1_straight,2_mixed,4_stage4}.yaml` = the Exp 24.1 configs with the collision distances below; chain 1.1 -> 1.2 -> 1.4 from scratch.

**Why:** Exp 24 and 24.1 trained with the 50 ft collision radius they are evaluated at, and the collisions kept coming back (24.1 Stage 1.4: 1% -> 5% in training, 17-18 of 80 episodes against the pursuit bots in the final bot evaluation). The earlier models trained at 200 ft (E21, E22) collided far less once evaluated at 50 ft (Eval X1: the same E22@100 went from 61.4% to 74.6% wins against the Han tree when the radius dropped from 200 to 50 ft). The user's idea: bring back that safety margin, a large radius in training and the realistic one in evaluation. A steep soft bubble at 50 ft (option B) was considered and rejected: a hand-tuned number that either changes nothing or pushes the policy away from the merge.

**Changes (all stages, against Exp 24.1):**
1. **`collision_radius_ft: 200`** in training: a pass closer than 200 ft at the closest approach within the step (swept, stricter than Exp 21's step-end check) is a collision, -400, episode over. The kill range still starts at 500 ft, so no shot is lost.
2. **Proximity band 500 -> 200 ft and CPA warning 800 / 200 ft**, Exp 21's values (Exp 24 / 24.1: 350 -> 50 and 650 / 50).
Everything else as Exp 24.1 (5 deg lock, `bot_wez`, timeout = defeat, collision -400, bot mix 1/3 / 1/3 / 1/3, Stage 1.2 gate every bot >= 90%, Stage 1.4 bot share 15%). Every evaluation runs at 50 ft (new config key `eval_collision_radius_ft: 50`, decided by the user): the early-exit gates, the final bot evaluation, `eval_han` and `watch.py`; only the training env uses 200 ft.

**Hypothesis:** a 150 ft safety margin learnt in training removes the collisions at the 50 ft evaluation radius without costing kills:
- (a) at 50 ft, collisions against the pursuit bots in the final stay below 5% (24.1 final: 17-18 of 80 in its own 50 ft bot evaluation, ~22%), and self-play collisions in training (at 200 ft) stay below Exp 24.1's at 50 ft (~5%);
- (b) wins against the pursuit bots and E22@100 at 50 ft at least Exp 24.1's;
- (c) the timeout share does not rise above Exp 24.1's (the larger bubble must not push the policy away from the fight).
Disproved if collisions at 50 ft do not fall clearly, or if the margin makes the policy avoid the merge (more timeouts, fewer kills).

**Risks:** (a) the 200 ft rule in training may slow Stages 1.1 / 1.2 (Exp 21's Stage 1.1 needed 30M under the 200 ft step-end rule; the gates themselves run at 50 ft); (b) a 200 ft swept radius may also count some close tail passes that were fine before; (c) the same self-play drift as Exp 24.1 after ~50M (not addressed here; PFSP is the planned next step).

### Exp 24.3: presented-area kill rule (`kill_rule: area`), no opponent lock, v2 chain from scratch

**Status:** designed with the user 2026-10-25; launch on UHEM pending (see below once submitted). Configs `tasks/dogfight_sf_scratch/configs/exp24_3_stage1_{1_straight,2_mixed,4_stage4}.yaml` = the Exp 24.2 configs with two changes; chain 1.1 -> 1.2 -> 1.4 from scratch. Local smoke test (Stage 1.1, 1.3M steps, 8 workers, ~4.2k FPS): training, bot evaluation, `final_policy.pt` and the new `outcome/mutual_kill` metric fine.

**Why (the data, Eval X2 2026-10-25):** under Exp 24's 5 deg lock E24.2 beats E22@100 head to head (268 vs 110 of 400 per side, 800 paired episodes at 50 ft, no collisions), but by winning the merge: in neutral starts 79% of its kills come before the first closest approach (median 7.5 s, 2500 ft, closure 1560 ft/s) and 42-44% with the victim's nose 5-30 deg on it (neutral / random starts); 56-74% of its kills there would be blocked by a 45 deg lock. E22@100 kills in turning fights (median 56 s, 14% at the first pass). Against opponents that do not yield, E24.2 collides (9% vs the Han tree, 12.5% vs the pursuit bots; E22@100 ~0-1%), and in human play the merge is a nose-holding duel. A lock angle is a hand-picked threshold either way (45 deg: "pointing = shield", E22's 20% losses to the Han tree once the lock is 5 deg; 5 deg: joust kills). The user's idea: what really makes a head-on gun shot hard is the small area the target shows nose-on (presented / vulnerable area, Ball, *The Fundamentals of Aircraft Combat Survivability*, AIAA).

**Presented area** (`presented_area.py`, table `f16_presented_area.npz`): the silhouette area of `static/f16.glb` (gear-down meshes left out) rasterised on a 5 deg grid of body-axis directions, read with bilinear interpolation. Nose / tail on 5.0 m^2, side 25.4, top / bottom 50.7 (a box model overestimates it by up to 60%). In the 749 kills of the E24.2 / E22@100 head-to-head the victim showed a median 9.5-13 m^2 in head-on kills (nose < 30 deg), 36-48 in 30-90 deg, ~49 from behind (a turning target shows its planform to a pursuer in its plane).

**Changes (all stages, against Exp 24.2):**
1. **`kill_rule: area`**: the leaky kill counter (+1 in the cone, -1 outside, kill at 5, unchanged since Exp 19) now adds the target's presented area along our line of sight over the planform area (50.7 m^2) per step in the cone: a planform target dies in 5 steps, a side-on one in 10, a typical head-on one (~13 m^2) in ~20, nose / tail on in ~50; -1 per step outside. The same rule for every opponent that shoots (bots with `bot_wez`, league snapshots, Han / AMLB in evaluation).
2. **`opp_lock_deg: 0`**: no opponent lock. A same-step mutual kill is a tie with reward 0 (the existing code; decided by the user, a trade is not priced as a defeat).
3. **Shaping:** the WEZ reward x the target's presented-area fraction (no lock ramp any more), the danger penalty x our own presented-area fraction (the area we show to the opponent pointing at us).
Everything else as Exp 24.2 (200 ft swept collision in training, 50 ft in every evaluation, Exp 21's proximity band / CPA warning, `bot_wez`, timeout = defeat, collision -400, bot mix 1/3 / 1/3 / 1/3, Stage 1.2 gate every bot >= 90%, Stage 1.4 bot share 15%). Offline check on the 749 recorded kills (fixed trajectories, so only indicative): rear kills need a median 0.1 more steps under the new counter, 30-90 deg kills 1.2 (p90 6.2), head-on kills 14.3 (p90 22.8); a 3000 -> 500 ft head-on pass at 1560 ft/s lasts ~24 steps, so a head-on kill stays possible with a perfect hold from 3000 ft but no longer at the median merge.

**Hypothesis:** pricing a shot by the area the target shows (instead of a lock angle) moves the kills from the merge to the turning fight without a lock artefact:
- (a) head-on kills (victim nose < 30 deg) fall to < 10% of the final's kills in the paired head-to-heads against E24.2 and E22@100 (kill-geometry protocol of Eval X2; E24.2 today: 27% of all its kills, 42-44% in neutral / random starts), and the median neutral-start kill comes after the first merge;
- (b) collisions at 50 ft fall below E24.2's against the opponents that do not yield: < 5% against the Han tree (E24.2 9%) and the pursuit bots (E24.2 12.5%);
- (c) same-step mutual kills stay rare: `outcome/mutual_kill` < 2% of the Stage 1.4 training episodes;
- (d) the final beats E24.2 and E22@100 head to head under the area rule (> 50% of the decided neutral / random episodes) and keeps E24.2's level against the Han tree and AMLB under the area rule (v2 + 50 ft protocol).
Disproved if head-on kills stay above ~20%, if collisions do not fall, if mutual kills exceed ~5% (the tie at 0 makes trades cheaper than a timeout at -300), or if the policy turns passive (timeouts above Exp 24.2's).

**Risks:** (a) a straight, non-manoeuvring target seen from dead astern shows only its tail (5.0 m^2): 50 steps (3.3 s) of tracking inside 3 deg, 23 steps from 10 deg above, 13 from 20 deg, 10 from 30 deg; Stage 1.1 against `straight` (100% gate) may be much slower, and the policy may learn high / low offset attacks rather than a dead-six shot (in reality a dead-six gun shot on a non-manoeuvring target is easy because of the long tracking time, which the counter rewards only up to its -1 leak); (b) the tie at 0 makes a head-on trade cheaper than a timeout (-300) or a defeat: watch `outcome/mutual_kill`; (c) a side-on shot now takes 10 steps instead of 5, so kills in general get slower and timeouts may rise (time pressure of Exp 24.1 kept); (d) the area fraction is a new input to the shaping only, not to the observation (the policy has to infer it from the attitudes and the relative geometry already observed).

**Evaluation plan:** the Eval X2 set under both rule sets: the X1 / X2 protocols with the old configs (Han v2 / v2 + 50 ft / v1 / han_code, AMLB v2 + 50 ft / han_code, the 8 bots at 50 ft) and the same with `exp24_3_stage1_4_stage4` (area rule); paired head-to-heads against E24.2 and E22@100 under the area rule with the kill-geometry and presented-area log of Eval X2 (scratch `kill_geom2.py`, to be moved into the repo); `outcome/mutual_kill`, timeouts and collisions over Stage 1.4.

**Runs (2026-10-25):** UHEM `a100q` (64 cores; `mi210q` node a087 has no libGL, Sample Factory's cv2 import fails there), worktree `~/fighter-rl-exp24_3` @ `604c287`, jobs 547288 (Stage 1.1) -> 547290 (Stage 1.2) -> 547291 (Stage 1.4), `slurm_stage.sh` with `-n 64`, `NUM_WORKERS=64`. Stage 1.1 met its gate at 30.4M (23 min; Exp 24.2: 20.4M), Stage 1.2 at 16.0M (13 min; Exp 24.2: 30.4M), Stage 1.4 ran 100M in 1 h 26 min.

**Stage 1.1 kill geometry (10.5M snapshot vs `straight`, 200 paired episodes, all won):** 94% from dead astern at the bot's own altitude (median elevation -0.2 deg), the bot showing a median 7.0 m^2, tracked for a median 37 steps (p90 46) at ~2100 ft; offsets above / below were small. Risk (a) did not slow the stage much: the policy learnt the long dead-six track rather than offset attacks.

**Stage 1.4 training (stochastic, 10M windows) vs Exp 24.2:** collisions 1.5-3.0% (Exp 24.2 6.4-9.8%), crashes down to ~1%, `outcome/mutual_kill` 0 throughout; timeouts grew 5.9% (25M) -> 15.6% (45M) -> 19.4% (75M) (Exp 24.2 3.1 -> 5.0 -> 10.1%), almost all from defensive starts (truncation there 50% at 75M, win 0.10); mean distance ~3000 ft shorter, WEZ reward ~35% higher. Entropy fell 2.89 -> 2.25 (50M) then recovered; aileron / elevator std 0.31 / 0.26 at 50M (Exp 24.2 final 0.33 / 0.27), the difference to Exp 24.2's entropy is throttle / rudder std (0.6 vs 0.9): no exploration collapse.

**Checkpoint selection (Eval X3, `eval_results/x3/x3_ckpt_select_20261025.json`):** every Stage 1.4 snapshot + the final, area rule, 25 paired episodes per (opponent, start) against E24.2, E22@100 and the two pursuit bots. Best: **50M** (equal-start win 59%, loss 27%, timeout 10%; pursuit bots 184 / 0 defeats / 0 collisions / 14 timeouts of 200); after ~55M the timeouts rise (final: equal-start win 27%, timeouts 29%, pursuit-bot timeouts 37). The final is among the worst checkpoints. No checkpoint beats E24.2 from neutral starts (best 7-15 of 25 per side).

**Eval X3 / X3b** (`eval_results/x3/`, same seeds as Eval X2; win / loss incl. crash / collision / timeout %):

| Protocol | E22@100 | E24.2 | E24.3 final | **E24.3@50M** |
|---|---|---|---|---|
| Han tree, area rule | 77.1 / 2.5 / 1.0 / 19.4 | 56.8 / 5.6 / 14.5 / 23.1 | 67.8 / 0.5 / 0.0 / 31.8 | **79.5 / 0.0 / 2.0 / 18.5** |
| AMLB, area rule | 98.0 / 0.5 / 0.2 / 1.2 | 94.2 / 4.8 / 0.5 / 0.5 | 94.0 / 0 / 0 / 6.0 | **98.2 / 0 / 0 / 1.8** |
| pursuit bots, area rule (of 200: W / L / C / T) | 155 / 5 / 3 / 37 | 150 / 2 / 29 / 19 | 161 / 0 / 2 / 37 | **184 / 2 / 0 / 14** |
| six old bots, area rule (of 600) | 548 W, 50 coll | 573 W, 25 coll | 600 W | 599 W, 1 coll |
| Han tree, 5 deg lock (Exp 24 rules) | 66.4 / 20.0 / 1.0 / 12.6 | 69.6 / 15.0 / 9.0 / 6.4 | 53.8 / 24.5 / 0.0 / 21.8 | **71.0 / 15.5 / 1.0 / 12.5** |
| Han tree, v2 + 50 ft (45 deg lock) | **74.6** / 1.5 / 1.0 / 22.9 | 50.4 / 6.0 / 14.5 / 29.1 | 51.6 / 2.0 / 4.5 / 41.9 | 68.8 / 4.5 / 5.0 / 21.8 |
| Han tree, han_code (Han W / L) | **92.8 / 5.0** | - | 83.8 / 6.6 | 89.3 / 6.1 |
| AMLB, v2 + 50 ft | 96.0 | 91.8 | 88.0 | **97.5** |
| pursuit bots, 5 deg lock (of 200) | 129 / 41 / 0 / 30 | 130 / 30 / 25 / 15 | 124 / 46 / 1 / 29 | **132** / 54 / 0 / 14 |

Head to head under the area rule (800 paired episodes per pair, wins): E24.3@50M - E22@100 **487-242** (neutral 130-32, random 160-16); E24.3@50M - E24.2 **354-315** (neutral 60-87, random 107-31); E24.3 final - E22@100 362-247; E24.3 final - E24.2 283-357 (neutral 19-134); E24.2 - E22@100 397-266. No same-step mutual kill in any pairing.

**Kill geometry (E24.3 final vs E24.2, area rule, 400 episodes):** E24.3's own kills are almost never head-on (5 of 139 with the victim's nose < 30 deg). From neutral starts E24.2 wins at the merge (66 kills, 98% before the first pass, median 8 s): E24.3 turns its nose ~48 deg off before the merge (what its self-play opponents also did), shows E24.2 ~19 m^2 and dies in ~14 steps to a policy that keeps its nose on; a self-play blind spot against an opponent that does not yield.

**Human play (`play.py`, neutral starts, area rule):** against E24.2 under the 5 deg lock the user won 4 of 10 (3 collisions, all at the first merge); against Exp 24.3 snapshots 0 of 28 (10.5M: 0-10, 4 of them lead-turn kills at 7-8 s; 45M: 0-8, all after the first pass, 18-144 s; final: 0-4 + 1 timeout, incl. a 45-step dead-six track). Never a head-on kill; the shooter was mostly above the user's canopy and ahead of the wing line, the user showing 16-51 m^2.

**Verdict:** partly confirmed. (a) holds: head-on kills ~4% of E24.3's kills, and the user's / the bots' head-on deaths are gone. (b) holds: collisions against non-yielding opponents 0-2% (Exp 24.2 9-14.5%). (c) holds: no same-step mutual kill in training or evaluation. (d) holds for the 50M snapshot (beats E24.2 and E22@100 head to head under the area rule, at or above them against the Han tree and AMLB) but not for the final, and the timeout condition fails in Stage 1.4 (passivity drift from ~55M, defensive starts). Best checkpoint: Stage 1.4 @50M (`eval_pool/targets/e24_3_s14_50M.pt`), the start of Exp 25.

### Traj 1: waypoint-following PPO (`trajs/configs/follow_v1.yaml`), first step of the trajectory + alpha idea

**Status:** designed with the user 2026-10-25; 10M steps. Started locally (8 Sample Factory workers, ~2.6k FPS in the smoke test); the first local launch died at ~1M steps on a Dubins NaN (turn radius with n_max <= 1.25 g near the stall, fixed: a 1.05 g floor and degenerate draws redrawn), the relaunch was stopped by the user for lack of memory: moved to UHEM, worktree `~/fighter-rl-traj1` @ `4f375f3`, job 547401 on `a100q` (`trajs/slurm_follow.sh`, 64 workers, ~13.5k FPS), **finished 2026-10-25 04:28 after 13 min, 10.49M steps; results below.** Run dir copied to the local `trajs/train_dir/follow_v1/`. Code in `trajs/` (`spline_gen.py`, `follow_env.py`, `train_follow.py`); runs in `trajs/train_dir/`.

**Why:** in the trajectory + alpha idea a meta policy plans trajectories and the low-level RL policy follows the given spline with a given alpha. Before any meta policy, the low-level has to be able to follow a spline at all. The representation study (`trajs/README.md`) left Dubins and maneuver-plane primitives as the candidates (every output flyable by construction); a rule-based follower on AMLB's flight layer (`trajs/fly.py --rule random`) flies their random plans with a mean cross-track error of ~60-510 ft depending on the episode.

**Setup:**
- Model and PPO recipe = Exp 24.3's (pi [256,128,64], vf [256,256,128], ReLU, 4-dim action, n_steps 1024 x 256 envs, batch 16384, 5 epochs, lr 3e-4, gamma 0.99, ent_coef 0 as Stage 1.1, raw-action overshoot penalty 0.1), from scratch.
- Observation = Exp 24.3's v3 observation (308) + alpha (fixed at 1 in this run, the slot only) + the next 3 waypoints (each: position relative to us in body axes / 5000 ft, and the path direction there in body axes) = 327. Waypoints 1 s of flight apart along the plan.
- Plans: every 5 s a new random flyable plan (Dubins or primitives, 50/50) from the aircraft's current state (as the meta policy will plan), inside 6,000-35,000 ft and ending within 60,000 ft of the opponent.
- Reward only `exp(-(d / 500 ft)^2) * max(0, cos theta)` per step (d cross-track distance, theta velocity vs path direction), in [0, 1]. The dogfight rewards are all off; the straight dummy opponent only keeps the target block of the observation real (never shoots, no WEZ win, 1 ft collision radius). Episodes end on a crash, out of bounds or at 180 s.
- Reference: zero actions score 0.42 per step (the plan restarts on the aircraft every 5 s); the smoke test's random initial policy ~0.50-0.53 per step, ~80% crashes.

**Hypothesis:** the 327-dim observation carries enough of the plan for PPO to learn to follow it within 10M steps:
- (a) `metrics/follow_reward_per_step` above 0.85 at the end (zero actions 0.42);
- (b) `metrics/cross_track_mean_ft` below 200 ft (better than the rule-based follower's ~60-510 ft on its own, longer plans; indicative only);
- (c) `outcome/crash` below 5% of the episodes.
Disproved if the reward per step stays below ~0.6 or the crash share stays high (the policy then learns to survive, not to follow), or if it only learns to fly straight (the zero-action level).

**Risks:** (a) the plan restarting on the aircraft every 5 s caps the cost of drifting; (b) no altitude / survival term: crashing only loses the future follow reward; (c) 10M steps may be short (Stage 1.1 needed ~15-30M for the dogfight task).

**Results (training metrics, stochastic policy, per episode):**

| | 0M | 2.4M | 5.0M | 7.3M | 9.7M |
|---|---|---|---|---|---|
| follow reward per step | 0.50 | 0.75 | 0.85 | 0.884 | 0.886 |
| cross-track mean (ft) | 579 | 246 | 155 | 128 | 127 |
| cross-track max (ft) | 2376 | 1623 | 1115 | 916 | 823 |
| crash | 100% | 2% | 0% | 0% | 0% |
| episode length (steps) | 639 | 2667 | 2700 | 2700 | 2700 |

The first ~2.5M steps learn to stay airborne, 2.5-7M the following; flat after ~7M (0.884 -> 0.886). Healthy optimisation: KL mean 0.004 / max 0.03, clip fraction 5%, value loss 0.014, action std 0.99 -> 0.79 (`ent_coef` 0, no collapse). The action means leave [-1, 1] (min -1.63, max 1.15): the raw-action overshoot penalty is ~-45 per episode at the end (-89 at 2.4M), the policy saturates some channel.

Deterministic `final_policy.pt` (`trajs/watch_follow.py`, 5 episodes, seeds 0-4): every episode the full 180 s, reward per step 0.90-0.94, cross-track mean 82-116 ft, max 442-716 ft.

**Verdict:** (a), (b), (c) confirmed: 0.886 > 0.85, 127 ft < 200 ft, 0% crashes. Caveat: the plan restarts on the aircraft every 5 s, so drift accumulates for at most 5 s; how well it follows a long plan is not measured here.

### Traj 1.1: time-parameterised plans (`trajs/configs/follow_v2.yaml`)

**Status:** designed with the user 2026-10-25 after watching Traj 1; submitted the same day on UHEM `a100q`: worktree `~/fighter-rl-traj1_1` @ `77c7108`, job 547417 (`trajs/slurm_follow.sh`, CONFIG=follow_v2, 64 workers), **finished 2026-10-25 after ~13 min, 10.49M steps; results below.** Run dir copied to the local `trajs/train_dir/follow_v2/`.

**Why:** Traj 1's policy follows the path geometrically but flies slowly: deterministic, 3 episodes, mean 195-218 KCAS from a 364-392 KCAS start, minimum 102-114 KCAS (near the stall), throttle mean -0.24 to -0.39, 3,000 ft lost. The plans were built at the aircraft's current speed and the reward was purely geometric (cross-track), so a slower aircraft got shorter, tighter, easier plans and lagging behind cost nothing.

**Changes (against Traj 1):**
1. Every plan has a plan speed V_plan = our speed x U(0.9, 1.1), clipped to 550-950 ft/s TAS (550 ft/s ~ 260 KCAS at 15,000 ft); the path is built at V_plan. The reference point t s into the plan is V_plan * t along the path.
2. The 3 waypoints are the reference points 1, 2, 3 s ahead in time (same 6 numbers each, observation still 327).
3. Reward `exp(-(d / 500 ft)^2) * max(0, cos theta)` with d = the distance to the reference point at this time (lagging costs like straying).
4. New metrics: `metrics/track_error_*` (to the reference), `metrics/kcas_mean`, `metrics/plan_speed_fps_mean`, `metrics/speed_over_plan_speed`; `metrics/cross_track_mean_ft` kept as a diagnostic.

Reference points under the new reward: zero actions 0.47 per step (dive and crash); Traj 1's final policy 0.49-0.60 per step, tracking error 362-465 ft (cross-track still 85-106 ft), speed / plan speed 0.70-0.77, ~200 KCAS.

**Hypothesis:** with the time-indexed reference the policy holds the plan speed instead of slowing down, at a following quality close to Traj 1's:
- (a) `metrics/speed_over_plan_speed` within 0.95-1.05 at the end and `metrics/kcas_mean` no lower than ~10% under the episode's start speed (Traj 1 final: 0.70-0.77, ~200 KCAS);
- (b) `metrics/follow_reward_per_step` above 0.80 and `metrics/track_error_mean_ft` below 250 ft (harder than Traj 1's cross-track: the along-track lag counts too);
- (c) crashes below 5%.
Disproved if the speed ratio stays well below 1 (the policy still trades lag for easy geometry) or the reward stays near Traj 1's policy's 0.5-0.6.

**Risks:** (a) speed changes are slow for a jet (a 10% plan speed jump at ~750 ft/s is ~75 ft/s, several seconds of afterburner), so part of the along-track error is not removable within a 5 s plan; (b) climbing plans at a fixed plan speed need energy the aircraft may not have (load_ratio checks the turn load only, not the climb power); (c) the 550 ft/s floor may be above what the aircraft can hold at low speed starts.

**Results (training metrics, stochastic policy, per episode):**

| | 0M | 2.1M | 4.5M | 6.6M | 8.7M | 10.2M |
|---|---|---|---|---|---|---|
| follow reward per step | 0.47 | 0.63 | 0.71 | 0.77 | 0.80 | 0.814 |
| tracking error mean (ft) | 652 | 371 | 277 | 227 | 199 | 192 |
| cross-track mean (ft) | 597 | 310 | 207 | 172 | 158 | 150 |
| speed / plan speed | 1.04 | 0.98 | 0.95 | 0.95 | 0.97 | 0.965 |
| KCAS mean | 477 | 341 | 277 | 272 | 279 | 271 |
| plan speed mean (ft/s) | 880 | 683 | 602 | 589 | 587 | 581 |
| crash | 100% | 6% | 0% | 0% | 0% | 1% |

Deterministic `final_policy.pt` (5 episodes, seeds 0-4): every episode the full 180 s, reward per step 0.83-0.90, tracking error mean 128-184 ft (max 695-1241), cross-track 90-149 ft, speed / plan speed 0.96-0.99, mean 238-264 KCAS. Raw-action overshoot penalty ~-50 per episode at the end (Traj 1: -45).

**Verdict:** (b) and (c) confirmed (0.814 > 0.80, 192 ft < 250 ft, 1% crashes). (a) half: within a plan the policy now keeps the plan speed (0.965, Traj 1's policy 0.70-0.77 under this reward), but it still slows down across plans: since V_plan is derived from our own speed, every slower plan makes the next one slower, and the mean plan speed sits on the 550 ft/s floor (581 ft/s, ~270 KCAS against ~390 KCAS starts). The floor stops Traj 1's near-stall flight (~200 KCAS, minimum ~105); the incentive to choose slow plans is still there. Next: draw V_plan independently of our speed (the meta policy will choose it), limited to what the aircraft can reach within a plan.

### Traj 1.2: plan speed independent of ours, faster (`trajs/configs/follow_v3.yaml`)

**Status:** designed with the user 2026-10-25 ("let's raise the speed"); submitted the same day on UHEM `a100q`: worktree `~/fighter-rl-traj1_2` @ `fadcd8e`, job 547461 (`trajs/slurm_follow.sh`, CONFIG=follow_v3, 64 workers), **finished 2026-10-25 after ~13 min, 10.49M steps; results below.** Run dir copied to the local `trajs/train_dir/follow_v3/`.

**Why:** Traj 1.1's policy keeps the plan speed within a plan but slows down across plans: V_plan followed its own speed, so the mean plan speed sat on the 550 ft/s floor (~270 KCAS). A first version of this change (V_plan independent, but the reference restarting at our speed every plan) still let Traj 1.1's policy score 0.88-0.90 per step at ~250 KCAS: with a 16 ft/s^2 ramp from our own speed the lag over a 5 s plan is at most ~200 ft. Hence the carried-over reference speed below.

**Changes (against Traj 1.1):**
1. V_plan ~ U(700, 1000) ft/s TAS (~340-490 KCAS at 15,000 ft; F-16 corner speed ~330 KCAS), drawn independently of our speed (the meta policy will choose it).
2. The reference speed is a commanded speed carried over from plan to plan (the previous reference's speed at the replan; our speed only at the episode start) and moves towards V_plan at 16 ft/s^2 (~0.5 g) at most. Each plan still starts on the aircraft (position).
3. The path is built at the largest of our speed, the reference's start speed and V_plan.
4. `metrics/speed_over_ref_speed` (our speed / the reference's at that moment) replaces `metrics/speed_over_plan_speed`.

Reference points under the new rules: zero actions 0.42 per step (crash); Traj 1.1's final policy 0.31-0.33 per step, tracking error 703-785 ft, speed / reference speed 0.65-0.69 at ~250-270 KCAS.

**Hypothesis:** with a commanded speed it cannot influence, the policy flies at the dogfight speeds the plans ask for:
- (a) `metrics/kcas_mean` at least 330 and `metrics/speed_over_ref_speed` within 0.95-1.05 at the end;
- (b) `metrics/follow_reward_per_step` above 0.80 and `metrics/track_error_mean_ft` below 250 ft;
- (c) crashes below 5%.
Disproved if the speed ratio stays below ~0.9 (the policy cannot or will not hold the commanded speed) or the following quality falls well below Traj 1.1's (0.81 / 192 ft).

**Risks:** (a) at 700-1000 ft/s the turn radius grows with V^2: the same random parameters give wider, less curved plans; (b) holding 1000 ft/s in a climb may exceed the jet's excess power (load_ratio checks the turn load only); (c) the 0.5 g ramp may be too slow or too fast for the F-16 in some states.

**Results (training metrics, stochastic policy, per episode):**

| | 0M | 2.9M | 4.5M | 6.0M | 7.6M | 10.2M |
|---|---|---|---|---|---|---|
| follow reward per step | 0.46 | 0.52 | 0.56 | 0.59 | 0.62 | 0.667 |
| tracking error mean (ft) | 635 | 503 | 454 | 411 | 373 | 323 |
| cross-track mean (ft) | 560 | 361 | 348 | 322 | 292 | 242 |
| speed / reference speed | 1.08 | 0.94 | 0.96 | 0.97 | 0.97 | 0.972 |
| KCAS mean | 478 | 402 | 407 | 407 | 410 | 397 |
| crash | 100% | 0% | 0% | 0% | 0% | 0% |
| overshoot penalty / episode | -29 | -85 | -69 | -61 | -55 | -46 |

Deterministic `final_policy.pt` (5 episodes, seeds 0-4): every episode the full 180 s, reward per step 0.69-0.75, tracking error mean 257-308 ft (max 1376-1808), cross-track 194-271 ft, speed / reference speed 0.96-1.01, mean 375-397 KCAS. Mean plan speed 851 ft/s (the U(700, 1000) mean), independent of the policy as intended.

**Verdict:** (a) confirmed: ~400 KCAS (>= 330), speed / reference speed 0.97 (Traj 1: ~200 KCAS, Traj 1.1: ~270); the slowing-down exploit is gone. (c) confirmed (0% crashes). (b) not met in 10M steps: 0.667 < 0.80 and 323 ft > 250 ft, but the curve has not flattened (+0.03 reward / -40 ft per ~1.5M steps throughout); the task at 700-1000 ft/s with a reference that does not forgive lag is clearly harder than Traj 1.1's (0.68 at 2.9M there, 0.52 here). Next: continue the same run to 20-30M steps.

### Traj 1.3: one continuous trajectory per episode (`trajs/configs/follow_v4.yaml`)

**Status:** designed with the user 2026-10-25 after watching Traj 1.2; submitted the same day on UHEM `a100q`: worktree `~/fighter-rl-traj1_3` @ `a7f00be`, job 547471 (`trajs/slurm_follow.sh`, CONFIG=follow_v4, 64 workers), **finished 2026-10-25 at 20.45M steps (~19.6k FPS); results below.** Run dir copied to the local `trajs/train_dir/follow_v4/`.

**Why:** the user saw Traj 1.2's policy drift and wait: every 5 s the new plan started on the aircraft, which wiped its error (the risk noted in Traj 1). Confirmed: on one continuous trajectory (below) Traj 1.2's final loses it completely (3 episodes: 26,000-47,000 ft tracking error, all three crash; with the lost rule below it is lost in every episode, 0.20-0.35 reward per step).

**Changes (against Traj 1.2):**
1. One trajectory per episode: it starts on the aircraft; whenever the reference gets within 8,000 ft of its end a new random segment (Dubins / primitives, flyable, altitude band, range to the opponent) is appended at the end of the last one (same point and direction), never restarted on the aircraft.
2. Plan speed per segment U(700, 1000) ft/s; the reference speed is continuous over the episode (starts at ours, 16 ft/s^2 towards the current segment's plan speed); a segment is built at the larger of the reference speed and its plan speed.
3. An episode ends when the aircraft is more than 3,000 ft from the reference (`outcome/lost`): the reward is ~0 beyond ~1,500 ft and the waypoint inputs saturate at 5,000 ft, so a lost trajectory would leave no signal to come back; losing the future reward is the penalty.
4. 20M steps (harder than Traj 1.2, which had not converged at 10M).

Reference points: zero actions 0.08 per step (lost in ~10 s; 0.42 with the 5 s reset); Traj 1.2's final, lost in every episode.

**Hypothesis:** without a reset to wait for, PPO learns to stay on the trajectory for the whole episode:
- (a) `outcome/lost` below 10% and `outcome/truncation` (the full 180 s) above 85% at the end;
- (b) `metrics/track_error_mean_ft` below 400 ft and `metrics/follow_reward_per_step` above 0.6 (Traj 1.2 reached 0.667 / 323 ft with the reset helping);
- (c) `metrics/speed_over_ref_speed` within 0.95-1.05, KCAS at least 330.
Disproved if most episodes still end lost at 20M (the task needs a curriculum, e.g. slower plans or a wider lost limit first).

**Risks:** (a) an untrained policy is lost within ~10 s, so early episodes are short and the learning signal comes from their first seconds only; (b) a segment appended at the end may start in a state the aircraft cannot match (e.g. a sharp turn right after another), since flyability is checked per segment at its own start, not across the joint; (c) 3,000 ft may be too strict or too lax.

**Results (training metrics, stochastic policy, per episode):**

| | 0M | 2.9M | 6.0M | 9.4M | 12.8M | 16.5M | 20.2M |
|---|---|---|---|---|---|---|---|
| follow reward per step | 0.33 | 0.29 | 0.30 | 0.30 | 0.32 | 0.33 | 0.42 |
| tracking error mean (ft) | 1075 | 1143 | 1072 | 1058 | 946 | 869 | 672 |
| cross-track mean (ft) | 949 | 880 | 564 | 506 | 472 | 369 | 273 |
| speed / reference speed | 0.99 | 0.91 | 0.86 | 0.88 | 0.91 | 0.93 | 0.96 |
| KCAS mean | 401 | 361 | 345 | 353 | 372 | 383 | 386 |
| lost | 100% | 100% | 100% | 100% | 99% | 98% | 71% |
| full 180 s | 0% | 0% | 0% | 0% | 0% | 0% | 29% |
| episode length (steps) | 134 | 187 | 238 | 320 | 479 | 883 | 1514 |

Deterministic `final_policy.pt` (5 episodes, seeds 0-4): 2 full episodes (reward per step 0.55-0.67, tracking error 316-395 ft, max < 1,000 ft), 3 lost (after a mean error of 480-1,299 ft); speed / reference speed 0.98-1.00 except one 1.19, 341-435 KCAS.

**Verdict:** (a) not met at 20M: 71% of the episodes still end lost (hypothesis < 10%), 29% fly the full 180 s; by its own wording the hypothesis is disproved at 20M. But the curve is not flat, it is accelerating: the episode length doubles every ~3.5M steps from ~10M on (320 -> 479 -> 883 -> 1514), lost falls from 98% to 71% over the last ~4M steps, cross-track 949 -> 273 ft. The first ~10M steps were spent learning to stay near the trajectory for longer than ~10 s (risk (a)). (b) not met (0.42 / 672 ft per step overall, the full episodes 0.55-0.67 / 316-395 ft). (c) KCAS met (386), speed ratio 0.96 at the end. Next: continue the same run (its checkpoint) to ~50M steps; if it stalls, a curriculum (wider lost limit / slower plans first).

### Exp 25: team curriculum 1v1 -> 3v3 from E24.3@50M, presented-area rule in the team env (`exp25_team_t{1..4}`)

**Status:** designed with the user 2026-10-25 (curriculum, start kinds and the time-penalty ratio from the user's notes; stage budgets, start mix, timeout price and red mix chosen by the user from proposals); launch on UHEM pending (see below once submitted). Configs `tasks/dogfight_sf_scratch/configs/exp25_team_t{1,2,3,4}.yaml`, each stage warm-started from the previous stage's `final_policy.pt`, T1 from `eval_pool/targets/e24_3_s14_50M.pt` (the best Exp 24.3 checkpoint) with the team inputs zeroed (`team_start_policy`). Local tests `test_exp25_team.py` (start kinds, energy advantage, same-step mutual kill in 1v1 and 2v1, time-penalty ratio, area rule with pursuit-bot and league reds) and `test_team_dogfight.py` (Exp 22 behaviour, incl. the step-by-step 1v1 equivalence) pass; local smoke run of T1 trained for 0.4M samples without errors (cut by a tool failure, not by the run).

**Curriculum (fixed budgets of agent samples; within a group equal weights, 3v3 at half weight in T2 / T3):**

| Stage | Scenarios | Budget |
|---|---|---|
| T1 | 2v1 / 3v1 80%, 1v1 20% | 50M |
| T2 | 2v2 / 3v2 / 3v3 60%, 2v1 / 3v1 30%, 1v1 10% | 50M |
| T3 | 1v2 / 2v3 / 1v3 50%, 2v2 / 3v2 / 3v3 30%, 2v1 / 3v1 15%, 1v1 5% | 50M |
| T4 | 3v3 50%, the eight others 6.25% each | 100M |

**Changes to the team env (`team_dogfight.py`; all off by default, Exp 22 unchanged):**
1. Exp 24.3's rules: the presented-area kill counter for every (shooter, enemy) pair and for the reds, WEZ reward x the target's area fraction, each enemy's danger term x our own area towards it, no opponent lock; a red shot down in the step it completes its kill on that blue is a tie for the pair (`mutual_kill`: both lost, no victory / defeat reward; any other blue it completes on is a normal defeat).
2. Collisions: `collision_radius_ft` (200 in training) on the closest approach within the step for every pair (was < 200 ft at the step end); evaluations at 50 ft.
3. Time: `time_penalty_ratio`: the per-step time penalty x (living blues / living reds); Exp 24.1's `truncation_penalty` (-100) on a 450 s timeout (Exp 22 had none).
4. Starts (`ic_mix`): 40% team formations (Exp 22's neutral / offensive / defensive / random layouts), 40% mixed pairings (every blue with a random red, each pair in its own 1v1 geometry, the pairs overlaid within +-15000 ft, every two aircraft >= 1500 ft apart), 20% energy advantage (a formation start with one team's mean altitude +4000-8000 ft and / or mean speed +15-30% over the other's); `ic_noise` per aircraft in every start: altitude and speed x U(0.75, 1.25), heading +-15 deg (replaces the team-level energy spread).
5. Red teams: 50% the run's own league snapshots, 35% anchors (E24.3@50M, E24.2 final, E22@100, E21 final), 15% bots drawn from `scripted_behaviors` / `scripted_weights` (Exp 24.1: 1/3 pure pursuit, 1/3 lead pursuit, 1/3 the six old bots), the pursuit bots flying their AMLB layer against their nearest living blue.
6. Metrics: `team/mutual_kills`, `team/ic_{formation,pairs,energy}_{win,loss,draw}`.
Everything else as Exp 22 (shared-policy IPPO, 3 agent slots, 128 envs x 1024 steps, team kill / death shares +-50, win bonus 100, 450 s episodes, target assigner) and Exp 24.3 (reward weights incl. time penalty x2.96, timeout = defeat, collision -400, 200 ft proximity band / CPA).

**Hypothesis:** a curriculum from outnumbering to outnumbered, on top of the strongest 1v1 policy and with the area rule, produces team play without losing the 1v1 skill:
- (a) against fixed red teams (anchors flown as red, pursuit bots), the team win rate rises over the T0 baseline (E24.3@50M with zeroed team inputs flying as blue) in every scenario group once the group has been trained, and T4 beats T0 in 3v3 by >= 15 points;
- (b) the 1v1 skill is kept: the T4 final vs E24.3@50M head to head (area rule) >= 45% of the decided episodes, and no regression against the pursuit bots (>= 175 of 200 wins, <= 5 defeats);
- (c) friendly collisions stay below 2% of the team episodes and same-step mutual kills below 2%;
- (d) no passivity drift: the team draw (timeout) share stays below 15% in T4 (the time-penalty ratio and the timeout price push to finish).
Disproved if the team win rate does not rise over T0 in the trained groups, if the 1v1 head to head falls below ~35%, if friendly collisions or timeouts dominate the losses.

**Risks:** (a) the ratio makes outnumbering phases expensive to drag out (3v1: 3x time penalty, a full 450 s 3v1 would cost ~-1500), which may push reckless commits; (b) outnumbered scenarios (T3) are hard and may teach disengaging rather than fighting; (c) each stage's league starts from its warm start, so the red league is weak early in every stage; (d) no `eval_team.py` yet: progress is read from training metrics until it exists (to be written while T1 runs).

**Evaluation plan:** `eval_team.py` (deterministic blue, fixed red teams: anchors and pursuit bots, every scenario, paired starts per start kind) for T0 and each stage's final; 1v1 head to head and bot evaluation of the T4 final under the area rule (Eval X3 protocols).

**Runs (2026-10-25):** UHEM `cpu2dq`, worktree `~/fighter-rl-exp25` @ `eac8adc`, jobs 547494 (T1, 1 h 33 min) -> 547495 (T2, 1 h 41 min) -> 547496 (T3, 2 h 13 min) -> 547497 (T4, 3 h 42 min), all COMPLETED. Training curves (stochastic, own league): team win T1 0.91, T2 0.81, T3 0.56 -> 0.60, T4 0.73 -> 0.75; draws <= 5.4%; same-step mutual kills 0 throughout.

**Evaluation (`eval_team.py`, fixed red teams E24.3@50M, E24.2, E22@100, E21 as anchors and the pursuit bots, 9 scenarios x 3 start kinds x 20 paired episodes, 2700 per target; `eval_results/exp25/eval_team_t0_t4_20261026.*`):** overall win T0 (E24.3@50M, team inputs zeroed) 60.1%, T1 54.5, T2 60.4, T3 66.6, T4 67.6; T4 vs T0 per scenario 1v1 45 / 62, 3v3 80 / 65, 1v2 48 / 16, 2v3 49 / 36, 1v3 10 / 8.

**Friendly collisions, split by team (local re-run with `--collision-log`, T0 / T4, 10 episodes per cell; `eval_team_t0_t4_col_local_20261026.json`):** blue-blue 0.001 / **0.000** per episode, red-red 0.007 / **0.177**. The old combined counter (0.008 -> 0.157) was almost all red-red. In 239 red-red collisions against T4: 99% both reds chasing the same blue, side by side (61%) or in trail (36%), 25 ft/s closure, median 132 s, 207 of them in the outnumbered scenarios (1v2 0.41, 1v3 0.59 per episode). The anchors fly with their team inputs zeroed (blind to their teammates; E22@100 too, a loader bug: it is team-trained), and T4 learnt to drag two of them into each other. Excluding every episode with a red-red collision as a lower bound, T4's clean win is >= 49.9% (T0 >= 60.3%): 1v2 >= 6 (T0 18), 2v3 >= 9 (35), 3v3 >= 67 (64), 2v2 >= 71 (69).

**Verdict:** (a) only partly: 3v3 +15 points, but most of the outnumbered-scenario gain is the blind-red exploit; the clean 3v3 gain is ~+3. (b) not met: 1v1 62 -> 45-52. (c) holds for the blues (no blue-blue collisions; the earlier "friendly collision" reading was wrong) and mutual kills (0). (d) holds (timeouts 1.6%). Lessons: evaluate and train against red teams that see their teammates; the anchor loader must not zero team-trained checkpoints. T4 is still the best team-aware low level and flies under the Exp 26 commander.

### Exp 24.4: a PFSP league pool and opponent switching replace Stage 1.4's uniform self-play (`exp24_4{a,b,c}`); Exp 24.5 = a stronger dose of a and b

**Status:** designed with the user 2026-10-25/26 (`SELFPLAY_DESIGN.md` has the design, the reasons and a comparison with AlphaStar's PFSP); the three runs finished on UHEM `cpu2dq` on 2026-10-26: jobs 548293 (a) / 548294 (b) / 548296 (c), 1 h 36 min each, 100M steps, all `COMPLETED`; checkpoint selection (Eval X3 style, job 548782) the same evening. Code `3e0d033`, design file `b1ac26b`. Run dirs copied to `tasks/dogfight_sf_scratch/train_dir/exp24_4{a,b,c}_*`, evaluation in `eval_results/exp24_4_ckpt_select.{json,md}`. Exp 24.5 (a larger dose of a and b) designed 2026-10-27, configs `exp24_5{a,b}_*.yaml`, trained and evaluated: see Exp 24.5 below.

**Why:** Exp 24.3's Stage 1.4 (a uniform draw from its own snapshots, 15% bots) was best at 50M and then drifted into passivity (timeouts 5.9% at 25M -> 19.4% at 75M, almost all from defensive starts; its final is among its worst checkpoints) and was weak against opponents that do not yield. Two changes to the league, tested alone and together against that Stage 1.4.

**Configs** (`configs/exp24_4{a_stage1_4_pfsp,b_stage1_4_switch,c_stage1_4_pfsp_switch}.yaml`): the Exp 24.3 Stage 1.4 config (Stage 1.2 final start, 100M steps, snapshots every 5M, `scripted_prob` 0.15 = 5% six old bots + 5% pure + 5% lead pursuit, no noise) plus their own blocks, nothing else (a test checks it). **No anchors**: the pool starts with the learner's own start policy alone.
1. **a, PFSP** (`pfsp` block, `pfsp_gate.py`, `pfsp_eval.py`): the pool is drawn with 0.5 P_bot + 0.5 P_PFSP, each normalised first, capped at 25% per member (`max(25%, 1/n)` for fewer than 4 members, i.e. uniform at first). P_bot = max(mean win rate of the member against pure pursuit / lead pursuit / the six old bots - 0.7, 0.02), measured once when it joins (100 paired episodes per group). P_PFSP = max((1 - p)^2, 0.02), p = the newest snapshot's win rate against the member (victory + the opponent's crash; a timeout or a collision is no win), 60 episodes per member every 5M steps in the background, paired starts in the training start-set mix (random .55 / offensive .10 / neutral .15 / defensive .20), p blended 0.5 new + 0.5 old, a member joins at p = 0.5. Nobody is rejected.
2. **b, switching** (`switching` block, `dogfight.py`): 50% of the episodes change the opponent during the episode; segments U(5, 20) s for the six old bots, U(30, 80) s for the pursuit bots and snapshots; every new opponent is a fresh draw from the usual distribution (here the pool uniformly, bots 15%), never the one flying now. Policy to policy only the policy changes (the opponent-side observation history is kept), a bot starts from the opponent's present altitude, a bot segment keeps the observation builder following the fight. With switching off the env is step for step the one before (checked against git HEAD over 6 episodes).
3. **c**: a's pool and weights, b's switching (each segment's opponent drawn with the PFSP probabilities).
New training metrics: `winrate/start_bot|pool`, `winrate/switch_on|off` (+ `outcome/...`), `metrics/opp_switches`. Tests `test_pfsp_gate.py`, `test_switching.py`.

**Hypothesis (before the runs):**
- (a) weighting the pool towards strong members and towards the ones the learner cannot beat now, with the fixed bot layer as a reference, stops the passivity drift (the timeouts stop rising) and the weakness against opponents that do not yield; disproved if the timeout rate still rises or the pursuit bots / defensive starts are no better than in Stage 1.4;
- (b) an opponent that changes during the episode keeps the learner from tuning to one opponent's habits, so it holds up better against opponents that do not yield and in defensive starts; disproved if timeouts / collisions against the pursuit bots or the defensive starts are no better than in Stage 1.4;
- (c) the two together do what each does alone and more; disproved if c is no better than the better of a and b.

**Training (stochastic policy, against the run's own league, 10M windows; timeout %):**

| | 20-30M | 40-50M | 70-80M | 90-100M |
|---|---|---|---|---|
| Stage 1.4 (Exp 24.3) | 5.9 (25M) | 15.6 (45M) | 19.4 (75M) | - |
| a | 5.0 | 19.5 | 26.4 | 21.7 |
| b | 4.2 | 8.1 | 16.3 | 16.9 |
| c | 6.4 | 10.9 | 15.2 | 23.0 |

Defensive starts at 70-80M (win / timeout %): a 14.9 / 56.3, b 11.8 / 54.1, c 15.9 / 43.9 (Stage 1.4 at 75M: ~10 / 50). Collisions: a 1.5-2.7% after 20M, c 1.4-2.4%, b 3.7-5.6% in the last 30M; episodes that start against a bot, last 10M: win a 87.2 / b 74.3 / c 76.2%, collisions a 3.9 / b 12.7 / c 3.7%. Mean episode length 47-75 s (growing). Switching: 0.5-1.0 opponent changes per switching episode (b 0.51 -> 0.78, c 0.50 -> 0.99 over the run), because the episodes are as short as the first 30-80 s segment; switching and single-opponent episodes end alike (b, last 10M: win 66.4 vs 64.1%, timeouts 16.1 vs 16.9%). **PFSP gate (a, c):** all 20 records `ok`, a round takes 49-146 s (the training round ~4.8 min, so no lag); the final draw is nearly flat: effective pool size 19.1 of 20, shares 3.1-7.3% (a) / 3.6-6.9% (c) against 5% uniform, p 0.27-0.78, the 25% cap never bound. The snapshots' scores against the lead pursuit bot fall from 0.86-0.97 to 0.64-0.82 after ~50M (a; 0.87 at 95M) / ~30M (c).
Final bot evaluation (deterministic, 40 episodes per bot, win %): six old bots 95-100 in all three; pure / lead pursuit a 100 / 80, b 85 / 82.5, c 92.5 / 67.5.

**Checkpoint selection (Eval X3 style, `slurm_eval_exp24_4.sh`, `eval_ckpt_select.py`):** every snapshot and the final of a, b, c (60) + the Stage 1.2 final as a reference, against the Stage 1.2 final, E22@100 and the two pursuit bots, area rule, 50 ft, 25 paired episodes per (opponent, start set), seed 20261017. **E24.2 and the Exp 24.3 references were not in `eval_pool/targets` on the cluster and are missing from this table**, so the direct comparison with Stage 1.4's snapshots is indirect (below). Snapshots 30M..final pooled (15 per run; mean +- SE across the snapshots, which are correlated, so the SE is optimistic):

| | win vs E22@100, equal starts % | pursuit-bot timeouts % |
|---|---|---|
| a | 63.1 +- 2.6 | 14.3 +- 1.9 |
| b | **71.9 +- 1.7** | 11.4 +- 1.7 |
| c | 35.7 +- 1.0 | 13.5 +- 0.8 |

b - a +8.8 (SE 3.1), b - c +36.1 (SE 1.9), a - c +27.3 (SE 2.8) in the win against E22@100; the timeout differences are within noise (|z| <= 1.1). Early snapshots (5-25M) are alike (52-62% against E22@100, 94-96% against the bots). The bot timeouts start to rise at ~45-55M in a, ~65M in b, ~30-35M in c.

Candidates (equal starts: win % against the Stage 1.2 final; W / L / C / T % against E22@100; of 200 against the pursuit bots W / L / C / T):

| snapshot | vs Stage 1.2 | vs E22@100 | pursuit bots |
|---|---|---|---|
| b@60M | 96 | 74 / 12 / 0 / 14 | 189 / 4 / 1 / 6 |
| b@50M | 100 | 72 / 12 / 0 / 16 | 187 / 4 / 2 / 7 |
| a@30M | 98 | 80 / 8 / 0 / 12 | 192 / 4 / 0 / 4 |
| c@25M | 100 | 78 / 12 / 0 / 10 | 193 / 1 / 1 / 5 |
| b@final | 94 | 82 / 10 / 2 / 6 | 162 / 2 / 0 / 36 |
| a@final | 98 | 68 / 6 / 0 / 26 | 181 / 0 / 0 / 19 |
| c@final | 94 | 36 / 36 / 2 / 26 | 168 / 2 / 1 / 29 |
| Stage 1.2 final | - | 30 / 64 / 2 / 4 | 189 / 10 / 0 / 1 |

Indirect anchor from the Exp 24.3 head-to-head against E22@100 (200 paired episodes per start set, other seeds): E24.3@50M won 130-32 from neutral and 160-16 from random starts, i.e. ~72.5% wins / 12% losses from equal starts, and 184 of 200 against the pursuit bots (E24.3 final 161 of 200, 37 timeouts): b@50M (72 / 12; 187) is at its level, no snapshot is clearly above it.

**Verdict (preliminary: one seed per arm, 50 episodes per equal-start cell, E24.2 / Exp 24.3 references missing):**
- (a) **not supported**: timeouts above Stage 1.4's at the comparable points (26.4% at 70-80M against 19.4% at 75M), pooled win against E22@100 below b's. But the draw was nearly flat (effective size 19.1 of 20), so PFSP itself was barely tested; the result cannot say that a sharp PFSP does not help.
- (b) **partly supported**: the latest drift (bot timeouts from ~65M), the best and steadiest result against E22@100 (late snapshots 82-84%), timeouts below Stage 1.4's at 45M and 75M (8.1 / 16.3 against 15.6 / 19.4); but the late snapshots are passive against the pursuit bots (final 162 of 200, 36 timeouts, Stage 1.4's final 161 / 37), the defensive-start passivity is unchanged, and the dose was weak (0.5-1.0 changes per switching episode); bot-start collisions rose to 12.7% in the last 10M.
- (c) **not supported**: the worst against E22@100 from 30M on (35.7% pooled, 36% timeouts); the tilt of PFSP towards the recent hard snapshots may push the learner into passivity (a, with the same PFSP, is also below b).
- None removes the passivity drift of defensive starts (win 0-4% against E22@100 in all three, timeouts 16-32% against the Stage 1.2 final in the late a and b snapshots).

**Next (Exp 24.5, `exp24_5{a,b}_*.yaml`, same chain, 100M steps):** a larger dose of the two ideas, each differing from its Exp 24.4 sibling in its own keys only (a test checks it):
- **24.5a** = 24.4a with `power` 4 and P_bot's share 0.2 (`mix_bot`), on 24.4a's final pool: effective size 15.5 of 20, shares 2.3-11.5%; hypothesis: if tilting the league towards the snapshots the learner cannot beat matters, the sharper draw shows it (better than 24.4a: PFSP helps; towards 24.4c: the tilt makes the learner passive; within noise: PFSP does not matter at this pool size);
- **24.5b** = 24.4b with 75% switching episodes and segments of 20-40 s for the pursuit bots and snapshots: ~1.4-2.0 changes per switching episode (24.4b 0.6), ~3.4x the changes per episode; hypothesis: delays the drift further, E22@100 win >= 72%, final snapshot's pursuit-bot timeouts < 36 of 200; disproved if not better than 24.4b or worse.
Open: E24.2 and the Exp 24.3 references for a direct X3 comparison with Stage 1.4; head-to-head between the candidates (b@50M, b@60M, a@30M, c@25M); a second seed of the arms that matter.

### Exp 24.5: a larger dose of Exp 24.4a (sharper PFSP) and 24.4b (more switching) (`exp24_5{a,b}`)

**Status:** designed with the user 2026-10-27, trained on UHEM (same chain, 100M steps, `cpu2dq`), checkpoint selection (Eval X3 style, `RUNS=... OUT_NAME=exp24_5_ckpt_select`) 2026-11-02; results in `eval_results/exp24_5_ckpt_select.json` and, merged with Exp 24.4 into one table, `eval_results/exp24_4_5_ckpt_select.md` (`eval_ckpt_select.py` takes several files). Run dirs in `train_dir/exp24_5{a,b}_*`.

**Changes** (each from its Exp 24.4 sibling in its own keys only; a test checks it): **24.5a** = 24.4a with `power` 4 and P_bot's share (`mix_bot`) 0.2 (final pool of 24.4a: effective size 19.1 -> 15.5 of 20); **24.5b** = 24.4b with 75% switching episodes and U(20, 40) s segments for the pursuit bots and snapshots (expected 1.4-2.0 changes per switching episode, 24.4b 0.6).

**Hypothesis (before the runs):** (a) if tilting the league towards the snapshots the learner cannot beat matters, the sharper draw shows it: better than 24.4a = PFSP helps, towards 24.4c = the tilt makes the learner passive, within noise = it does not matter at this pool size; (b) a stronger dose delays the passivity drift further and keeps the win against E22@100 at or above 72% with the final snapshot's pursuit-bot timeouts below 24.4b's 36 of 200; disproved if not better or worse.

**Training (stochastic, own league; 10M windows):**

| | 24.4a | 24.5a | 24.4b | 24.5b |
|---|---|---|---|---|
| timeout %, 70-80M | 26.4 | 17.9 | 16.3 | 12.3 |
| timeout %, 90-100M | 21.7 | 20.5 | 16.9 | 10.6 |
| defensive starts win / timeout %, 70-80M | 14.9 / 56.3 | 13.2 / 44.6 | 11.8 / 54.1 | 21.9 / 43.0 |
| defensive starts defeat %, 70-80M | 26.1 | 39.5 | 29.4 | 29.0 |
| collisions %, 90-100M | 1.5 | 2.1 | 5.6 | 3.0 |
| win %, 90-100M | 64.0 | 65.1 | 65.4 | 74.4 |

24.5a: final draw effective size 14.4 of 20, shares 2.6-14.3% (24.4a 3.1-7.3%), the most drawn members the recent hard snapshots (p 0.37-0.45); rounds 91 s. 24.5b: 1.0-1.45 changes per switching episode (24.4b 0.5-0.78), episodes 42-56 s. Final bot evaluation (40 per bot, win %): pure / lead 24.5a 98 / 78, 24.5b 85 / 75 (24.4a 100 / 80, 24.4b 85 / 82.5).

**Checkpoint selection (snapshots 30M..final, 15 per run, mean +- SE across the snapshots; E24.2 and the Exp 24.3 references still missing):**

| | win vs E22@100, equal starts % | timeout vs E22@100 % | pursuit bots win % | pursuit-bot timeout % | first snapshot with bot timeouts >= 15% |
|---|---|---|---|---|---|
| 24.4a | 63.1 +- 2.6 | 23.3 | 85.2 | 14.3 | 55M |
| 24.5a | 58.5 +- 2.6 | 21.1 | 87.7 | 10.9 | 90M |
| 24.4b | **71.9 +- 1.7** | 16.9 | 87.2 | 11.4 | 75M |
| 24.5b | 61.7 +- 1.7 | 19.9 | 88.4 | 10.9 | 95M |
| 24.4c | 35.7 +- 1.0 | 35.5 | 85.0 | 13.5 | 35M |

New - old, win against E22@100: **24.5b - 24.4b -10.1 (SE 2.4, z -4.3)**, 24.5a - 24.4a -4.5 (z -1.2); 24.5b - 24.5a +3.2 (z +1.0), so the 24.4b - 24.4a gap (+8.8) is not reproduced by the second pair; bot timeouts within noise (|z| <= 1.6). Late snapshots (70M..final): win against E22@100 24.4b 76.3 -> 24.5b 61.4, 24.4a 59.1 -> 24.5a 52.9; bot timeouts 17.6 -> 13.4 and 16.0 -> 13.2. Final snapshot's pursuit bots: 24.5b 155 of 200 (42 timeouts), 24.5a 182 (17). Candidates with bot timeouts <= 6% and >= 70% against E22@100: A@30M (80 / 8 / T12, bots 96%), C@25M (78), A@25M (74), B@60M (74 / 12 / T14, bots 94.5%), A@35M, B@30M, B@50M (72), B5@35M (70): the best are still 25-60M snapshots of Exp 24.4, at the level of E24.3@50M (about 72.5 / 12 against E22@100, 184 of 200 against the bots; other seeds), none clearly above. Defensive starts: win against E22@100 0-8% in every run.

**Verdict:** (a) within noise, no help (58.5 against 63.1, z -1.2; the draw is still tilted towards the recent snapshots without a gain; the sharper tilt trades timeouts for defeats in defensive starts). (b) **disproved**: the drift starts later (bot timeouts >= 15% from 95M instead of 75M) and the training curves are better (timeouts 10.6% against 16.9%, defensive wins 22% against 12%), but the deterministic strength against E22@100 falls (61.7 against 71.9, z -4.3) and the final snapshot is as passive against the pursuit bots (42 timeouts of 200 against 36). The training metrics against the own league did not carry over, and the Exp 24.4b - 24.4a gap looks like seed noise rather than a dose-response. Decision (with the user): **stop the league-sampling variants** (PFSP and switching stay in the code, off); the best checkpoint of a plain run (25-60M) remains the start point. The remaining problem, passivity in defensive starts and against the pursuit bots late in the run, needs another lever: defensive-start share (`IC_MIXED_WEIGHTS`, 20%), a KL anchor to a 30-50M snapshot, automatic checkpoint selection at ~50M.


### Exp 24.6: more pursuit bots and more defensive starts on top of PFSP + switching (`exp24_6_stage1_4_combined`)

**Status:** designed with the user 2026-11-06; config `configs/exp24_6_stage1_4_combined.yaml`, one run from the Stage 1.2 final (`exp24_3_stage1_2_mixed`), 100M steps, ran on UHEM 2026-11-23 (1 h 38 min); its twins with a cheaper defensive defeat are Exp 24.6.2 / 24.6.3 below. One run on purpose: it cannot say which of its four parts does what, only whether the late drift goes away.

**Why:** in Exp 24.4 / 24.5 no league-sampling variant removed the late-stage problem. Training diagnostics of the five runs (10M windows, 70-100M against 10-30M): no exploration collapse (entropy 2.4-2.6, action std 0.47 -> 0.53, KL 0.008), but the offensive-position score per episode falls from +30..+58 to -47..-67, the policy flies with less hard aileron (saturated share 6.9% -> 4.3% in 24.4b, 6.5% -> 1.8% in 24.4a), keeps more energy (24.5k -> 26.5k ft), stays ~12-13k ft from the opponent, timeouts and their penalties grow; defensive starts: win against E22@100 0-8%, against the Stage 1.2 final at most 28% (about 30% in training at 20-30M, ~10-15% later), pursuit-bot timeouts rise after ~50M although the pursuit bots are 10% of the episodes. Working hypotheses: (1) the kill skill against bots that attack for good is forgotten because they are a small share of a self-play distribution that drifts passive; (2) turning a defensive start into an attack was never learnt (as in Exp 11.10: it defends, no conversion).

**Changes (against Exp 24.4c = PFSP + switching, the Exp 24.4a / 24.4b settings: PFSP power 2, P_bot share 0.5; 50% switching episodes, U(5, 20) s old bots, U(30, 80) s others; the stronger doses of Exp 24.5 did worse against E22@100):**
1. bot share `scripted_prob` 0.15 -> 0.35, pursuit bots at 80% of it (`scripted_weights` [1,1,1,1,1,1,12,12]): 14% pure + 14% lead pursuit + 7% the six old bots of the episodes (24.4: 5% / 5% / 5%);
2. defensive starts 20% -> 40% of the mixed starts: new config key `ic_mixed_weights` [0.35, 0.10, 0.15, 0.40] (random, offensive, neutral, defensive; env argument `ic_mixed_weights`, default the old constants, the default env is step for step the one before). The PFSP gate still measures with the default start mix.
Tests: `test_pfsp_gate.py` (the config differs from 24.4c in these keys only), `test_switching.py` (the start shares).

**Hypothesis:** the late drift goes away: in the Eval X3 of the snapshots from 70M on, pursuit-bot timeouts below 8% (24.4 / 24.5: 11-14%), win against the Stage 1.2 final from defensive starts of at least 20% (24.4 / 24.5 late: 0-12%), win against E22@100 from equal starts of at least 70%. Disproved if the bot timeouts still rise after 50M or the defensive wins stay near 10%. Risk: Exp 24.4c (the same PFSP + switching) collapsed against E22@100 (35.7%); if this run does too, the PFSP / switching part is the first suspect (and the bot / defensive levers should then be tried on the plain league).

**Results (2026-11-23; Eval X3 of the 19 snapshots + final, 25 paired episodes per cell; mean +- SE across the snapshots 30M..final, one seed):** win against E22@100 from equal starts 60.3 +- 2.6% (timeouts 15.6%; 24.4b 71.9, 24.4c 35.7), **pursuit bots 96.6% won, timeouts 2.7 +- 0.6%** (24.4 / 24.5: 11-14%), defensive starts against the Stage 1.2 final: 10.9% won, 3.2% timeouts (24.4b 7.7 / 13.3). Late (70M..final): E22@100 64.0%, bot timeouts 4.1%, defensive wins 5.1%. In training: lead-pursuit bot evaluation 98% (50M, final) against 75-83% before, defensive-start wins 31-42% (12-16% in 24.4), drift delayed from ~50M to ~75M (E22@100 timeouts 6-10% at 70-80M, then 12-18%; final snapshot 44% won, 32% timeouts). PFSP flat again (effective size 19.3 of 20). Best snapshot: **S6@65M** (E22@100 72 / 18 / T10, bots 193 of 200, defensive 20%).

**Verdict:** half confirmed. The bot lever works (bot timeouts 2.7% against the < 8% asked, drift delayed by ~25M). Not met: win against E22@100 60.3% against 70% (24.4b - 24.6 -11.6, z -3.8; a bot share of 35% leaves the pool less weight, a likely price), and the defensive conversion (>= 20% only at 55-65M, 0-8% after 75M, defensive timeouts 8-12% at the end). The final snapshot is not a candidate.


### Exp 24.6.2: Exp 24.6 with a cheaper defeat in defensive starts (`exp24_6_2_stage1_4_combined_defeat_scale`)

**Status:** designed with the user 2026-11-23, the twin of Exp 24.6 (same chain, 100M steps, Stage 1.2 final start), run 2026-11-23 and **disproved** (below); the code was reverted afterwards (`defeat_scale_by_ic` removed from `dogfight.py`, `experiment_config.py`, `train.py`, its two tests; the config moved to `configs/retired/`). Config `configs/exp24_6_2_stage1_4_combined_defeat_scale.yaml` = Exp 24.6 plus `defeat_scale_by_ic: {defensive: 0.5}` (nothing else, a test checks it).

**Why:** in a defensive start the learner rarely wins (0-12%), and a defeat and a timeout cost the same (-300, Exp 24.1's pricing), so running away is as good as counter-attacking: the conversion from a defensive start into an attack was never learnt (Exp 11.10, and the Exp 24.4 / 24.5 diagnostics: defensive-start wins fall from ~30% to ~10%, timeouts 45-60%). The user's idea: a lost defensive start should cost less. With the defeat at -150 the order in those starts becomes win > defeat > timeout, so a counter-attack pays and a timeout is the worst of the two ways to not win. Not done on purpose: a higher penalty for losing neutral / random / offensive starts (a defeat worse than a timeout would make waiting the cheaper choice in half of the starts and feed the passivity).

**Change:** new env argument and config key `defeat_scale_by_ic` ({start set: factor in (0, 5]}, league mode): the defeat penalty the opponent's kill costs the learner is multiplied by the factor of the episode's start set (`SelfPlayDogfightEnv._defeat_penalty`, league and bot episodes; the Han / AML evaluation rules are not touched); a start set that is not listed keeps 1, the default env is step for step the one before (checked against git HEAD over 5 episodes). 0.5 for the defensive starts: -150 per defeat (timeout -300, collision -400 unchanged).

**Hypothesis:** with the cheaper defensive defeat the defensive starts are played as an attack: in the Eval X3 of the snapshots from 70M on, the win from defensive starts against the Stage 1.2 final is higher than in Exp 24.6 and the defensive-start timeouts lower, without more collisions (training collisions below ~5%) and with the win against E22@100 from equal starts still at least 70%. Disproved if the defensive wins do not rise, or if the cheaper defeat makes the policy reckless (collisions or defeats from the other starts rise).

**Risks:** (a) the reward depends on a start set the policy does not observe (its history reaches back ~6.7 s): the value function sees a noisier return, watch `train/value_loss`; (b) reckless counter-attacks in defensive starts (a head-on charge risks the -400 collision, which stays the worst outcome); (c) the effect adds to Exp 24.6's four changes, so it is read against Exp 24.6, not against Exp 24.4.

**Runs and results (2026-11-23):** the first run (job 569119, 1 h 34 min) is Exp 24.6.3's data point: `defeat_scale_by_ic` was validated against `league`, but the gate rounds and the final evaluation load the config with `eval_only=True`, which drops the league keys, so every PFSP round failed (fail-open, the snapshots were admitted silently: PFSP effectively off) and there is no bot evaluation; fixed (the key is dropped with the league keys, `test_every_league_config_loads_for_the_evaluations`) and re-run (job 569176, 1 h 36 min, all 20 gate rounds `ok`). Eval X3, snapshots 30M..final (mean +- SE):

| | win vs E22@100, equal % | E22@100 timeout % | pursuit-bot timeout % | defensive win vs S1.2-start % | defensive timeout % |
|---|---|---|---|---|---|
| 24.6 | 60.3 +- 2.6 | 15.6 | 2.7 | 10.9 +- 1.9 | 3.2 |
| 24.6.3 (PFSP off, defeat x0.5) | 58.3 +- 2.3 | 18.4 | 5.5 | 5.1 +- 0.6 | 5.6 |
| 24.6.2 (PFSP on, defeat x0.5) | 57.7 +- 1.5 | 20.4 | 3.8 | 5.9 +- 1.4 | 7.5 |

Late (70M..final) defensive wins 24.6 5.1, 24.6.3 4.0, 24.6.2 2.3; win against E22@100 64.0 / 62.9 / 55.7.

**Verdict:** disproved. The cheaper defensive defeat halves the defensive wins (10.9 -> 5-6%), raises the defensive timeouts (3.2 -> 5.6-7.5%) and does not help against E22@100; no snapshot has the balance of S6@65M. Defeats stay at 87-89% of the defensive starts, so a lost start that costs less was not turned into an attack. PFSP on or off (24.6.2 against 24.6.3) is within noise in every column, as in Exp 24.4 / 24.5. The bot gain (timeouts 3.8-5.5%) comes from the bot share, not from the defeat scale. Next: an anchored league (Exp 24.7, design pending) on Exp 24.6's settings.


### Exp 24.7: an anchored league: the start policy keeps 15% of the episodes (`exp24_7_stage1_4_anchored`)

**Status:** designed with the user 2026-11-23; config `configs/exp24_7_stage1_4_anchored.yaml`, one run from the Stage 1.2 final (`exp24_3_stage1_2_mixed`), 100M steps, not launched when this was written.

**Why:** no league-sampling or reward variant of Exp 24.4-24.6.3 removed the late drift (best snapshots still 25-65M; bot share 35% delayed it from ~50M to ~75M, a cheaper defensive defeat did not help). The pool holds only the learner's own snapshots (plus the bot layer): once the learner turns passive its new snapshots do too. Exp 22's anchored league did not drift. The user's choice of the anchor: the Stage 1.2 final, not E22@100 (E22@100 is an evaluation opponent, training on it would contaminate the evaluation).

**Changes against Exp 24.6 (PFSP, switching, start mix and everything else unchanged):**
1. the bot layer 35% -> 25% of the episodes (10% pure + 10% lead pursuit + 5% the six old bots, `scripted_prob` 0.25, `scripted_weights` as before);
2. new key `pfsp.anchor_min_share: 0.20`: the Stage 1.2 final (`snap_000000000000.pt`) has max(0.20, 1 / n) of the pool draws (n = pool members incl. the anchor), fixed, outside P_bot, P_PFSP and the cap; 15% of all episodes from n = 5 on (75% in the first 5M steps, 37.5% at n = 2, 25% at n = 3); the snapshots share the rest by the PFSP weights (60% of the episodes). Only `PfspGate.weights()` and `pool_weights.anchor_share` change; the env and switching are untouched (the anchor is drawn at the start and at every switch, its share in switching episodes ~13-14% because the same opponent is not drawn twice in a row). The gate still measures the anchor each round (`pfsp_gate.jsonl`), no effect on its share.
Tests: `test_pfsp_gate.py` (the anchor share rule, the weights with 0 / 1 / 2 / 3 / 4 / 19 snapshots, the config differs from 24.6 in `scripted_prob` and `pfsp` only).

**Hypothesis:** with a fixed opponent in 15% of the episodes the late drift goes away: in the Eval X3 of the snapshots from 70M on the win against E22@100 from equal starts is at least 70% (Exp 24.6: 64.0%) and its timeouts stay below 12% (24.6: 12-18% from 85M, 32% at the final), pursuit-bot timeouts below 8% in spite of the smaller bot share (24.4 at 15% bots: 11-14%, 24.6 at 35%: 2.7%). Disproved if the win against E22@100 stays near 60% or the timeouts rise after 50M as before. Risks: the bot share 25% may let the bot timeouts rise; the Eval X3 cells against the Stage 1.2 final (the defensive-start wins) are no longer a clean measure (E22@100 and the pursuit bots are).

**Status (2026-11-23):** run, 100M steps, 20 PFSP rounds `ok`; Eval X3 (`eval_results/exp24_7_ckpt_select.{json,md}`, 25 paired episodes per cell, seed 20261017, single seed).

**Results** (pooled over the snapshots 30M..95M, mean +- SE of the snapshots; 24.6 / 24.6.3 on the same grid):

| | 24.7 (anchor, bots 25%) | 24.6 (bots 35%) | 24.6.3 |
|---|---|---|---|
| E22@100 equal-start win % | 61.1 +- 2.8 | 61.4 +- 2.4 | 57.9 +- 2.4 |
| E22@100 defeat % | 14.6 | 24.0 | 23.0 |
| E22@100 timeout % | 23.9 | 14.4 | 18.4 |
| bots won (of 200) | 178 | 193 | 187 |
| bot timeout % | 18.9 | 5.6 | 10.4 |
| S1.2-start equal win % (trained on now, not clean) | 93.9 | 97.1 | 94.3 |

From 70M the win against E22@100 is 50 / 74 / 62 / 74 / 62 / 76 / 74% (70M..final, mean 67.4%). Drift is still there (E22 timeouts 28-36% and bot timeouts up to 15% at 45-65M) but the late snapshots recover: 85M, 75M, 95M and the final are in the top five of the mean win (final: E22 74 / 14 / 12, bots 182 / 200, S1.2-start 94%); in 24.4-24.6.3 the final snapshots were the bad ones. Defensive starts against S1.2-start: final 16% win / 8% timeout (24.6: ~5% win), against E22@100 ~0%. The anchor turned E22 defeats into timeouts (24 -> 15% defeats, 14 -> 24% timeouts), it did not turn them into wins; the smaller bot share cost the bot columns.

**Verdict:** hypothesis not supported (win against E22@100 from 70M 67.4%, not >= 70%; E22 timeouts 24%, not < 12%; bot timeouts 19%, not < 8%). The anchor lowers the defeats and may stop the collapse of the final snapshot, but one seed and 50-episode cells (SE ~7 points) cannot tell that from noise; the 35% -> 25% bot cut was a confound that hurt the bot columns. The distribution stays (the user's choice) as the base of Exp 24.8.


### Exp 24.8: sliced league training with rollbacks (`exp24_8_stage1_4_rollback`)

**Status:** run 2026-11-23 21:00 - 2026-11-24 01:09 (31 slices, ~4.2 h) with the first version of the rules; `ROLLBACK_DESIGN.md` has the rules and the reasoning, config `configs/exp24_8_stage1_4_rollback.yaml`, `rollback_runner.py` (`slurm_rollback.sh`). The rules were then corrected (the reference no longer falls at a forced continuation, see Run); Eval X3 of this run and of the corrected rerun: see Results (2026-11-24). The Sample Factory part (`train.py --sliced / --resume`) worked on the first run, restores included.

**Why:** the late drift (40-70M, passive play, timeouts, weaker against the pursuit bots and E22@100) appears in every league run of Exp 24.4-24.7 in the same step range, and the best snapshots are the ones before it. Instead of picking a good snapshot afterwards, notice the drift during training and go back to a good state.

**What:** Exp 24.7's league unchanged, trained in `league_snapshot_freq` (5M) slices by a controller. After each slice the snapshot plays the Stage 1.2 start policy and the two pursuit bots (100 episodes per opponent and start set, Eval X3 protocol, ~1100 episodes on all cores); score = mean over four groups (S1.2 equal starts, S1.2 defensive starts, pure pursuit, lead pursuit) of win % - timeout %; E22@100 is not used for any decision. Reference = mean of the best three good scores so far; bad = score <= reference - 5; two bad in a row trigger; the target is the last good eval. Per stuck point (the trigger step) three rollbacks: new seed each, the 2nd and 3rd also raise log_std by 0.2 / 0.4 (per dimension `max(v, min(v + delta, -0.6))`); when they are used up the attempts of that stuck point are compared at the step after the target, the best score is accepted as the new reference and training continues from that attempt's state (the rollback floor moves up). Budget 300M env steps. Backtest of the rule on the finished Eval X3 grids (threshold 5, 24.7: first trigger at 40M; 24.6, 24.6.3, 24.6.2 trigger at 85-95M, 40M and 60M) is in `ROLLBACK_DESIGN.md`; the score is blind to the E22 side.
Code: `rollback_policy.py` (rules), `rollback_store.py` (state per attempt and step), `rollback_eval.py` (score), `rollback_runner.py` (controller, resumable), `train.py --sliced / --resume`, `PfspGate.load_state / submit_staged`, `eval_matchups.py --skip-cell`. Tests: `test_rollback_policy.py` (10), `test_rollback_runner.py` (9, the loop with faked training and evaluation, including kills).

**Hypothesis:** the drift of 24.4-24.7 is caught and passed: the model the run ends with (best score on the final path, `rollback_best.pt`, and the final) beats E22@100 from equal starts in at least 70% of the Eval X3 episodes (24.7: 61% pooled over 30M..95M), E22@100 timeouts below 12% (24.7: 24%) and pursuit-bot timeouts below 8% (24.7: 19%). Disproved if most stuck points use up all three rollbacks (the drift is then not a matter of seed or exploration; next: the reward shape or the pool dynamics) or the final model is no better than Exp 24.7's. Risks: false alarms (threshold 5 is at the noise level of one evaluation), a score blind to the E22 side, several hours more than Exp 24.7 (evaluation, the PFSP gate and a restart after every slice).

**Run (rule scores = mean of win % - timeout % over four groups, 100 episodes per opponent and start set; `rollback/log.jsonl`):**

| attempt (seed, log_std raise) | slices | scores | outcome |
|---|---|---|---|
| 0 (0) | 1-12 (5.5M-60M) | 55 58 62 62 66 68 68 69 72 71 / 64.5 59.8 | 55M and 60M bad, trigger at 60M, back to 50M |
| 1 (1) | 11-13 | 67.8 / 64.1 61.4 | trigger at 65M (a new stuck point), back to 55M |
| 2 (2) | 12-13 | 64.4 60.9 | rollback 2 |
| 3 (3, +0.2) | 12-13 | 62.6 61.2 | rollback 3 |
| 4 (4, +0.4) | 12-13 | 63.6 57.8 | rollbacks used up: forced continuation from attempt 2, 60M (64.4) |
| 5 (5) | 13-14 | 55.1 52.8 | trigger at 70M, back to 60M |
| 6 (6) | 13-20 | 62.1 58.5 65.2 61.9 62.6 60.6 59.3 62.4 | no trigger, ended at 100M |

**Reading:** the drift is systematic: seven seeds, all fell from 68-71 at 50-55M to 55-64 at 60-65M, about 3-5 points per 5M; raising log_std (+0.2, +0.4) made no visible difference. The rollbacks did not pass it, they moved the run to a lower level: at the forced continuation the first version of the rules reset the good list to the accepted eval (64.4), so the reference fell from 70.6 to 64.4 and the last eight slices (58-65) were never judged bad (two were 0.2-0.3 above the threshold). That is not what the rule was meant to be (the reference is the mean of the best three good evals of the whole run, nothing lowers it); fixed afterwards (`rollback_policy.py`: a forced continuation sets a floor, the rollback target, but leaves the good list and the reference alone; `test_rollback_policy.py` 12 tests). With the fixed rule this run would have kept triggering after the forced continuation and probably stopped at the 300M budget around 80M, with the best snapshot (45M, score 71.5) as the final model. The first run's final model (62.4) is a degraded-level result; `rollback_best.pt` and the final are to be evaluated against E22@100 with Eval X3 before any verdict. Single seed; the comparison with Exp 24.7 (its scores from the same grid: 50 at 50M, 70 at 95M) is not exact (25 against 100 episodes per cell). A second flaw found afterwards: every slice is a new process and the environments seed numpy with `seed * 100003 + env id` at construction, so the same `--seed` replayed the same starts and opponent draws at the start of every slice; whether that hurt is unknown (the first 50M scored above Exp 24.7, the drift came all the same). Fixed: `train.py --seed = attempt seed + 100 * slice` (`rollback_runner.slice_seed`, tested). The next run (`exp24_8_stage1_4_rollback`, base seed 100) has both corrections.


**Second run (corrected rules, base seed 100, `exp24_8_stage1_4_rollback`, job 569852, 2.5 h, 20 slices to 100M):** scores 55 61 65 64 61 68 64 62 69 69 68 62 70 69 65 63 65 65 59 64 (5M..100M); reference 69.2 from slice 13 on (best three: 69.5, 69.1, 68.9), threshold 64.2. Bad evals: 60M (61.8, the next one 69.5), 80M (63.2, the next 65.4), 95M (59.1, the next 64.3, 0.1 above the threshold). **No trigger in the whole run, no rollback.** The run is a plain 100M run with a restart every 5M steps and a new env seed per slice. Final model of the rule (`rollback_best.pt`): attempt 0, step 13 = 65M, score 69.5.

**Results, Eval X3** (`eval_results/x3/exp24_8_{old_rule,new_rule}_ckpt_select.{json,md}`, 25 paired episodes per cell, 50 equal-start episodes against E22@100, seed 20261017; pooled over the snapshots 30M..95M; 24.6 / 24.7 from the tables above):

| | 24.7 | 24.6 | 24.8 first run (old rules) | 24.8 second run (fixed rules) |
|---|---|---|---|---|
| E22@100 equal-start win % | 61.1 | 61.4 | 55.0 | 61.9 |
| E22@100 defeat % | 14.6 | 24.0 | 20.6 | 19.7 |
| E22@100 timeout % | 23.9 | 14.4 | 24.3 | 18.0 |
| bots won (of 200) | 178 | 193 | 186.3 | 185.6 |
| E22 win % 70M..95M | 67.4 (70M..final) | - | 50.0 | 68.0 |
| E22 timeout % 70M..95M | - | - | 26.0 | 15.7 |

The two end models: second run `N@65M` (= `rollback_best`, E22@100 72 / 8 / 0 / 20, bots 189 / 200, 3% timeouts), `N@final` (64 / 16 / 2 / 18, bots 191); first run `rollback_best` = 45M (64 / 20 / 0 / 16, bots 192) and `final` (64 / 4 / 0 / 32, bots 186). Best snapshot of the second run by E22@100: 80M (76 / 12 / 0 / 12), 65M (72), 70M (70), 95M (70).

**Reading:**
- The rollback mechanics were exercised only in the first run (restores, resume, forced continuation worked); the rollbacks did not pass the drift and the first run ended at the degraded level (E22 win 50% and timeouts 26% from 70M, final timeout 32%). The second run never triggered, so the rule's effect on the final model is untested: its result is a sliced run without any intervention.
- The second run shows no drift against E22@100 (win 58 -> 64 -> 68 over 30-50M, 55-95M, 70-95M; timeouts 18 -> 16%); the drift of the first run (62 -> 51 -> 50) is not there. The two differ in the base seed (0 / 100) and in the per-slice env seed fix; the run-to-run spread is large (E22 win 55 / 61 / 62 over the three runs), so nothing here separates the fix from run variance. One seed each.
- **The score is blind to the E22 side.** Correlation of the slice score with the E22 win % over the final path: 0.18 in the second run (0.43 in the first). 55M scored 68.2 and has the worst E22 win of the run (42%); 80M and 95M were judged bad (63.2, 59.1) and have 76% and 70%. That `rollback_best` (65M) is also near the top by E22 (72%) is partly luck.
- What the score does see: defensive starts against the Stage 1.2 policy get passive late (second run 16 / 0 % win / timeout at 65M, 8 / 8 at 80-85M, 0 / 8 at 95M; first run 32 / 0 at 40M, 8 / 20 at 70M). The pursuit-bot wins stay at 180-195 of 200 in both runs, so that group does not carry the drift.
- Backtest on the second run's scores (no rollback effect after a trigger): threshold 5 never triggers, 4 at 80M and 95M, 3 and 2 at 80M, 90M and 100M, 1.5 at 40M too. The first trigger at 80M would have rolled back to 70M, away from the best E22 snapshot of the run (80M, 76%).

**Verdict:** hypothesis not supported, not disproved. Criteria for the end model of the second run: E22 win >= 70% only for `rollback_best` (72%, n = 50, +-12), not for the final (64%) or the pooled value (61.9%); E22 timeouts < 12% not met (20 / 18%); bot timeouts < 8% met (3 / 3.5%). The condition for disproof (most stuck points use up their three rollbacks) was not reached because the second run never triggered; the first run's rollbacks did not help. The result against Exp 24.7 is a tie within noise (E22 win 61.9 against 61.1, 70M..95M 68.0 against 67.4), with fewer timeouts (18 against 24) and slightly more bot wins (186 against 178).

**Next (Exp 24.8.3, to be designed):** threshold 5 -> 2 (the user's wish; the rule is then at the noise level of the score: plateau scores spread 62-70), and a broader evaluation score that sees the E22 side without using E22@100: two held-out frozen RL opponents (S6@65M of Exp 24.6, the 85M snapshot of Exp 24.7; never in the league pool), 150 episodes per opponent and start set (100 before), the defensive-start groups weighted 1.5 against 1 for the others (decided 2026-11-24 after 2 and 3 were discussed; passivity in the defensive starts is the drift the score sees, but its correlation with the E22 win is +0.68 in the first run and -0.12 in the second).


### Exp 24.8.3: the rollback with a broader evaluation score and threshold 2 (`exp24_8_3_stage1_4_rollback_holdout`)

**Status:** finished and evaluated 2026-11-25: the method is worth pursuing, its evaluation has to be made more realistic (see Verdict). Designed with the user 2026-11-24, code and tests done (`test_rollback_runner.py` 13, `test_rollback_policy.py` 12). The held-out policies must be copied into `eval_pool/targets/` first (see Run).

**Why:** Exp 24.8's score (win % - timeout % over the Stage 1.2 start policy and the two pursuit bots) does not follow the E22@100 side: over the slices its correlation with the E22 win is 0.18 (second run) and 0.43 (first run); 80M and 95M were judged bad and have 76% and 70% against E22@100, 55M passed with 42%. The first run's rollbacks did not stop the drift against E22 (win 50% and timeouts 26% from 70M); the second run never triggered (threshold 5). The only drift the score sees, passivity in the defensive starts, did not move the E22 win in the second run (correlation -0.12; +0.68 in the first).

**Changes against Exp 24.8** (league, rollback rules and everything else unchanged):
1. threshold 5 -> 2 (reference still the mean of the best three good scores, two bad evals in a row trigger);
2. two held-out frozen RL opponents in the evaluation, never in the league pool and not E22@100: `S6@65M` (Exp 24.6's best snapshot) and `E24.7@85M`;
3. 150 episodes per opponent and start set (100);
4. score = weighted mean of win % - timeout % over: S1.2 start policy / pure pursuit / lead pursuit / each held-out opponent, each in an equal group (random + neutral; the bots with the offensive starts too; weight 1) and a defensive-start group (weight 1.5); weight 12.5 in all. Offensive starts against RL opponents are not played. ~2550 episodes per evaluation (24.8: ~1100), ~220 s, a slice ~11 min, 20 slices ~3.9 h.
Computed noise of the score ~1.05 (24.8: ~1.4); `ROLLBACK_DESIGN.md` section 10.

**Hypothesis:** with held-out RL opponents in the score the triggers follow the drift against E22@100: over the slices of the run the correlation of the score with the E22@100 equal-start win in Eval X3 is at least 0.4 (24.8: 0.18 and 0.43), and the model the run ends with (`rollback_best.pt` and the final) beats E22@100 from equal starts in at least 70% of the Eval X3 episodes (24.7: 61% pooled over 30M..95M, 24.8 second run: 62%; the best snapshot 72%) with E22@100 timeouts below 12% (24.7: 24%, 24.8: 18%) and pursuit-bot timeouts below 8%. Disproved if the correlation stays below 0.4, or the triggers fall on good E22 snapshots (false alarms of threshold 2 at the noise level of the score move the run away from them without a gain), or most stuck points use up all three rollbacks. Risks: the defensive weight bets on passivity in the defensive starts mattering for E22@100 (it did in the first 24.8 run, not in the second); with a total weight of 12.5 the equal-start held-out groups carry only 2/12.5 of the score; several false alarms are expected (about one per 11 slices).

**Run:** copy the two held-out policies on the cluster (`eval_pool/targets/holdout_s6_65M.pt`, `holdout_e24_7_85M.pt`), run `slurm_rollback.sh` with `STAGE=exp24_8_3_stage1_4_rollback_holdout`, `SEED=100` (2 x 8 h jobs if it runs to the 300M-step cap); then Eval X3 of the run (`slurm_eval_exp24_4.sh`, 2 minutes) and the correlation of the log scores with the E22@100 win per snapshot.

**Results (run finished 2026-11-25).** Jobs 570496 (7 h 37 min, stopped for lack of time) and 570633 (the last slice, 9 min); seed 100; 49 slices trained (of the 60 cap), 14 rollbacks, 1 forced continuation, 32 of 49 evaluations judged bad. Scores on the final path 39.2..49.2. The score picked `rollback_best.pt` = 50M (a5 s10, 49.24); the last slice scored 48.93. Eval X3: `eval_results/x3/exp24_8_3_ckpt_select.{json,md}` (same protocol and seed as the tables above).

| Eval X3, pooled over the snapshots | 24.7 | 24.6 | 24.8 old rules | 24.8 fixed rules | 24.8.3 |
|---|---|---|---|---|---|
| 30M..95M E22@100 equal-start win % | 61.1 | 61.4 | 55.0 | 61.9 | 60.3 |
| 30M..95M E22@100 defeat % | 14.6 | 24.0 | 20.6 | 19.7 | 25.4 |
| 30M..95M E22@100 timeout % | 23.9 | 14.4 | 24.3 | 18.0 | 13.7 |
| 30M..95M bots won (of 200) | 178 | 193 | 186.3 | 185.6 | 194.3 |
| 70M..95M E22@100 win / timeout % | 67.4 (70M..final) / - | - | 50.0 / 26.0 | 68.0 / 15.7 | 66.3 / 13.0 |

| Model of 24.8.3 | E22@100 equal starts W / L / T % (n = 50) | bots won / timeouts (of 200) | vs S1.2 start, equal starts W % |
|---|---|---|---|
| `rollback_best` (50M) | 38 / 32 / 30 | 197 / 2 | 94 |
| 75M | 78 / 16 / 6 | 196 / 2 | 98 |
| 90M | 78 / 16 / 6 | 193 / 6 | 94 |
| final (100M) | 80 / 14 / 6 | 194 / 1 | 96 |

Against E22@100 the defensive starts are won 0% from 55M on (4% at most before), as in the earlier runs.

**Slice signals against E22@100** (final path, the slice's rollback evaluation against the Eval X3 equal-start win % of the same snapshot; Pearson r; E22 side n = 50 per snapshot, about +-7 points):

| signal | all 20 slices | 30M..100M (15) | all 20, training step partialled out |
|---|---|---|---|
| training step alone | +0.59 | +0.43 | - |
| score | +0.42 | +0.08 | +0.11 |
| held-out win % (both groups of both opponents, weighted) | +0.64 | +0.51 | +0.47 |
| the non-held-out groups (win - timeout) | +0.05 | -0.40 | |
| S1.2 start, defensive starts (win - timeout) | -0.16 | -0.38 | |
| lead pursuit, defensive starts | -0.37 | -0.38 | |

Choosing the final-path snapshot by the held-out win would have taken 100M (80 / 14 / 6); the score took 50M (38 / 32 / 30). This is read after the run among many composites: a lead to test on other data, not a result.

**Reading:**
- The weak part is the score, here as a model selector: the 50M it chose is the worst snapshot of the path by E22@100 (38%, under the 40% of 5M), 42 points of equal-start win below the final, while the two scores differ by 0.3 (noise ~1).
- The correlation over all 20 slices is 0.42, but it is the common rise with training: 0.08 from 30M on, 0.11 with the step partialled out.
- The defensive-start groups, weighted 1.5, correlate negatively with the E22@100 win (the S1.2, lead pursuit and held-out ones); the weighting worked against the goal. The held-out equal starts, 2 of the 12.5 weight, carry what signal there is.
- Whether the triggers fell on good snapshots cannot be tested: Eval X3 covers the final path only (3 bad slices of 15 from 30M on: E22 win 61.3 against 61.7 for the 12 good ones, no separation). With 32 of 49 evaluations bad, threshold 2 against a reference of ~48.7 sits inside the run-to-run spread of one slice (35.5..48.4 at step 18 over three attempts), so the rule mostly kept the highest-scoring continuation.
- The run itself ends well: final 80% win and 6% timeouts against E22@100, above the finals of 24.7 (74%) and 24.8 (64%) and level with 24.4b (82%, which won only 162 of 200 against the bots), and the most bot wins pooled of the five runs in the table (194.3). One seed, and one snapshot of n = 50; the pooled E22 win (60.3) is level with 24.7 and 24.8, with more defeats and fewer timeouts. Nothing here shows that the rollbacks caused it.

**Verdict (the user's reading, 2026-11-25): this method can pay off for us, but the evaluation has to be made more realistic.** The sliced run with rollbacks ends well (final 80% win / 6% timeouts against E22@100, 194 of 200 against the bots, no late collapse); what did not work is the score that judges the slices, so the next step is the evaluation, not dropping the method. One seed: that the rollbacks caused the good end is not shown.

Against the hypothesis as written before the run, it is not supported: the correlation reaches 0.4 only in the literal all-slices reading (0.42) and not beyond the training trend; `rollback_best.pt` misses the end-model criteria (E22 win 38%, timeouts 30%), the final meets them (80%, 6%, bot timeouts 0.5%). Of the disproof conditions: half of the six stuck points used all three rollbacks (not "most"); the false-alarm condition could not be tested.

### Comparison across Exp 24.4 .. 24.8.3 (Eval X3, added 2026-11-25)

Same protocol for every row (area rule, 50 ft, 25 paired episodes per opponent and start set, seed 20261017), one training run per row. Computed from `eval_results/{exp24_4,exp24_5,exp24_6,exp24_6_2,exp24_6_3,exp24_7}_ckpt_select.json` and `eval_results/x3/*.json`. Blocks pool the snapshots in the range (the last one includes the final policy); "30M..final" here includes the final, unlike the 30M..95M tables of the single entries.

**Against E22@100, equal starts: win / loss / timeout %** (50 episodes per snapshot):

| run | 5M..25M | 30M..50M | 55M..75M | 80M..final | 30M..final | final model |
|---|---|---|---|---|---|---|
| 24.4a | 58 / 20 / 21 | 71 / 11 / 18 | 58 / 14 / 28 | 60 / 16 / 24 | 63 / 14 / 23 | 68 / 6 / 26 |
| 24.4b | 52 / 26 / 21 | 66 / 17 / 16 | 72 / 7 / 21 | 77 / 8 / 14 | 72 / 11 / 17 | 82 / 10 / 6 |
| 24.4c | 62 / 19 / 20 | 36 / 24 / 40 | 36 / 28 / 36 | 36 / 32 / 31 | 36 / 28 / 35 | 36 / 36 / 26 |
| 24.5a | 55 / 25 / 20 | 65 / 15 / 20 | 62 / 23 / 15 | 48 / 23 / 28 | 59 / 20 / 21 | 42 / 28 / 28 |
| 24.5b | 52 / 35 / 14 | 64 / 23 / 13 | 58 / 17 / 25 | 62 / 15 / 22 | 62 / 18 / 20 | 70 / 12 / 18 |
| 24.6 | 49 / 31 / 20 | 53 / 28 / 18 | 66 / 23 / 11 | 62 / 21 / 17 | 60 / 24 / 16 | 44 / 24 / 32 |
| 24.6.2 | 48 / 32 / 20 | 61 / 20 / 19 | 57 / 20 / 22 | 55 / 24 / 20 | 58 / 21 / 20 | 48 / 22 / 30 |
| 24.6.3 | 58 / 30 / 12 | 52 / 30 / 18 | 57 / 24 / 18 | 66 / 14 / 19 | 58 / 23 / 18 | 64 / 16 / 18 |
| 24.7 | 57 / 33 / 10 | 60 / 15 / 24 | 56 / 17 / 27 | 70 / 12 / 18 | 62 / 15 / 23 | 74 / 14 / 12 |
| 24.8 old rules | 49 / 32 / 18 | 62 / 17 / 20 | 48 / 24 / 28 | 57 / 17 / 26 | 56 / 19 / 25 | 64 / 4 / 32 |
| 24.8 fixed rules | 55 / 30 / 15 | 58 / 23 / 18 | 60 / 20 / 20 | 68 / 15 / 16 | 62 / 19 / 18 | 64 / 16 / 18 |
| 24.8.3 | 50 / 40 / 9 | 56 / 28 / 14 | 62 / 26 / 12 | 67 / 20 / 13 | 62 / 25 / 13 | 80 / 14 / 6 |

**Against the two pursuit bots: episodes won of 200 per snapshot** (all start sets; mean over the block):

| run | 5M..25M | 30M..50M | 55M..75M | 80M..final | 30M..final | final model |
|---|---|---|---|---|---|---|
| 24.4a | 192 | 184 | 157 | 171 | 170 | 181 |
| 24.4b | 190 | 188 | 176 | 160 | 174 | 162 |
| 24.4c | 188 | 166 | 174 | 170 | 170 | 168 |
| 24.5a | 177 | 183 | 173 | 171 | 175 | 182 |
| 24.5b | 188 | 185 | 177 | 168 | 177 | 155 |
| 24.6 | 191 | 196 | 194 | 189 | 193 | 196 |
| 24.6.2 | 194 | 197 | 186 | 191 | 191 | 193 |
| 24.6.3 | 194 | 185 | 190 | 186 | 187 | 181 |
| 24.7 | 185 | 177 | 176 | 182 | 178 | 182 |
| 24.8 old rules | 190 | 192 | 185 | 182 | 186 | 186 |
| 24.8 fixed rules | 191 | 185 | 188 | 185 | 186 | 191 |
| 24.8.3 | 191 | 194 | 195 | 194 | 194 | 194 |

Exp 24.3 (uniform self-play, the run before 24.4) is not in these tables: its snapshot grid is not on the local disk. Recorded points, other seeds, not directly comparable: 50M against E22@100 about 72% win / 12% loss from equal starts and 184 of 200 against the bots; final 161 of 200 against the bots (37 timeouts). Exp 24.2 and older used other kill rules and are not comparable. The Stage 1.2 final all runs start from: E22@100 30 / 64 / 4, bots 189 of 200.

**Reading:** 24.4b has the best E22@100 average (72% win) but loses bot wins over training (190 -> 160); 24.8.3 has the most bot wins (194, no decline), the fewest E22@100 timeouts (13%), a higher loss share (25%), a win average level with 24.7 and 24.8 fixed rules (62%) and the second best final model (80%, after 24.4b 82%). One seed per row; the three 24.8 / 24.8.3-line runs spread 56..62 in the win average, so differences of this size are not evidence.


### Exp 26: a target-assigning commander over the frozen T4, NvN up to 10 a side (`commander/configs/exp26_{transformer,deepsets}.yaml`)

**Status:** designed with the user 2026-11-23 (SIU line of META_POLICY_DESIGN.md: target assignment only, no formation / navigation tasks); code in `tasks/dogfight_sf_scratch/commander/` (`env.py`, `model.py`, `train.py`, `test_commander.py`); local tests and a 3.6k-decision smoke run pass. Submitted 2026-11-24 on UHEM `cpu2dq` (128 cores each, 16 h limit, `commander/slurm_commander.sh`): worktree `~/fighter-rl-exp26` @ `4594f89`, jobs 569754 (`exp26_transformer`) and 569755 (`exp26_deepsets`), run dirs `tasks/dogfight_sf_scratch/commander/train_dir/exp26_{transformer,deepsets}`; checkpoints copied into the worktree's `eval_pool/targets/` (T4 / T3 finals from `~/fighter-rl-exp25`, E24.3@50M, and exp25_team_t1's anchors). Waiting in the queue at submission (no idle node).

**Setup:**
- `CommanderEnv`: one Sample Factory agent per TeamDogfightEnv. Every 15 env steps (1 s) it gives every blue a target (gymnasium Tuple of 10 Discrete(10)); the blues fly the frozen Exp 25 T4 (deterministic) at their targets; a blue whose chosen red is not alive goes for its nearest living enemy. Reds: one red team per episode, uniform over T4 and T3 (team-trained, loaded as is, they see their teammates), E24.3@50M (1v1 anchor, team inputs zeroed) and the Exp 24.1 bot mix; the reds keep the rule-based assigner.
- Sizes: each side drawn independently, 1-6 with p 0.8, else 7-10 (up to 10v10). Starts: Exp 25's mix (formation 40 / pairs 40 / energy 20) with the tactical formations (flights of 2-4 in combat spread), Exp 24.3 / 25 rules (presented-area kill counter, no lock, 200 ft swept collisions, 150 kft out of bounds).
- Observation: 10 + 10 aircraft tokens (team, alive, position and heading in the living blues' centroid / mean-heading frame, altitude, pitch, roll, speed, energy) and 10 x 10 (blue, red) pair features (distance, both nose angles, closure, altitude difference, current-target flag, number of blues on the red, both kill counters), plus masks.
- Models (same inputs, same heads): transformer (token embedding, 2 pre-LN self-attention layers, d 64, 4 heads, 93.5k parameters) and DeepSets (shared per-token MLP, masked mean + max team pools, 63.6k). Pointer head MLP([h_blue, h_red, pair]) -> logits, dead / absent reds masked; value from the pooled blues and reds. Both permutation-equivariant (tested) and independent of N and M.
- Reward: +1 per red lost, -1 per blue lost (shot, crash or collision), +2 win, -2 loss, -1 timeout.
- PPO (Sample Factory, synchronous): 256 envs x 64 decisions per update, batch 4096, 4 epochs, lr 3e-4, gamma 0.995 (per 1 s decision), GAE 0.95, entropy 0.003, 10M decisions per run.

**Hypothesis:** a learnt target assignment beats the rule-based one (nearest / most threatening / random, re-drawn every 10-20 s) with the same aircraft skill:
- (a) with T4 flying and the same paired starts, the commander's win rate is >= 5 points above the rule-based assigner's over the same red teams and sizes (eval_team-style, up to 10v10), the largest gain in the even and outnumbered scenarios;
- (b) the transformer beats DeepSets (relational attention matters) by a margin beyond the noise;
- (c) both generalise across sizes: no collapse at the large sizes (7-10, 20% of training) relative to the rule-based assigner.
Disproved if the commander does not beat the rule-based assigner by more than the noise, or if the gain comes only from the blind red teams (E24.3@50M, bots), not from T4 / T3.

**Risks:** (a) 1 s decisions and target switches reset the low level's target history (the commander may learn to hold targets, or may churn); (b) the blind reds (E24.3@50M, bots) leave the Exp 25 collision exploit open; (c) 10v10 is ~5x the cost of 3v3: 10M decisions may take ~8-10 h per run; (d) gamma 0.995 per 1 s may still be short for 2-7 min episodes.

**Evaluation plan:** eval_team extended to a commander target (and the rule-based assigner as baseline, both over T4), every red team, sizes 1v1-10v10 and beyond 10 a side (generalisation), paired starts; per red team, so the blind-red exploit is read apart.

### Exp 24.9: randomised start geometry; five league arms (`exp24_9{a,b,c,d,e}`)

**Status:** run and evaluated 2026-11-27 / 28 (jobs 574177-574181, all completed); hypothesis not supported (see Verdict). Designed with the user 2026-11-27, `test_ic_geometry.py` 7.

**Why:** the fixed defensive start (opponent about 7300 ft dead astern, nose within 15 deg) is close to decided against a strong opponent: the 24.8.3 final loses 24 of 25 of them to E22@100 (1 crash) and wins 25 of 25 from the mirror position; 40% of the training starts since 24.6 were defensive. A local probe (2026-11-27, 40 episodes per cell, finals of 24.4b / 24.7) showed that range matters most: the defender's losses against E22@100 go from 95-98% at 7300 ft to 30-32% at 14600 ft; turning the attacker's nose 30-60 deg off changes little.

**Starts** (new config key `ic_geometry`, env argument; None = the old geometry, step for step the one before):

| | before | Exp 24.9 |
|---|---|---|
| offensive / defensive range | 7300 ft | U(7000, 20000) ft |
| neutral range | 14600 ft | U(10000, 20000) ft |
| heading error of each aircraft | +-15 deg | +-20 deg |
| position angle (opponent off our six / twelve o'clock) | 0 | +-30 deg |
| mix random / offensive / neutral / defensive | 35 / 10 / 15 / 40 (since 24.6) | 35 / 15 / 25 / 25 |

Random starts, altitude and speed spread are unchanged. First check (24.7 final against E22@100, 40 episodes): from the new defensive starts 18 wins / 16 defeats / 5 timeouts (old: 0 / 38 / 1).

**Arms** (all: Stage 1.2 final start, 100M steps, bot layer 25%, no anchor, seed 0, one run each):

| arm | PFSP | switching | rollback |
|---|---|---|---|
| `exp24_9a_stage1_4_plain` | - | - | - |
| `exp24_9b_stage1_4_pfsp` | yes | - | - |
| `exp24_9c_stage1_4_switch` | - | yes | - |
| `exp24_9d_stage1_4_pfsp_switch` | yes | yes | - |
| `exp24_9e_stage1_4_pfsp_switch_rollback` | yes | yes | yes |

24.9e: the rules of 24.8.3 (threshold 2, 150 episodes, defensive weight 1.5), scored on the new starts (`eval_config: exp24_9_eval_wide`) with the finals of 24.4b and 24.7 as held-out opponents.

**Final evaluation** (`slurm_eval_exp24_9.sh`, one job per arm): every snapshot against E22@100 (the judge), the finals of 24.4b, 24.7, 24.8.3, the Stage 1.2 final and the two pursuit bots, 50 paired episodes per (opponent, start set), twice: old fixed starts (`exp24_3_stage1_4_stage4`) and new starts (`exp24_9_eval_wide`); results in `eval_results/x4/`.

**Hypothesis:** PFSP, switching or the rollbacks each add something over the plain league: measured with the same final evaluation, an arm beats 24.9a by more than 5 points of equal-start win against E22@100 or ends without the late decline 24.9a shows. Side question of the geometry: with starts that can be played, the defensive win share against E22@100 on the new starts rises over training, without the equal-start win on the old starts falling below the 24.8.3 level (62% pooled, 80% final). Disproved if no arm differs from 24.9a by more than 5 points, or the defensive wins do not rise.

**Limits:** one seed per arm (the user's choice): run-to-run differences of 5-10 points were seen before, so only large effects can be read. The start point (Stage 1.2 final) was trained on the old starts. 24.4b and 24.7 are also in 24.9e's score: judge it on the E22@100 and 24.8.3 columns. 24.9 changes the starts and the mix together, so a difference to the earlier runs cannot be assigned to one of them.

**Results** (`eval_results/x4/exp24_9_{A..E}_{old,wide}.{json,md}`, curves `exp24_9_curves.png`; 50 paired episodes per cell, so 100 equal-start episodes per snapshot and opponent; one seed per arm). 24.9e trained 22 slices, 4 judged bad, 1 rollback (at 100M, back to 90M), 3 h 41 min against ~1 h 36 min for the others.

E22@100, equal starts, win / loss / timeout %:

| arm | old starts, 30M..final | old, 80M..final | old, final | new starts, 30M..final | new, final |
|---|---|---|---|---|---|
| a plain | 67 / 13 / 20 | 67 / 16 / 17 | 67 / 15 / 18 | 66 / 14 / 21 | 63 / 14 / 23 |
| b PFSP | 55 / 25 / 19 | 63 / 23 / 14 | 75 / 13 / 12 | 57 / 23 / 20 | 76 / 13 / 11 |
| c switching | 68 / 11 / 20 | 67 / 9 / 23 | 77 / 9 / 12 | 67 / 12 / 21 | 73 / 10 / 15 |
| d PFSP + switching | 61 / 13 / 25 | 65 / 8 / 27 | 64 / 10 / 26 | 63 / 14 / 23 | 70 / 8 / 22 |
| e + rollback | 63 / 15 / 21 | 67 / 13 / 20 | 65 / 10 / 23 | 65 / 14 / 21 | 66 / 13 / 20 |

Equal-start win %, new starts, 30M..final / final:

| arm | 24.8.3 final | 24.4b final | 24.7 final | pursuit bots (all starts, 30M..final) |
|---|---|---|---|---|
| a plain | 23 / 40 | 20 / 39 | 25 / 49 | 95.6 |
| b PFSP | 19 / 31 | 24 / 46 | 27 / 46 | 92.8 |
| c switching | 16 / 31 | 13 / 33 | 21 / 45 | 93.6 |
| d PFSP + switching | 16 / 17 | 11 / 13 | 19 / 33 | 95.1 |
| e + rollback | 16 / 26 | 16 / 28 | 19 / 35 | 94.8 |

Defensive starts, win %, 30M..final: against E22@100 on the new starts a 29, b 24, c 29, d 28, e 25, flat over training (a: 24% at 5M, 30% at the final); on the old starts 1-3% in every arm. Against the 24.8.3 final on the new starts 4-7%.

**Reading:**
- No arm beats the plain league by more than 5 points of E22@100 win pooled (c +1 on the old starts, the others lower) and the plain arm shows no late decline (90M 80%, final 67%, single snapshots of +-5). Final-snapshot differences (c 77, b 75, a 67) are within the snapshot-to-snapshot swing of one run.
- PFSP alone is 12 points below the plain arm from 30M..final on E22@100 (it catches up in the last two snapshots); against the held-out finals it is level.
- Against the other opponents the plain arm is the best or level; d (PFSP + switching) is the weakest at the final.
- None of the five finals beats the 24.8.3 final head to head (a 40 / 43 and the others 17..31 against 53..73 for it), although it was trained on the fixed starts and the match is played on the new ones.
- The playable defensive starts did not teach the defence: the defensive win share against E22@100 does not rise over training.
- Rollback: it acted once, at the very end, so e against d is run-to-run variation, not an effect of rollbacks (E22 pooled 63 / 61, final 65 / 64; bots 80M..final 96 / 90). The score tracked E22@100 this time (r 0.74 over the path, 0.4-0.6 with the step partialled out; 24.8.3: 0.42 and 0.11) and `rollback_best` (90M: 72% E22, 35% against 24.8.3) is better than the e final (65%, 26%); it did not follow the 24.8.3 column beyond the trend.
- Against the earlier runs on the same old starts (25 episodes then): E22@100 pooled 24.8.3 62 / 25 / 13, 24.4b 72 / 11 / 17; arms a and c 67-68 with fewer losses and more timeouts (20). Final snapshots 64-77 against 80 for 24.8.3; pursuit bots 89-93% against 97% (24.8.3).

**Verdict:** not supported. PFSP, switching and the rollbacks add nothing measurable over the plain league at one seed, and the side hypothesis fails: the defensive win share does not rise on playable starts, so the harsh fixed start alone does not explain why the defence is not learnt (one run per arm, 100M steps). The strongest model remains the 24.8.3 final.

**Pursuit bots per scenario and per 5M** (`eval_results/x4/exp24_9_bots_{old,wide}.png`): random, neutral and offensive starts are won almost everywhere; the weak cell is the old fixed defensive start against `lead_pursuit`, where a late decline does show, which the E22@100 reading above misses: a goes from 72-78% (25M..45M) to 22-46% from 60M, b falls to 10-28% at 65M..80M (final 68%), c to 16-28% from 85M (final 28%); d (final 54%) and e (90% at 90M, final 54%) hold longer. On the new starts the same cell stays flat (a 72-96% from 20M). Not won there means timeout, hardly ever defeat. So "no late decline in the plain arm" holds for E22@100 only; d and e are ahead of a on this one cell (pooled 30M..final: 67, 69 against 49), which the pre-registered criterion (E22@100 win) does not count.

### Exp 24.9f: the rollback arm with threshold 0 (`exp24_9f_stage1_4_pfsp_switch_rollback_t0`)

**Status:** run 2026-11-28 / 29 (job 575454, 6 h 24 min) and evaluated; hypothesis supported at one seed (see Verdict).

**Change against 24.9e:** rollback threshold 2 -> 0 (a score below the reference is bad, an equal one is good; `rollback_policy.py` now accepts 0), `max_total_steps` 300M -> 500M so that frequent rollbacks do not end the run before 100M. League, starts, score (new starts only, defensive weight 1.5), held-out opponents and seed 0 unchanged. No separate control run (the user's choice): 24.9e rolled back once, at 100M, and stands for the run without rollbacks up to 95M.

**Hypothesis:** keeping only the slices that do not fall below the reference gives a better run: in the final evaluation (`slurm_eval_exp24_9.sh`) 24.9f beats 24.9e by more than 5 points of equal-start win against E22@100 pooled over 30M..final (old starts, 24.9e: 63%; new starts: 65%) or with the final model (65% / 66%), without losing on the pursuit bots. Disproved if it stays within 5 points or the budget runs out before 100M. One seed: a difference between e and f also contains run-to-run variation.

**Risks:** the reference never falls, so a lucky high score can make every later slice bad; the run may take two or three 8 h jobs.

**Run:** 41 slices (24.9e: 22), 24 evaluations bad, 10 rollbacks, 1 forced continuation (from a6 s13), 100M reached inside the 500M budget. Final score 50.8 = the best of the path, so `rollback_best` is the final. Of the rollbacks that got past the stuck step: 2 of 5 without a log_std raise, 1 of 3 with +0.2, 1 of 2 with +0.4; the raise moves aileron and elevator only (throttle and rudder are already wider than the -0.6 cap).

**Results** (`eval_results/x4/exp24_9_F_{old,wide}`, curves `exp24_9f_curves.png`; same protocol and arms as 24.9). E22@100 equal starts, win / loss / timeout %:

| arm | old, 30M..final | old, 80M..final | old, final | new, 30M..final | new, final |
|---|---|---|---|---|---|
| a plain | 67 / 13 / 20 | 67 / 16 / 17 | 67 / 15 / 18 | 66 / 14 / 21 | 63 / 14 / 23 |
| d PFSP + switching | 61 / 13 / 25 | 65 / 8 / 27 | 64 / 10 / 26 | 63 / 14 / 23 | 70 / 8 / 22 |
| e rollback, threshold 2 | 63 / 15 / 21 | 67 / 13 / 20 | 65 / 10 / 23 | 65 / 14 / 21 | 66 / 13 / 20 |
| f rollback, threshold 0 | 70 / 13 / 17 | 78 / 11 / 11 | 84 / 8 / 8 | 71 / 11 / 17 | 82 / 5 / 13 |

| final model | 24.8.3 final W / L (old; new) | 24.4b final | 24.7 final | defensive vs E22, new, 30M..final W % | pursuit bots, 30M..final W % (old) |
|---|---|---|---|---|---|
| a | 42 / 41; 40 / 43 | 39 / 37; 39 / 44 | 48 / 24; 49 / 21 | 29 | 91.0 |
| e | 26 / 55; 26 / 53 | 23 / 47; 28 / 45 | 31 / 29; 35 / 31 | 25 | 93.2 |
| f | 43 / 50; 42 / 51 | 50 / 30; 38 / 40 | 63 / 20; 58 / 24 | 38 | 94.9 |

**Reading:**
- Against E22@100 (never used for a decision) f is ahead of e by 7 (old) / 6 (new) points pooled and 19 / 16 at the final, with fewer timeouts; 80%+ at the final and 71..84% over the last five snapshots. The final's 84% is the highest of the series (24.4b 82%, 24.8.3 80%, those measured with 25 episodes).
- Against the plain arm the pooled gain is smaller (+3 old, +5 new); the clear difference is in the late snapshots.
- f's final still does not beat the 24.8.3 final head to head (43 / 50). Its good numbers against 24.4b and 24.7 are not independent: both are in the score f was selected by.
- The late decline against lead pursuit from the old defensive start is still there (86% at 65M, 40% at 95M, 66% at the final).
- The score correlates 0.8 with the E22@100 win over the path, but 0.0 / 0.1 once the training step is taken out (e: 0.4); against 24.8.3 it is -0.6 with the step taken out.
- Run-to-run variation is large: before the first rollback e and f had the same settings and scored 27.5 / 33.4 at 5M and 29.3 / 24.6 at 10M. f also trained nearly twice as many slices.

**Verdict:** supported at one seed: f beats 24.9e by more than 5 points on E22@100 without losing on the bots. Not yet shown: that this is the strict threshold and not the run's luck or the extra compute (a second seed of f, and a comparison at equal compute, would tell).

### Exp 24.9 özeti: altı kol (a..f)

Değerler win / yenilgi / timeout %; tek seed; final eval, hücre başına 50 maç; "eşit" = rastgele + nötr.

**Yeni (rastgele) başlangıçlar, asıl ölçü:**

| kol | E22 eşit, 30M..final | E22 eşit, son model | 24.8.3 finaline karşı eşit, son model | 24.8.3 finaline karşı dört senaryo, son model | E22 savunmadan win %, 30M..final | takipçi bot win %, 30M..final |
|---|---|---|---|---|---|---|
| a sade | 66 / 14 / 21 | 63 / 14 / 23 | 40 / 43 / 17 | 45 / 42 / 12 | 29 | 96 |
| b PFSP | 57 / 23 / 20 | 76 / 13 / 11 | 31 / 57 / 12 | 40 / 50 / 10 | 24 | 93 |
| c switching | 67 / 12 / 21 | 73 / 12 / 15 | 31 / 53 / 16 | 39 / 48 / 14 | 29 | 94 |
| d PFSP + switching | 63 / 14 / 23 | 70 / 8 / 22 | 17 / 73 / 10 | 26 / 60 / 13 | 28 | 95 |
| e + rollback, eşik 2 | 65 / 14 / 21 | 66 / 14 / 20 | 26 / 53 / 21 | 38 / 48 / 14 | 25 | 95 |
| f + rollback, eşik 0 | 71 / 11 / 17 | 82 / 5 / 13 | 42 / 51 / 7 | 46 / 48 / 6 | 38 | 97 |

**Eski (sabit) başlangıçlar, önceki koşularla kıyas için:**

| kol | E22 eşit, 30M..final | E22 eşit, son model | 24.8.3 finaline karşı eşit, son model | 24.8.3 finaline karşı dört senaryo, son model | E22 savunmadan win %, 30M..final | takipçi bot win %, 30M..final |
|---|---|---|---|---|---|---|
| a sade | 67 / 13 / 20 | 67 / 15 / 18 | 42 / 41 / 17 | 46 / 46 / 8 | 2 | 91 |
| b PFSP | 55 / 25 / 19 | 75 / 13 / 12 | 42 / 50 / 8 | 46 / 50 / 4 | 1 | 91 |
| c switching | 68 / 11 / 20 | 77 / 11 / 12 | 29 / 57 / 14 | 40 / 54 / 7 | 3 | 89 |
| d PFSP + switching | 61 / 13 / 25 | 64 / 10 / 26 | 20 / 69 / 11 | 34 / 61 / 6 | 2 | 93 |
| e + rollback, eşik 2 | 63 / 15 / 21 | 65 / 12 / 23 | 26 / 55 / 19 | 38 / 53 / 10 | 3 | 93 |
| f + rollback, eşik 0 | 70 / 13 / 17 | 84 / 8 / 8 | 43 / 50 / 7 | 46 / 50 / 4 | 1 | 95 |

Sonuç: f, E22'ye karşı en iyisi (son model %82 yeni, %84 eski); 24.8.3 finaliyle başa baş; diğer beş kol arasında belirgin fark yok. İkinci seed koşulmadı.

### Exp 24.9: Han ve AMLB (lig dışı rakipler), altı kol, her 5M

`external_eval.py` / `slurm_eval_external.sh` (job 576137); area kuralı, 50 ft, yeni geometri; model başına Han 320 (8 varyant x 5 başlangıç x 8), AMLB 150. Dosyalar `eval_results/x5/`, grafik `exp24_9_han_curves.png`. Değerler win / yenilgi / timeout % (kalanı çarpışma); yenilgilerin neredeyse tamamı kendi çakılmamız (Han bizi 39.040 maçın %0.1'inde vurdu).

| model | Han, 30M..final | Han, son model | Han rastgele başlangıç, 30M..final | AMLB, 30M..final |
|---|---|---|---|---|
| a sade | 87 / 2 / 8 | 92 / 1 / 4 | 86 / 1 / 8 | 99 / 0 / 1 |
| b PFSP | 82 / 2 / 13 | 85 / 0 / 15 | 81 / 3 / 11 | 99 / 0 / 0 |
| c switching | 87 / 2 / 9 | 88 / 0 / 10 | 86 / 1 / 8 | 100 / 0 / 0 |
| d PFSP + switching | 93 / 0 / 6 | 94 / 1 / 4 | 96 / 0 / 3 | 99 / 0 / 1 |
| e rollback, eşik 2 | 86 / 2 / 9 | 90 / 0 / 5 | 82 / 0 / 10 | 99 / 0 / 1 |
| f rollback, eşik 0 | 89 / 1 / 9 | 84 / 0 / 14 | 86 / 3 / 9 | 98 / 0 / 1 |
| E22@100 | 73 / 0 / 24 | | 69 / 0 / 31 | 98 / 1 / 1 |
| 24.8.3 final | 71 / 2 / 25 | | 34 / 3 / 50 | 99 / 1 / 0 |

- AMLB doymuş (%97-100): modelleri ayırmıyor.
- Han'a karşı altı kolun hepsi E22 ve 24.8.3 finalinden iyi, timeout'ları yarıdan az. Rastgele başlangıç geometriden etkilenmiyor; orada da fark var (24.8.3: %34 win).
- f'nin E22'deki üstünlüğü Han'da görünmüyor: ortalamada d önde (93), f'nin son modeli finallerin en düşüğü (84). d ise E22 ve 24.8.3 karşısında zayıftı: kol sıralaması rakibe göre değişiyor.
- Tek seed.

### Diagnosis of the plateau (2026-11-29, no training)

Question: why does every league variant stop at about the same level? Measured on finished runs (scratch scripts, not in the repo). The local matches, training curves and cross-play use runs up to Exp 24.7: the 24.9 policies are not on the local disk.

- **Discounting (strongest candidate).** Every training config uses `gamma` 0.99 at 15 Hz. A +-300 outcome t seconds ahead is worth 141 (5 s), 66 (10 s), 15 (20 s), 3 (30 s). 360 local matches (24.7 final against E22@100, the Stage 1.2 final and itself, sampled actions, new start geometry; median length 21 s, 25% longer than 71 s): undiscounted a defeat totals -583 and a timeout -603 (priced as equal, Exp 24.1); discounted from the first step -74 against -30. Defensive starts, discounted from the first step, win / timeout / defeat: -39 / -55 / -77 (n = 16 / 19 / 51), at 0.999 29 / -360 / -394. A rough reading: giving up the run-down-the-clock line for a counter-attack pays only above ~57% success at 0.99, ~8% at 0.999.
- Training logs (24.4a, 24.4b, 24.6, 24.7): timeouts in defensive starts rise from 2-4% at 5M to 24-55% later.
- Final evaluation of 24.9 (old fixed defensive start against E22@100): survival grows from 14-20 s at 5M to 19-27 s at 100M while the win share stays 0-4%.
- Observation: not the cause. The opponent is observed from every direction (body-frame line of sight, range, angles, closure, 6.7 s of history). The remaining time is not observed, so the truncation penalty cannot be anticipated.
- Exploration: no collapse (action std of the 24.4a-24.7 snapshots: elevator 0.31 -> 0.22-0.25, aileron 0.35 -> 0.28-0.31, throttle and rudder 0.44-0.47 -> 0.72-0.79; entropy 2.9 -> 2.3-2.6).
- Pool diversity: not the cause in the two runs checked (24.7, 24.4b; 100 equal starts per pair): every later snapshot beats every earlier one; the gain per 25M shrinks and in 24.7 a third of the late matches time out.
- Not tested: that a larger `gamma` removes the plateau (next entry).

### Exp 24.9a-gamma: the plain arm with gamma 0.996 and 0.999 (`exp24_9a_g996_stage1_4_plain`, `exp24_9a_g999_stage1_4_plain`)

**Status:** run and evaluated 2026-11-29 (jobs 576211 / 576212, ~1.5 h each). Results below; hypothesis supported by 0.996, not by 0.999 (one seed each).

**Change against 24.9a:** `gamma` 0.99 -> 0.996 (horizon ~17 s, half-life 12 s) or 0.999 (~67 s, 46 s). Everything else the same: plain league, new starts, Stage 1.2 final start, seed 0, 100M steps, GAE lambda 0.95.

**Hypothesis:** the outcome of a fight becomes visible to the policy, so the late passivity weakens and the defence is learnt. In the final evaluation (`slurm_eval_exp24_9.sh`, pooled 30M..final, against 24.9a): (i) the win share in the old fixed defensive start against `lead_pursuit` is more than 15 points above 49%, or (ii) the defensive-start win share against E22@100 on the new starts is more than 7 points above 29%; and (iii) the equal-start win against E22@100 on the new starts does not fall by more than 7 points below 66%. Supported if (i) or (ii) holds together with (iii) for at least one of the two; disproved if neither (i) nor (ii) holds for both.

**Risks:** the advantage estimate still looks ~1 s ahead (gamma x lambda), the long horizon has to be carried by the value function: slower or noisier learning. The shaping rewards are summed over the longer horizon too, so their balance against the outcome changes as well. One seed per value; arms of the same objective differed by 44-72% on cell (i) in 24.9, so only a large move there counts.

**Results, 30M..final pooled, win / loss / timeout %** (`eval_results/x4/exp24_9_{G996,G999}_{old,wide}`; curves: `exp24_9_gamma_curves.png`; "(new)" = new start geometry):

| opponent, start set | a (0.99) | 0.996 | 0.999 | f (0.99, rollback t0) |
|---|---|---|---|---|
| (i) lead pursuit, old defensive | 49/3/48 | 91/2/7 | 59/5/37 | 72/3/26 |
| (ii) E22@100, defensive (new) | 29/53/18 | 44/40/15 | 16/47/37 | 38/47/15 |
| (iii) E22@100, equal (new) | 66/14/21 | 69/12/20 | 27/22/51 | 71/11/17 |
| E24.4b final, equal (new) | 20/67/13 | 14/76/10 | 5/73/22 | 17/73/10 |
| E24.7 final, equal (new) | 25/45/30 | 17/61/21 | 4/70/26 | 28/52/20 |
| E24.8.3 final, equal (new) | 23/59/18 | 12/75/13 | 3/80/17 | 17/72/12 |
| both bots, all starts (new) | 96/1/3 | 98/1/1 | 64/2/34 | 97/1/2 |

**Final models, win / loss / timeout %:**

| opponent, start set | a | 0.996 | 0.999 | f |
|---|---|---|---|---|
| lead pursuit, old defensive | 46/2/52 | 94/0/6 | 44/12/44 | 66/0/34 |
| E22@100, defensive (new) | 30/46/24 | 46/36/18 | 14/40/46 | 40/50/10 |
| E22@100, equal (new) | 63/14/23 | 83/3/14 | 27/29/44 | 82/5/13 |
| E24.4b final, equal (new) | 39/44/17 | 26/50/24 | 8/52/40 | 38/40/22 |
| E24.7 final, equal (new) | 49/21/30 | 36/32/32 | 3/61/36 | 58/24/18 |
| E24.8.3 final, equal (new) | 40/43/17 | 23/62/15 | 8/70/22 | 42/51/7 |

**Training logs, mean over 93-100M (each run against its own pool), a / 0.996 / 0.999:**
- all episodes, timeout: 11 / 4 / 38%. Defensive starts: timeout 29 / 7 / 41%, defeated 25 / 13 / 12%, win 38 / 67 / 39%.
- episode length (agent steps): 774 / 618 / 2025. Mean distance (ft): 11200 / 11300 / 4900.
- reward per episode, victory: 226 / 254 / 149; `wez_reward`: 64 / 86 / 629; `offensive_reward`: -15 / 72 / 824.
- 0.999: timeouts, episode length, entropy (2.6 -> 3.5) and action std (0.48 -> 0.63) rise from about 50M.

**Verdict (one seed per value):**
- **0.996: supported.** (i) +42 points (threshold 15), (ii) +15 points (threshold 7), (iii) 69 against 66. The wins in (i) are kills; the timeouts that grew in `a` after 50M do not appear. 5M..25M it is level with `a` in (ii) and (iii); the gap in (i) and (ii) opens from about 30M.
- **But it is weaker than `a` against the three later league finals** (pooled equal-start win 14 / 17 / 12 against 20 / 25 / 23, more losses), also at the final model. So this is a better defence and less stalling, not a generally stronger policy. Why it loses more to these opponents is not tested.
- **0.999: fails**, worse than `a` against E22 and the bots and far more timeouts. The logs fit shaping farming: close behind, `wez_reward` + `offensive_reward` per episode (~1450) far above the +300 of a kill, long episodes. Reading from the logs, no episode replayed. 0.996 shows a small rise of the same two terms.
- The plateau diagnosis (discounting) holds in part: a longer horizon removes much of the passivity, and too long a horizon lets the shaping rewards dominate.
- Against `f` (rollback, 4x the compute): 0.996 is better in the defensive cells (both opponents) and level at the final model against E22 equal; `f` is better against the later league finals.

### Exp 24.9f-g996: 24.9f with gamma 0.996 (`exp24_9f_g996_stage1_4_pfsp_switch_rollback_t0`)

**Status:** done 2026-11-30 (job 576368): 40 slices, 10 rollbacks, no forced continuation; final eval `eval_results/x4/exp24_9_FG996_*`.

**Change against 24.9f:** `gamma` 0.99 -> 0.996. Everything else the same: PFSP, switching, rollback with threshold 0, rollback score and held-out opponents (E24.4b / E24.7 finals), Stage 1.2 final start, seed 0, 100M steps kept (up to 500M trained).

**Hypothesis:** the two effects that were positive so far add up: the better defence of gamma 0.996 (24.9a-gamma) and the strength of 24.9f against the later league finals. In the final evaluation (`slurm_eval_exp24_9.sh`, new starts unless said):
- (1) defence, pooled 30M..final: win share against `lead_pursuit` in the old fixed defensive start above 87% (f 72, plain 0.996: 91), or defensive-start win share against E22@100 above 45% (f 38, plain 0.996: 44);
- (2) pooled 30M..final equal-start win against E22@100 not below 64% (f 71);
- (3) final model, mean equal-start win over the E24.4b, E24.7 and E24.8.3 finals at least 39% (f 46, a 43, plain 0.996: 28).

Supported if (1), (2) and (3) all hold. If (1) holds and (3) fails, rollback does not repair the weakness of 0.996 against these opponents; if (1) fails, the gain of the longer horizon does not survive the league additions.

**Limits:** one seed. The rollback score uses the E24.4b and E24.7 finals, so against these two f and this run are selected on the opponent they are tested with (a and the plain 0.996 are not); E24.8.3 is outside the score. Final-model cells move by about 15 points between arms of the same objective.

**Results** (final eval, W %; W/L/T where three numbers):

| | a | f (0.99) | plain 0.996 | f + 0.996 | criterion |
|---|---|---|---|---|---|
| (1) lead pursuit, old defensive, 30M..final | 49 | 72 | 91 | 79 | > 87: no |
| (1) E22 defensive (new), 30M..final | 29/53/18 | 38/47/15 | 44/40/15 | 33/43/25 | W > 45: no |
| (2) E22 equal (new), 30M..final | 66 | 71 | 69 | 70 | >= 64: yes |
| (3) mean equal W vs E24.4b / E24.7 / E24.8.3, final | 43 | 46 | 28 | 24 | >= 39: no |

The best-score model (90M a9, `rollback_best.pt`; the final one is the 100M slice where the score fell 47.9 -> 44.4) also fails (3): 33 (E22 defensive 32).

**Verdict:** hypothesis not supported ((1) and (3) fail). The two gains do not add up: the longer horizon's defence is mostly lost with the league additions, while its weakness against the later league finals stays. Timeouts are higher than in f (E22 defensive 25 vs 15, 30M..final). One seed.

### Exp 24.9f-c1: 24.9f with rollback after one bad slice (`exp24_9f_c1_stage1_4_pfsp_switch_rollback_t0`)

**Status:** done 2026-11-30; 40 slices, 20 rollbacks, 3 forced; eval `eval_results/x4/exp24_9_FC1_*`. Results with the second seed below (24.9f-c1s1).

**Change against 24.9f:** `rollback.consecutive` 2 -> 1. Everything else the same (gamma 0.99, threshold 0, 3 rollbacks per stuck point, 500M budget, seed 0).

**Hypothesis:** keeping only slices at or above the reference gives a stronger final model than 24.9f, also against opponents outside the rollback score. In the final evaluation (`slurm_eval_exp24_9.sh`, new starts):
- (1) final model, equal-start win against the E24.8.3 final at least 52% (f 42);
- (2) pooled 30M..final equal-start win against E22@100 not below 66% (f 71);
- (3) pooled 30M..final defensive-start win against E22@100 not below 38% (f 38).

Supported if (1), (2) and (3) all hold.

**Limits:** one seed; final-model cells move by about 15 points, so a small gain cannot be told from noise. In f 24 of 41 slices were below the reference, so this rule rolls back much more often and also selects on lucky evaluations; E24.8.3 and E22 are outside the score and are the judges.

### Exp 24.9f-c1s1: 24.9f-c1 with a second seed (`exp24_9f_c1s1_stage1_4_pfsp_switch_rollback_t0`)

**Status:** done 2026-11-30 (`SEED=1`); 36 slices, 15 rollbacks, 3 forced; eval `eval_results/x4/exp24_9_FC1S1_*`. A forced continuation at the last step trained one extra slice: the final model is at 105M (f and c1: 100M).

**Change against 24.9f-c1:** the seed only (0 -> 1).

**Hypothesis:** the weak defence of 24.9f-c1 during training (last slices: win share of the defensive groups 10, 24.9f 20) is bad luck of one seed and not an effect of the rule. In the rollback log, mean defensive-group win over the slices of the final path from 80M to 100M: supported if at least 15, rejected if 12 or less. The final evaluation is judged against the three criteria of 24.9f-c1.

**Limits:** two seeds of the rule against one seed of 24.9f; 24.9f is not repeated, so a difference between the rule and 24.9f cannot be separated from the luck of 24.9f's seed.

**Results** (final eval, new starts, W %; equal starts unless said):

| | f | c1 (seed 0) | c1s1 (seed 1) |
|---|---|---|---|
| E22, final | 82 | 86 | 88 |
| E22 defensive start, final | 40 | 24 | 50 |
| mean over E24.4b / E24.7 / E24.8.3 finals, final | 46 | 48 | 53 |
| (1) E24.8.3, final (>= 52) | 42 | 45: no | 48: no |
| (2) E22, 30M..final (>= 66) | 71 | 65: no | 70: yes |
| (3) E22 defensive start, 30M..final (>= 38) | 38 | 26: no | 38: yes |
| E24.8.3, 30M..final | 17 | 26 | 22 |

**Verdict:** the three criteria fail for c1 (0 of 3) and c1s1 (2 of 3). The seed 1 hypothesis is supported, barely (defensive-group win 80M..100M: 15.07, bar 15): the weak defence of c1 was the seed. Both seeds are above f against the later league finals, but by little in the final model; one seed of f, final cells move by about 15 points.

### Exp 27: Relative-Attention DETR commander with Engage + Dubins Navigation (`commander/configs/exp27_detr_nav.yaml`)

**Status:** designed and implemented 2026-11-30 (design doc `RelativeAttentionDETRStyleTransformerMetaPolicy.md`; code in `tasks/dogfight_sf_scratch/commander/`, 7/7 unit tests and local SF smoke run passed). Submitted 2026-11-30 on UHEM `cpu2dq` (128 cores, 16 h limit, `commander/slurm_commander.sh`, 32 learner threads): worktree `~/fighter-rl-exp27` @ `eb8cf2e`, **job 576890** (`exp27_detr_nav`; replaced job 576889 after factoring `RelativeAttention` along `edge_dim` for CPU learner throughput), run dir `tasks/dogfight_sf_scratch/commander/train_dir/exp27_detr_nav`; checkpoints copied from `~/fighter-rl-exp26/tasks/dogfight_sf_scratch/eval_pool/targets/` (`e25_t4_final.pt`, `e25_t3_final.pt`, `e22_100M.pt`).

**Why:** Exp 26's transformer and DeepSets both reached ~0.82-0.83 stochastic training win rate over 10M decisions, but left four structural gaps:
1. `(blue, red)` pair features (`ata_b`, `ata_r`, closure, `is_current_target`, `on_target`, `kill_ctr`) never entered the transformer — only the post-encoder pointer MLP saw them, so the transformer could not reason over assignments or kill progress across layers.
2. No blue-blue pairwise features were given, and `cmd/blue_friendly_collisions` plateaued at ~0.10/episode in both runs (0.097 transformer, 0.104 DeepSets at 10M; ~1 in 10 episodes).
3. Two of the four red teams (`E24.3@50M`, `bots`) were blind to their teammates (`cmd/red_friendly_collisions` ~0.36-0.40/episode), leaving the Exp 25 red-red collision exploit open.
4. The commander could only assign engagement targets, with no navigation / positioning task (flank, climb, extend, disengage).

**Setup:**
- **Decisions & hybrid action space (`decision_steps = 15`, 1 Hz):** for each living blue `i`:
  - **Discrete (`11` choices):** `0..9` = Engage red `j` (frozen Exp 25 T4, deterministic), `10` = Navigation (`SplineFollower(rep="dubins", shoot=False)` with a `V_plan` speed P-controller).
  - **Continuous (`P = 5`, active only when `a_disc[i] == 10`):** `[range, az, el, dpsi, V_plan]` mapped from `[-1, 1]^5`:
    - Dubins goal altitude clipped to `[6000, 35000] ft` (prevents exploration crashes), `dpsi` bounded to `[-120, +120] deg` (reduces spurious 360 deg CCC loops).
    - `V_plan` in `[500, 1200] ft/s` TAS (`SplineFollower` autothrottle P-controller; Dubins turn radius built at `max(V_me, V_plan)`).
  - Every `10` decision builds a fresh Dubins trajectory from the aircraft's current state; while navigating, that blue has no designated red target (`is_current_target = 0` for all reds, `on_target` decremented accordingly).
- **Observation:**
  - Aircraft tokens (`20 x 14`): Exp 26's 12 features + `is_navigating` (0/1) + `task_age` (time spent in current target/task, normalised; 0 for reds).
  - `(blue, red)` pair matrix `E_br` (`10 x 11 x 10`): Exp 26's 10 pair features + zero column for the `[NAV]` candidate.
  - `(blue, blue)` pair matrix `E_bb` (`10 x 10 x 4`): `[d / 1e5, log(d / 1000) / 5, closure / 2000, d_alt / 2e4]` (0 on the diagonal).
  - Masks: `blue_present (10)`, `red_alive (10)`.
- **Architecture (pure Relative-Attention DETR, `d = 64`, `4 heads`, ~280k params):**
  - **Encoder (2 layers, pre-LN self-attention):** `20` aircraft tokens (`Linear(14 -> 64)`) + `1` learnable `[NAV]` token -> `M_blue (10)`, `M_red (10)`, `M_nav (1)`. Dead/absent aircraft masked; `[NAV]` always unmasked.
  - **Decoder (3 layers, pre-LN):** initial queries `Z_0 = M_blue`, candidate memory `M_cand = [M_red, M_nav] (11)`:
    1. **Relative Self-Attention (`blue <-> blue`):** `E_bb` injected into both `Key` and `Value` (`K_ij = k_j + W_ke e_ij`, `V_ij = v_j + W_ve e_ij`).
    2. **Relative Cross-Attention (`blue -> [M_red, M_nav]`):** `E_br` injected into both `Key` and `Value`.
    3. **FFN (`64 -> 128 -> 64`)**.
  - **Output heads (from `Z_out`):**
    - Discrete logits `(B, 10, 11)`: relative dot-product `Q(Z_out) . (K(M_cand) + W_ke(E_br)) / sqrt(64)` (no separate pointer MLP); dead/absent reds masked to `-1e9`, absent blues fixed to one valid slot.
    - Continuous navigation head `(B, 10, 5)`: `MLP(64 -> 64 -> 5)` (small last-layer init `gain = 0.01`) + learnable state-independent `log_std` clamped to `[-2.0, 0.5]`.
    - Value head `(B,)`: `MLP(128 -> 64 -> 1)` from masked mean of `Z_out` and masked mean of `M_red`.
- **Conditional hybrid PPO (Sample Factory, synchronous):** Exp 26 PPO recipe (`256` envs x `64` decisions, batch `4096`, `4` epochs, lr `3e-4`, gamma `0.995`, GAE `0.95`, `10M` decisions). Continuous `log_prob` masked by `alive & (a_disc == 10)`; entropy bonus (`ent_coef = 0.003`) applied **only to the discrete head `H_disc`** (prevents free-entropy drift toward Navigation).
- **Red teams (Option A — team-aware fixed reds only):** uniform over `T4` (`e25_t4_final.pt`), `T3` (`e25_t3_final.pt`), and `E22@100M` (`e22_100M.pt`), all loaded with `kind: league` (team inputs intact, rule-based 10-20 s target assigner). Blind reds (`E24.3@50M`, `bots`) removed from training and kept for separate evaluation only. Sizes and starts as Exp 26 (`1-6` p 0.8, `7-10` p 0.2, tactical formations).
- **Reward:** Exp 26 (`+1` red lost, `-1` blue lost, `+2` win, `-2` loss, `-1` timeout) + **`-1.0` extra penalty per blue friendly collision** (total `-3.0` per blue-blue collision).
- **New metrics:** `cmd/nav_share`, `cmd/nav_age_mean`, `cmd/target_switch_rate` (plus all Exp 26 `cmd/*` metrics).

**Hypothesis:** injecting relative geometry (`E_br`, `E_bb`) into a 3-layer DETR decoder, adding Dubins Navigation (`SplineFollower`), training exclusively against team-aware reds, and penalising blue friendly collisions improves tactical team performance and safety over Exp 26:
- (a) against the team-aware reds (`T4`, `T3`, `E22@100M`) on paired starts up to 10v10, Exp 27 beats both the rule-based assigner (by >= 8 points) and Exp 26's transformer (by >= 3 points), with the largest gain in even and outnumbered scenarios;
- (b) `cmd/blue_friendly_collisions` drops clearly below Exp 26's ~0.10/episode (target < 0.04/episode) without collapsing aggression (timeouts < 5%);
- (c) the commander genuinely uses Navigation (`cmd/nav_share` > 5% and < 60% at convergence) and an ablation masking out Navigation at eval time hurts its win rate.
Disproved if Exp 27 does not beat Exp 26's transformer against `T4` / `T3`, if blue friendly collisions stay near ~0.10/episode, or if Navigation collapses to ~0% usage (or hurts performance when used).

**Risks:** (a) `SplineFollower` does not avoid collisions or shoot; poorly timed Navigation decisions near enemies or teammates may cause extra losses or push the policy to abandon `10` early; (b) `V_plan = 500 ft/s` TAS at high altitude (~25-35k ft) is low KCAS (~185-200 kts) and may approach stall limits in turns if `n_max` drops; (c) 1 s replanning of Dubins may cause trajectory chattering if `task_age` is not enough to stabilise decisions; (d) custom hybrid `ActionDistribution` with conditional masking in Sample Factory must be unit-tested for exact `log_prob`, entropy, and gradient masking.

**Evaluation plan:** deterministic `eval_team` on paired starts (1v1-10v10) comparing Rule-based T4, Exp 26 Transformer, Exp 26 DeepSets, and Exp 27 DETR-Nav (plus Exp 27 with Navigation masked out as an ablation) across team-aware reds (`T4`, `T3`, `E22@100M`) and separately against blind reds (`E24.3@50M`, `bots`), reporting win rate, blue/red friendly collisions, `nav_share`, and `target_switch_rate`.

### Exp 32: League-trained DETR commander with observation history (`exp32_league_detr_s0`)

**Result.** With the frozen E29 T3 pilot used in training, the final commander won **164/180 (91.1%)** against three fixed teams. Hungarian won 154/180 with the same pilot. Disabling navigation at inference reduced final to 157/180. The pilot matters: with E25 T4, final won 145/180 and Hungarian won 150/180. The ranking therefore depends on which pilot executes the commands.

**Training run.** UHEM job `600601`, seed 0, [Exp 32 configuration](tasks/dogfight_sf_scratch/commander/configs/exp32_league_detr.yaml). The commander chooses a target or a Dubins navigation goal per live aircraft every 15 pilot steps (1 Hz). The shared 15 Hz engagement policy stays frozen. Compared with Exp 27, the commander uses three observation frames (current, 3 s and 6 s ago), 52 features per aircraft, 24 friendly-friendly and 48 friendly-candidate features, width 128 and eight heads. The model has two encoder and three decoder layers.

- Training used `exp29_team_t3`, commander starts, symmetric red lag and a league of 60% self-play, 20% Hungarian, 15% nearest and 5% rule. Once more than three snapshots were available, half the self-play draws sampled from the latest three.
- PPO used 16,384 decisions per update (256 environments x 64), batch 4,096, four epochs, learning rate 0.0003, gamma 0.995, GAE 0.95 and entropy coefficient 0.003.
- Commander reward weights were +1 per red loss, -1.1 per blue loss, -0.5 per blue friendly collision, +2 for winning, -2 for losing and -1 for timeout, with team time penalty enabled and formation weight 0.30. The pilot's shaping rewards belong to its earlier training.
- Checkpoint decisions from the evaluation files: **5M** 5,029,888 (snapshot), **10M** 10,027,008 (milestone), **best** 14,778,368 (`best_training.pt`, weighted training results against fixed opponents), **final** 20,021,248 (`commander_final.pt`). The separate 20M milestone was excluded. Best was selected during training, before these tests.

**Paired evaluation.** Both runs used the local `commander_cp/eval_yavuz.py vs-fixed` wrapper around [eval_commander.py](tasks/dogfight_sf_scratch/commander/eval_commander.py). The wrapper forced `formation_style="tactical"` and copied each red checkpoint into a temporary one-snapshot pool on Windows. Reproducing these results requires that start style. The default commander starts use a different NAV control setting.

- Both runs used `--env-config exp25_team_t1 --episodes 6 --decision-steps 15 --obs-noise 0 --no-symmetric-red-lag --seed 20261217 --procs 4`. Only the blue pilot and the list of commanders changed between runs.
- Red teams were T4 (`e25_t4_final.pt`), T3 (`e25_t3_final.pt`) and E22 (`e22_100M.pt`), all in team mode. Each commander faced 3 opponents x 10 scenarios x 6 seeds = **180 starts**. All 13 rows share the same 180 unique (red, scenario, seed) keys. The two tests total **2,340 episodes**, excluding the four-episode smoke test.
- Each row includes 108 even starts, 54 outnumbered (2v3, 3v4, 4v6) and 18 with a numerical advantage (4v3). Large means either side exceeds six aircraft (36 starts). Each red column covers 60 starts and each scenario column covers 18.
- Clean wins exclude red friendly collisions. bLost and rLost average the per-episode loss fractions. Exch divides total red losses by total blue losses. bFC/ep counts blue friendly collisions per episode. NAV and Sw report mean navigation and target-switch percentages. Latency is local decision time. TO is a timeout flag, so win, loss and TO need not add to 100%.

#### Test 1: E25 T4 transfer (e25_t4_final.pt, 1,080 episodes)

Local records: `commander_cp/exp32_vs_yavuz.json` and `exp32_vs_yavuz.md`.

**Overall and regime summary**

| Commander | Win% | CleanW% | Loss% | TO% | Even W% | Outnum'd W% | Outnum'g W% | Small(<=6) | Large(>6) | bLost% | rLost% | Exch | bFC/ep | Nav% | Sw% | ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **rule_nearest** | **73.9** | 73.3 | 24.4 | 1.7 | 86.1 | 42.6 | 94.4 | 67.4 | 100.0 | 40.2 | 83.1 | 2.69 | 0.072 | 0.0 | 2.9 | 0.15 |
| **hungarian** | **83.3** | 80.6 | 16.1 | 0.6 | 93.5 | 57.4 | 100.0 | 79.2 | 100.0 | 31.9 | 88.6 | 3.59 | 0.006 | 0.0 | 1.9 | 0.48 |
| **exp32_5M** | **59.4** | 57.2 | 40.0 | 0.6 | 67.6 | 33.3 | 88.9 | 59.7 | 58.3 | 55.2 | 77.8 | 1.43 | 0.000 | 7.6 | 19.3 | 8.35 |
| **exp32_10M** | **79.4** | 77.2 | 20.6 | 0.0 | 85.2 | 61.1 | 100.0 | 75.7 | 94.4 | 35.5 | 86.8 | 3.09 | 0.000 | 10.5 | 13.3 | 9.20 |
| **exp32_best** | **81.1** | 81.1 | 18.9 | 0.0 | 91.7 | 55.6 | 94.4 | 76.4 | 100.0 | 31.5 | 88.9 | 3.63 | 0.022 | 13.3 | 10.0 | 9.35 |
| **exp32_final** | **80.6** | 76.7 | 19.4 | 0.0 | 91.7 | 51.9 | 100.0 | 75.7 | 100.0 | 32.2 | 86.5 | 3.54 | 0.006 | 18.7 | 13.1 | 9.31 |

**Win rate by red team (blue friendly collisions per episode in parentheses)**

| Commander | T4 | T3 | E22 |
|---|---:|---:|---:|
| **rule_nearest** | 70.0 (0.18fc) | 66.7 (0.02fc) | 85.0 (0.02fc) |
| **hungarian** | 81.7 (0.02fc) | 80.0 (0.00fc) | 88.3 (0.00fc) |
| **exp32_5M** | 41.7 (0.00fc) | 51.7 (0.00fc) | 85.0 (0.00fc) |
| **exp32_10M** | 73.3 (0.00fc) | 80.0 (0.00fc) | 85.0 (0.00fc) |
| **exp32_best** | 76.7 (0.00fc) | 81.7 (0.05fc) | 85.0 (0.02fc) |
| **exp32_final** | 81.7 (0.02fc) | 78.3 (0.00fc) | 81.7 (0.00fc) |

**Win rate by scenario (%)**

| Commander | 2v2 | 3v3 | 4v4 | 6v6 | 8v8 | 10v10 | 2v3 | 3v4 | 4v6 | 4v3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **rule_nearest** | 66.7 | 83.3 | 77.8 | 88.9 | 100.0 | 100.0 | 27.8 | 44.4 | 55.6 | 94.4 |
| **hungarian** | 83.3 | 83.3 | 100.0 | 94.4 | 100.0 | 100.0 | 44.4 | 61.1 | 66.7 | 100.0 |
| **exp32_5M** | 77.8 | 72.2 | 77.8 | 61.1 | 66.7 | 50.0 | 22.2 | 44.4 | 33.3 | 88.9 |
| **exp32_10M** | 72.2 | 77.8 | 77.8 | 94.4 | 88.9 | 100.0 | 44.4 | 72.2 | 66.7 | 100.0 |
| **exp32_best** | 77.8 | 83.3 | 88.9 | 100.0 | 100.0 | 100.0 | 50.0 | 61.1 | 55.6 | 94.4 |
| **exp32_final** | 83.3 | 83.3 | 83.3 | 100.0 | 100.0 | 100.0 | 38.9 | 61.1 | 55.6 | 100.0 |

#### Test 2: E29 T3 training pilot (e29_t3_best.pt, 1,260 episodes)

Local records: `commander_cp/exp32_e29_eval.json` and `exp32_e29_eval.md`.

**Overall and regime summary**

| Commander | Win% | CleanW% | Loss% | TO% | Even W% | Outnum'd W% | Outnum'g W% | Small(<=6) | Large(>6) | bLost% | rLost% | Exch | bFC/ep | Nav% | Sw% | ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **rule_nearest** | **79.4** | 79.4 | 20.6 | 0.0 | 84.3 | 63.0 | 100.0 | 75.0 | 97.2 | 37.9 | 85.8 | 2.83 | 0.139 | 0.0 | 4.2 | 0.12 |
| **hungarian** | **85.6** | 85.6 | 14.4 | 0.0 | 92.6 | 68.5 | 94.4 | 81.9 | 100.0 | 26.3 | 91.3 | 4.42 | 0.050 | 0.0 | 2.6 | 0.43 |
| **exp32_10M** | **91.1** | 91.1 | 8.9 | 0.0 | 95.4 | 79.6 | 100.0 | 88.9 | 100.0 | 21.2 | 95.2 | 5.21 | 0.017 | 9.7 | 12.7 | 9.47 |
| **exp32_best** | **91.1** | 90.6 | 8.9 | 0.0 | 96.3 | 77.8 | 100.0 | 88.9 | 100.0 | 20.1 | 94.5 | 6.14 | 0.006 | 11.5 | 9.3 | 9.30 |
| **exp32_best_nonav** | **87.2** | 87.2 | 12.2 | 0.0 | 93.5 | 70.4 | 100.0 | 84.0 | 100.0 | 22.5 | 93.8 | 5.66 | 0.017 | 0.0 | 10.7 | 8.97 |
| **exp32_final** | **91.1** | 90.6 | 8.9 | 0.0 | 94.4 | 81.5 | 100.0 | 88.9 | 100.0 | 18.3 | 94.1 | 7.13 | 0.006 | 16.7 | 12.2 | 9.42 |
| **exp32_final_nonav** | **87.2** | 87.2 | 12.8 | 0.0 | 90.7 | 75.9 | 100.0 | 84.0 | 100.0 | 26.5 | 92.9 | 4.74 | 0.050 | 0.0 | 13.5 | 8.67 |

**Win rate by red team (blue friendly collisions per episode in parentheses)**

| Commander | T4 | T3 | E22 |
|---|---:|---:|---:|
| **rule_nearest** | 75.0 (0.25fc) | 81.7 (0.12fc) | 81.7 (0.05fc) |
| **hungarian** | 81.7 (0.07fc) | 85.0 (0.07fc) | 90.0 (0.02fc) |
| **exp32_10M** | 90.0 (0.03fc) | 90.0 (0.02fc) | 93.3 (0.00fc) |
| **exp32_best** | 86.7 (0.00fc) | 98.3 (0.00fc) | 88.3 (0.02fc) |
| **exp32_best_nonav** | 81.7 (0.05fc) | 91.7 (0.00fc) | 88.3 (0.00fc) |
| **exp32_final** | 88.3 (0.00fc) | 91.7 (0.00fc) | 93.3 (0.02fc) |
| **exp32_final_nonav** | 81.7 (0.03fc) | 90.0 (0.08fc) | 90.0 (0.03fc) |

**Win rate by scenario (%)**

| Commander | 2v2 | 3v3 | 4v4 | 6v6 | 8v8 | 10v10 | 2v3 | 3v4 | 4v6 | 4v3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **rule_nearest** | 72.2 | 61.1 | 83.3 | 94.4 | 94.4 | 100.0 | 33.3 | 77.8 | 77.8 | 100.0 |
| **hungarian** | 83.3 | 88.9 | 88.9 | 94.4 | 100.0 | 100.0 | 50.0 | 77.8 | 77.8 | 94.4 |
| **exp32_10M** | 94.4 | 88.9 | 88.9 | 100.0 | 100.0 | 100.0 | 77.8 | 77.8 | 83.3 | 100.0 |
| **exp32_best** | 83.3 | 94.4 | 100.0 | 100.0 | 100.0 | 100.0 | 77.8 | 72.2 | 83.3 | 100.0 |
| **exp32_best_nonav** | 77.8 | 94.4 | 88.9 | 100.0 | 100.0 | 100.0 | 61.1 | 72.2 | 77.8 | 100.0 |
| **exp32_final** | 83.3 | 83.3 | 100.0 | 100.0 | 100.0 | 100.0 | 66.7 | 88.9 | 88.9 | 100.0 |
| **exp32_final_nonav** | 72.2 | 72.2 | 100.0 | 100.0 | 100.0 | 100.0 | 55.6 | 88.9 | 83.3 | 100.0 |

**Paired score with half credit for draws (difference in percentage points)**

| Commander | Full score% | NoNAV score% | Difference |
|---|---:|---:|---:|
| **exp32_best** | 91.1 | 87.5 | +3.6 |
| **exp32_final** | 91.1 | 87.2 | +3.9 |

**Matched wins.** Each row compares the same 180 starts. A draw counts as a non-win here. Net points use exact counts before rounding.

| A vs B | Both win | Only A wins | Only B wins | Neither wins | Net wins | A minus B (pp) |
|---|---:|---:|---:|---:|---:|---:|
| E29 final vs Hungarian | 150 | 14 | 4 | 12 | +10 | +5.6 |
| E29 final vs final NoNAV | 156 | 8 | 1 | 15 | +7 | +3.9 |
| E29 best vs best NoNAV | 154 | 10 | 3 | 13 | +7 | +3.9 |
| Final with E29 vs E25 | 140 | 24 | 5 | 11 | +19 | +10.6 |

**Interpretation.**

- **Pilot transfer.** Switching final from E25 T4 to E29 T3 gave 24 additional wins and lost five previous wins (+19 net, +10.6 points). Hungarian gained four net wins. E29 T3 was the training pilot. This comparison cannot separate pilot strength from compatibility with the commander. The older Exp 27 report evaluated a different commander.
- **Checkpoint choice.** With E25 T4 the learned policy improved from 107 wins at 5M to 143 at 10M, 146 at best and 145 at final. With E29 T3, 10M, best and final tied at 164. Final had the lowest mean blue loss fraction (18.3%) and highest exchange ratio (7.13). Best switched targets less often (9.3% vs 12.2%) and won 59/60 against T3. Use final with E29 T3 when aircraft survival matters. The 5M checkpoint was only evaluated with E25 T4.
- **Where final gained.** With E29 T3, final won 44/54 outnumbered starts vs 37/54 for Hungarian. Final won 12/18 in 2v3 and 16/18 in both 3v4 and 4v6. All three full checkpoints and Hungarian won all 36 large starts, so those scenarios do not distinguish them. Each scenario win changes the reported rate by 5.6 points.
- **Navigation.** Masking NAV on final reduced wins from 164 to 157, increased mean blue losses from 18.3% to 26.5%, reduced exchange from 7.13 to 4.74 and increased blue friendly collisions from one to nine. The seven net wins came from 2v2 (+2), 3v3 (+2), 2v3 (+2) and 4v6 (+1). Best also gained seven net wins. Its NoNAV run had one draw, so the half-credit score is 87.5% despite a win rate of 87.2%.
- **Limits.** These are paired results for one training seed under clean tactical starts. They do not measure robustness to noise, formation retention or performance in direct commander-vs-commander play. The three full checkpoints tie on overall wins, and the small scenario samples do not establish a stable ranking.

### Exp 33: Exp 29 T3 fine-tuned under noise (`exp33_team_t3_noise`)

**Status:** code and local tests done 2026-12-20, not run yet. Sample Factory is not installed on the local machine, so the KL term has only met a stand-in learner: a short smoke run on the cluster comes first.

**Hypothesis:** a short, anchored fine-tune makes the Exp 29 T3 policy better under noise without costing clean performance. Against the start policy, on evaluation starts not used for any decision: (a) the noisy team score (`eval_train_b05`) is at least 3 points higher; (b) the clean team and clean 1v1 scores are at most 3 points lower; (c) `train/anchor_kl` stays below ~0.2. Disproved if (a) fails (the noise training adds nothing over the clean model, as plain Exp 23) or (b) fails.

**Setup:** start `exp29_team_t3/rollback_best.pt`; T3's rewards, PFSP and switching; 10 slices of 5M, lr 5e-5 (Exp 29: 1.5e-4).
- **Scenarios (share of episodes):** 30% 1v1, 30% 3v3, the other seven (2v2, 1v2, 2v3, 1v3, 3v2, 2v1, 3v1) 5.7% each. Exp 29 T3: 10% 1v1, 6% 3v3, 11% 2v2, 47% outnumbered, 26% outnumbering. So a difference to T3 comes from the noise and the new mix together, not from the noise alone. The team evaluation is unchanged (1v1 scored separately).
- **Noise in the team env:** linear ramp over 40M, then 10M at the maximum (sensor eps 0.1, bias 0.05, control 0.05 / 0.05, wind 10 kts; delay up to 1 / 2 steps from 15M / 30M, turbulence up to 1-4 from 10 / 20 / 30 / 40M). Episodes: 20% clean, 30% blues noisy, 50% both teams. Every aircraft has its own errors and a lasting measurement error per aircraft it sees; after a change of target the history is rebuilt from the measured states. Rewards and kills use the true states.
- **Rollback:** every slice is evaluated clean and at `eval_train_b05` (fixed, not the ramp's level). Accepted when mean team >= its reference - 1, mean 1v1 >= its floor (Exp 29's rule), noisy team >= its reference - 1, clean team and clean 1v1 >= the start's - 5. After 3 rollbacks training goes on from the best attempt, at every slice (the 1v1 rule; references and output do not move). c1 has 20 episodes per cell (Exp 29: 10). **The final model is the 50M slice, accepted or forced (`final_policy.pt`)**, so the hypothesis is judged on it; `rollback_best.pt` = the last accepted slice, for reference.
- **KL anchor (`anchor_kl.py`):** loss + 0.02 x KL(start policy || learner). 0.02 is a first guess. For scale, KL to T3 on T3's own team observations: T2 0.17, T1 0.66, T0 0.76.

**Run:** on one Linux machine without Slurm: `bash tasks/dogfight_sf_scratch/run_exp33.sh check | smoke | train | eval` (the same command goes on after a stop). `exp33_eval.py files` lists the model files the machine needs.

**Final evaluation (`exp33_eval.py`, fixed before the run):** T3, the 50M slice and, when it is another file, the last accepted slice, on the same new starts (team seed 20261220, 1v1 seed 20261221). Four noise conditions: clean; `eval_train_b05` (our aircraft only, as the rollback); `eval_train_b05_both` (both sides); `eval_x2` (stress, outside the training range). Team: 8 scenarios x 4 start kinds x 5 red teams (E25T4 and E28T2b held out; E22, E24.3@50M and the pursuit bots were in training), 10 episodes each. 1v1: the rollback's evaluation, 150 episodes per opponent and start set. The report checks (a) and (b) of the hypothesis and gives 95% bootstrap intervals for the team differences.

**Known risk:** Exp 30 also continued from the best attempt at every slice: it helped once (T1 s4), but in its T3 three forced slices went by without an accepted one while the team score fell from 56.8 to 54.8. Here such a drift reaches the final model, because the last slice is the output: compare `final_policy.pt` with `rollback_best.pt` and the start at the end.

**Local checks:** noise-free team episodes are bit-identical to the code before (6781 steps); `test_exp33_noise.py` 17/17. With both teams noisy the env costs ~35% more time per aircraft step (897 -> 1212 us, one process).
