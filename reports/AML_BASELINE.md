# AML baseline: the IF => THEN Adaptive Maneuvering Logic as an external opponent

Second classic, published opponent next to Han et al.'s decision tree (`HAN_BASELINE.md`): the rule-based, real-time
version of NASA's Adaptive Maneuvering Logic. Code: `tasks/dogfight_sf_scratch/aml_bot.py`, tables
`aml_tables.py` / `aml_f16_tables.json`, tests `test_aml.py`; env behavior `opponent_behavior="aml_b"`
(eval-only, not in `SCRIPTED_BEHAVIORS`), eval through `eval_han.py` with `"variants": ["aml_b"]`, viewers
`watch.py --red aml_b` and `play.py --red aml_b`.

## Sources

- G. H. Burgin, L. B. Sidor, *Rule-Based Air Combat Simulation*, NASA CR-4160, 1988
  ([NTRS 19890018022](https://ntrs.nasa.gov/citations/19890018022)). Section 3 (the IF => THEN logic, decision
  hierarchy, Figure 3-2 regions, Figure 3-3 control-law summary), section 4.4 (pointing control system), appendix
  A: Fortran listing of `SELCTB`, whose lead/lag part is REACTB (March 1986).
- G. H. Burgin, *Improvements to the Adaptive Maneuvering Logic Program*, NASA CR-3985, 1986
  ([NTRS 19880002266](https://ntrs.nasa.gov/citations/19880002266)). Table 4.3.6-2 `RECAGB` (dive-recovery angle),
  appendix A: Fortran of the throttle routine `THRTLT`.
- Background: the 1975 AML reports ([NTRS 19750024717](https://ntrs.nasa.gov/citations/19750024717),
  [19750022744](https://ntrs.nasa.gov/citations/19750022744)).

AML exists in two forms: the trial-maneuver logic (AMLA: simulates candidate maneuvers ahead and scores them) and
the IF => THEN logic (AMLB: rules, guaranteed real-time, built to fly an actual aircraft). This port is AMLB.

## The logic (as ported)

Notation of the report: lambda = our line-of-sight angle (between our velocity and the line to the opponent),
eps = the opponent's angle-off (between its velocity and the same line; 0 = it flies straight away from us).

1. **Ground avoidance, every step.** Dive angle = the flight path's angle below the horizon. Below 20,000 ft above
   the floor the dive-recovery angle comes from `RECAGB` (altitude x Mach, bilinear, Mach >= 0.4, altitude >= 200 ft),
   above it 90 deg. Dive angle above it: wings-level maximum-g pull-up (maneuver plane rho = 0, full LODMX), kept
   until the flight path is level; throttle toward corner speed (idle above 330 kt CAS, afterburner below).
2. **Tactical decision every decision interval** (1 s; the report gives 0.5-1.5 s, the listing 20 frames):
   - lambda <= 30 and eps <= 45: **pointing algorithm**, the nose straight at the opponent (direct roll / pitch
     commands, as the report's pointing control system).
   - eps <= 30 and lambda <= 30: lead pursuit, aim 3 s ahead (kept from the listing, unreachable after the pointing test).
   - lambda <= 90 - eps: **pure pursuit**.
   - lambda <= 180 - eps: **lag pursuit**, aim at the opponent's position 3 s ago.
   - otherwise: pure pursuit.
   - Maneuver plane: rho = atan2(right, up) of the aim point around our velocity (0 = pull up, 90 deg = right).
   - Load factor (fraction of LODMX): (LODST + LODMX) / 2 above 400 ft/s or 1.2 x 330 kt CAS, else LODST. Forward
     sector (lambda < 60): the intercept-circle load factor (circle through the aim point, tangent to our velocity,
     with gravity's component across the velocity) if lower.
   - **Negative g** (at most 2 g) in the inverted plane rho +- 180 deg when all of: the opponent is below (line of
     sight more than 5 deg below the horizon), |roll| < 30 deg, our speed <= 0.9 x the opponent's, and the inverted
     plane needs the smaller change of rho.
   - **Tail-chase evasion**: eps > 120 and lambda > 120: rho - 90 deg at 0.9 x LODMX (1.0 above 330 kt CAS).
3. **Throttle**: afterburner, idle when an overshoot threatens (THRTLT's geometric tests: the opponent ahead with
   angle-off and line of sight < 60 deg, within 3000 ft, or within 5000 ft closing faster than 300 ft/s with the
   flight path below 60 deg; the opponent behind within 1500 ft, closing faster than 300 ft/s, its line of sight to
   us between 10 and 60 deg).

## Porting decisions

| Item | Decision | Why |
|---|---|---|
| Aircraft | JSBSim F-16 (our env) instead of the report's F-4 / F-15 | Same aircraft as the agent. |
| LODMX / LODST tables | Measured in JSBSim by `aml_tables.py` (full afterburner; sustained = P_s zero crossing of wings-level pulls against the achieved load factor; maximum = 2 s full aft stick, capped at 9 g) | The report's tables are the F-4's. |
| `RECAGB` | Taken from CR-3985 unchanged; altitude counted above the env's crash floor (1000 ft in v2, 33 ft under the Han protocol) | The table assumes ground at 0. Not re-derived for the F-16, which pulls up harder than the F-4, so it is conservative. |
| Execution | (rho, n, throttle) flown on the FBW: lift vector rolled so that lift plus gravity keep the velocity in the plane (AML's attitude logic), n tracked by a PI loop on Nz, pull withheld until the lift is within 45 deg of the plane; pointing = roll the target into the lift plane and pull / push on the nose error | AML computes body rates for its own equations of motion; our aircraft is commanded through its flight control system (as Northrop's Pilot's Associate fed AML commands into an FCS, CR-4160 sec. 4.1). |
| g level for lambda >= 60 outside the evasion | The airspeed-oriented level (GLVPOS) | The OCR'd listing sets it only inside the lambda < 60 block; the report text describes this level as the default. |
| Throttle | CR-4160's summary (afterburner except dive recovery / overshoot) with THRTLT's overshoot tests; THRTLT's first line ("idle whenever faster than the opponent by > M 0.05") left out | THRTLT is the trial-maneuver aircraft's routine; with that line the bot idled through whole tail chases (74 s to reach a level, idle target from 7000 ft; 14-18 s without it). |
| Basic fighter maneuvers of SELCTB (opposite turn, overshoots, climb) | Not ported (AMLB = REACTB's lead / lag logic) | REACTB is the AMLB the report describes in section 3; SELCTB's BFMs are section 6's later extension. In the OCR'd listing the selection variable is also reset right after it is set (`ISLCTR=0`, line 0169), which would disable them, but that may be an OCR / debug artefact. They can be added as `aml_b_bfm` later. |
| Decision interval | 15 steps (1 s) | Report: 0.5-1.5 s; same decision rate as the Han bot under its code protocol. |
| Kill rule | The env's (`symmetric_wez`: the bot kills with our rule, v2 or the Han protocol) | Same treatment as the Han bot. |

## Results

`tasks/dogfight_sf_scratch/eval_results/aml/` (`eval_han summary --results ...`). Pilot (v2 rules, 50 ft collision,
100 episodes per model, our five start sets): E22@100 98%, E21 90%, E22@200 90% wins, the bot's kills 0-2%; the bot
spends most of its time in pure pursuit with the attacker behind it (35-47%) and tail-chase evasion (19-33%), the
pointing algorithm (its shot) about 1%.
