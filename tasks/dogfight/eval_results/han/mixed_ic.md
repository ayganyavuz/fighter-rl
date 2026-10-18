# Han et al. decision-tree opponent: results

Results `mixed_ic.jsonl`; episodes per (target, variant): 30 `random`, 10 `neutral`, 10 `offensive`, 10 `defensive`, paired across targets and variants (the seed depends only on the episode index). Win/Loss/Tie as in the paper (collision and timeout = tie). 95% CI = Wilson. Start set `han`: the paper's generator (+-3 km box, random headings, level start, pairs > 2220 m apart) on Mach 0.5-0.9 and 10-20k ft, the range shared with our training distribution (the paper uses 0.3-0.9, 3-8 km and 500 m); `random` / `neutral` / `offensive` / `defensive` are our own training start sets.

# All start sets pooled (60 episodes per target and variant)

## Win % per target and variant (n per cell in the header)

| target | 111 | 110 | 101 | 100 | 011 | 010 | 001 | 000 | pooled win % [95% CI] | pooled loss | pooled tie | G>9 steps % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R50@50 | 27 | 25 | 63 | 65 | 45 | 43 | 52 | 50 | 46.2 [42, 51] | 31.2 | 22.5 | 5.95 |
| R50@110 | 32 | 30 | 50 | 48 | 52 | 48 | 40 | 40 | 42.5 [38, 47] | 29.0 | 28.5 | 5.88 |
| **Han DDQN (Table I)** | 86 | 86 | 70 | 71 | 56 | 56 | 53 | 54 | 66.4 (mean of the 8 rows) | 21.6 | 12.0 | - |

Variant columns: SP (height + velocity protection) ES (escape) YY (yo-yo) as bits, 1 = on.

## Full Win / Loss / Tie (%) of the full tree (`han_111`) and the weakest tree (`han_000`)

| target | variant | win | loss | tie | victory | opp_crash | defeat | crash | collision | mutual_crash | out_of_bounds | timeout |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R50@50 | han_111 | 27 | 45 | 28 | 17 | 10 | 30 | 15 | 18 | 0 | 0 | 10 |
| R50@50 | han_000 | 50 | 27 | 23 | 30 | 20 | 18 | 8 | 18 | 0 | 0 | 5 |
| R50@110 | han_111 | 32 | 40 | 28 | 20 | 12 | 37 | 3 | 7 | 0 | 0 | 22 |
| R50@110 | han_000 | 40 | 23 | 37 | 40 | 0 | 23 | 0 | 7 | 0 | 0 | 30 |

## Outcome mix per variant (%, all targets pooled): who ends the episode

| variant | n | victory (our kill) | opp_crash (bot hit the ground) | defeat (bot kill) | crash (we hit the ground) | collision | timeout | other | G>9 steps %: ours | G>9 steps %: bot |
|---|---|---|---|---|---|---|---|---|---|---|
| han_111 | 120 | 18.3 | 10.8 | 33.3 | 9.2 | 12.5 | 15.8 | 0.0 | 4.80 | 5.75 |
| han_110 | 120 | 15.8 | 11.7 | 32.5 | 9.2 | 13.3 | 17.5 | 0.0 | 4.72 | 5.68 |
| han_101 | 120 | 56.7 | 0.0 | 22.5 | 0.0 | 10.8 | 10.0 | 0.0 | 4.70 | 3.38 |
| han_100 | 120 | 56.7 | 0.0 | 19.2 | 0.0 | 12.5 | 11.7 | 0.0 | 4.45 | 3.44 |
| han_011 | 120 | 10.0 | 38.3 | 25.8 | 6.7 | 11.7 | 7.5 | 0.0 | 6.48 | 13.48 |
| han_010 | 120 | 8.3 | 37.5 | 23.3 | 7.5 | 12.5 | 10.8 | 0.0 | 6.32 | 13.82 |
| han_001 | 120 | 35.8 | 10.0 | 23.3 | 3.3 | 10.8 | 16.7 | 0.0 | 8.09 | 16.16 |
| han_000 | 120 | 35.0 | 10.0 | 20.8 | 4.2 | 12.5 | 17.5 | 0.0 | 7.66 | 15.46 |

## Bot maneuver usage (share of steps, all targets pooled)

| variant | straight | climb | lopping | split_s | attitude | position | high_yoyo | low_yoyo |
|---|---|---|---|---|---|---|---|---|
| han_111 | 0.0 | 7.5 | 4.4 | 2.3 | 11.2 | 74.2 | 0.4 | 0.1 |
| han_110 | 0.0 | 7.5 | 4.4 | 2.2 | 11.3 | 74.6 | 0.0 | 0.0 |
| han_101 | 0.0 | 4.0 | 0.0 | 0.0 | 10.0 | 85.4 | 0.5 | 0.1 |
| han_100 | 0.0 | 4.1 | 0.0 | 0.0 | 10.1 | 85.8 | 0.0 | 0.0 |
| han_011 | 0.0 | 0.0 | 1.9 | 4.4 | 11.9 | 81.2 | 0.5 | 0.1 |
| han_010 | 0.0 | 0.0 | 1.8 | 4.2 | 11.9 | 82.1 | 0.0 | 0.0 |
| han_001 | 0.0 | 0.0 | 0.0 | 0.0 | 9.3 | 90.2 | 0.4 | 0.1 |
| han_000 | 0.0 | 0.0 | 0.0 | 0.0 | 9.6 | 90.4 | 0.0 | 0.0 |

# Start set: `random` (30 episodes per cell)

## Win % per target and variant (n per cell in the header)

| target | 111 | 110 | 101 | 100 | 011 | 010 | 001 | 000 | pooled win % [95% CI] | pooled loss | pooled tie | G>9 steps % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R50@50 | 23 | 20 | 47 | 50 | 40 | 37 | 40 | 37 | 36.7 [31, 43] | 33.3 | 30.0 | 5.58 |
| R50@110 | 37 | 33 | 43 | 40 | 37 | 30 | 40 | 40 | 37.5 [32, 44] | 32.9 | 29.6 | 4.01 |
| **Han DDQN (Table I)** | 86 | 86 | 70 | 71 | 56 | 56 | 53 | 54 | 66.4 (mean of the 8 rows) | 21.6 | 12.0 | - |

Variant columns: SP (height + velocity protection) ES (escape) YY (yo-yo) as bits, 1 = on.

## Full Win / Loss / Tie (%) of the full tree (`han_111`) and the weakest tree (`han_000`)

| target | variant | win | loss | tie | victory | opp_crash | defeat | crash | collision | mutual_crash | out_of_bounds | timeout |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R50@50 | han_111 | 23 | 37 | 40 | 20 | 3 | 27 | 10 | 27 | 0 | 0 | 13 |
| R50@50 | han_000 | 37 | 37 | 27 | 17 | 20 | 27 | 10 | 27 | 0 | 0 | 0 |
| R50@110 | han_111 | 37 | 40 | 23 | 30 | 7 | 40 | 0 | 10 | 0 | 0 | 13 |
| R50@110 | han_000 | 40 | 27 | 33 | 40 | 0 | 27 | 0 | 13 | 0 | 0 | 20 |

## Outcome mix per variant (%, all targets pooled): who ends the episode

| variant | n | victory (our kill) | opp_crash (bot hit the ground) | defeat (bot kill) | crash (we hit the ground) | collision | timeout | other | G>9 steps %: ours | G>9 steps %: bot |
|---|---|---|---|---|---|---|---|---|---|---|
| han_111 | 60 | 25.0 | 5.0 | 33.3 | 5.0 | 18.3 | 13.3 | 0.0 | 4.21 | 5.41 |
| han_110 | 60 | 20.0 | 6.7 | 31.7 | 5.0 | 20.0 | 16.7 | 0.0 | 4.10 | 5.29 |
| han_101 | 60 | 45.0 | 0.0 | 31.7 | 0.0 | 16.7 | 6.7 | 0.0 | 4.35 | 4.21 |
| han_100 | 60 | 45.0 | 0.0 | 25.0 | 0.0 | 20.0 | 10.0 | 0.0 | 3.85 | 4.27 |
| han_011 | 60 | 15.0 | 23.3 | 31.7 | 3.3 | 18.3 | 8.3 | 0.0 | 5.49 | 13.68 |
| han_010 | 60 | 11.7 | 21.7 | 26.7 | 5.0 | 20.0 | 15.0 | 0.0 | 5.25 | 14.32 |
| han_001 | 60 | 30.0 | 10.0 | 31.7 | 3.3 | 16.7 | 8.3 | 0.0 | 5.67 | 14.84 |
| han_000 | 60 | 28.3 | 10.0 | 26.7 | 5.0 | 20.0 | 10.0 | 0.0 | 4.78 | 13.27 |

## Bot maneuver usage (share of steps, all targets pooled)

| variant | straight | climb | lopping | split_s | attitude | position | high_yoyo | low_yoyo |
|---|---|---|---|---|---|---|---|---|
| han_111 | 0.0 | 5.6 | 2.7 | 0.5 | 10.5 | 79.6 | 1.0 | 0.1 |
| han_110 | 0.0 | 5.9 | 2.8 | 0.5 | 10.9 | 80.0 | 0.0 | 0.0 |
| han_101 | 0.0 | 3.7 | 0.0 | 0.0 | 10.6 | 84.5 | 1.1 | 0.2 |
| han_100 | 0.0 | 3.9 | 0.0 | 0.0 | 10.7 | 85.4 | 0.0 | 0.0 |
| han_011 | 0.0 | 0.0 | 0.8 | 1.2 | 10.8 | 86.1 | 1.0 | 0.1 |
| han_010 | 0.0 | 0.0 | 0.8 | 0.9 | 10.9 | 87.3 | 0.0 | 0.0 |
| han_001 | 0.0 | 0.0 | 0.0 | 0.0 | 10.6 | 88.2 | 1.1 | 0.1 |
| han_000 | 0.0 | 0.0 | 0.0 | 0.0 | 11.2 | 88.8 | 0.0 | 0.0 |

# Start set: `neutral` (10 episodes per cell)

## Win % per target and variant (n per cell in the header)

| target | 111 | 110 | 101 | 100 | 011 | 010 | 001 | 000 | pooled win % [95% CI] | pooled loss | pooled tie | G>9 steps % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R50@50 | 30 | 30 | 60 | 60 | 30 | 30 | 30 | 30 | 37.5 [28, 48] | 30.0 | 32.5 | 5.28 |
| R50@110 | 20 | 20 | 30 | 30 | 20 | 20 | 20 | 20 | 22.5 [15, 33] | 40.0 | 37.5 | 3.05 |
| **Han DDQN (Table I)** | 86 | 86 | 70 | 71 | 56 | 56 | 53 | 54 | 66.4 (mean of the 8 rows) | 21.6 | 12.0 | - |

Variant columns: SP (height + velocity protection) ES (escape) YY (yo-yo) as bits, 1 = on.

## Full Win / Loss / Tie (%) of the full tree (`han_111`) and the weakest tree (`han_000`)

| target | variant | win | loss | tie | victory | opp_crash | defeat | crash | collision | mutual_crash | out_of_bounds | timeout |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R50@50 | han_111 | 30 | 30 | 40 | 20 | 10 | 30 | 0 | 30 | 0 | 0 | 10 |
| R50@50 | han_000 | 30 | 40 | 30 | 10 | 20 | 20 | 20 | 30 | 0 | 0 | 0 |
| R50@110 | han_111 | 20 | 40 | 40 | 20 | 0 | 40 | 0 | 0 | 0 | 0 | 40 |
| R50@110 | han_000 | 20 | 40 | 40 | 20 | 0 | 40 | 0 | 0 | 0 | 0 | 40 |

## Outcome mix per variant (%, all targets pooled): who ends the episode

| variant | n | victory (our kill) | opp_crash (bot hit the ground) | defeat (bot kill) | crash (we hit the ground) | collision | timeout | other | G>9 steps %: ours | G>9 steps %: bot |
|---|---|---|---|---|---|---|---|---|---|---|
| han_111 | 20 | 20.0 | 5.0 | 35.0 | 0.0 | 15.0 | 25.0 | 0.0 | 2.67 | 3.33 |
| han_110 | 20 | 20.0 | 5.0 | 35.0 | 0.0 | 15.0 | 25.0 | 0.0 | 2.67 | 3.33 |
| han_101 | 20 | 45.0 | 0.0 | 25.0 | 0.0 | 15.0 | 15.0 | 0.0 | 3.45 | 2.93 |
| han_100 | 20 | 45.0 | 0.0 | 25.0 | 0.0 | 15.0 | 15.0 | 0.0 | 3.45 | 2.93 |
| han_011 | 20 | 5.0 | 20.0 | 30.0 | 10.0 | 15.0 | 20.0 | 0.0 | 4.11 | 10.87 |
| han_010 | 20 | 5.0 | 20.0 | 30.0 | 10.0 | 15.0 | 20.0 | 0.0 | 4.11 | 10.87 |
| han_001 | 20 | 15.0 | 10.0 | 30.0 | 10.0 | 15.0 | 20.0 | 0.0 | 5.49 | 13.84 |
| han_000 | 20 | 15.0 | 10.0 | 30.0 | 10.0 | 15.0 | 20.0 | 0.0 | 5.49 | 13.84 |

## Bot maneuver usage (share of steps, all targets pooled)

| variant | straight | climb | lopping | split_s | attitude | position | high_yoyo | low_yoyo |
|---|---|---|---|---|---|---|---|---|
| han_111 | 0.0 | 4.8 | 1.9 | 0.7 | 12.2 | 80.4 | 0.0 | 0.0 |
| han_110 | 0.0 | 4.8 | 1.9 | 0.7 | 12.2 | 80.4 | 0.0 | 0.0 |
| han_101 | 0.0 | 4.1 | 0.0 | 0.0 | 12.4 | 83.5 | 0.0 | 0.0 |
| han_100 | 0.0 | 4.1 | 0.0 | 0.0 | 12.4 | 83.5 | 0.0 | 0.0 |
| han_011 | 0.0 | 0.0 | 0.0 | 1.0 | 12.7 | 86.3 | 0.0 | 0.0 |
| han_010 | 0.0 | 0.0 | 0.0 | 1.0 | 12.7 | 86.3 | 0.0 | 0.0 |
| han_001 | 0.0 | 0.0 | 0.0 | 0.0 | 12.1 | 87.9 | 0.0 | 0.0 |
| han_000 | 0.0 | 0.0 | 0.0 | 0.0 | 12.1 | 87.9 | 0.0 | 0.0 |

# Start set: `offensive` (10 episodes per cell)

## Win % per target and variant (n per cell in the header)

| target | 111 | 110 | 101 | 100 | 011 | 010 | 001 | 000 | pooled win % [95% CI] | pooled loss | pooled tie | G>9 steps % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R50@50 | 20 | 20 | 80 | 80 | 50 | 50 | 60 | 60 | 52.5 [42, 63] | 35.0 | 12.5 | 4.65 |
| R50@110 | 40 | 40 | 40 | 40 | 80 | 80 | 30 | 30 | 47.5 [37, 58] | 22.5 | 30.0 | 4.59 |
| **Han DDQN (Table I)** | 86 | 86 | 70 | 71 | 56 | 56 | 53 | 54 | 66.4 (mean of the 8 rows) | 21.6 | 12.0 | - |

Variant columns: SP (height + velocity protection) ES (escape) YY (yo-yo) as bits, 1 = on.

## Full Win / Loss / Tie (%) of the full tree (`han_111`) and the weakest tree (`han_000`)

| target | variant | win | loss | tie | victory | opp_crash | defeat | crash | collision | mutual_crash | out_of_bounds | timeout |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R50@50 | han_111 | 20 | 70 | 10 | 10 | 10 | 60 | 10 | 0 | 0 | 0 | 10 |
| R50@50 | han_000 | 60 | 10 | 30 | 40 | 20 | 10 | 0 | 0 | 0 | 0 | 30 |
| R50@110 | han_111 | 40 | 30 | 30 | 0 | 40 | 20 | 10 | 10 | 0 | 0 | 20 |
| R50@110 | han_000 | 30 | 20 | 50 | 30 | 0 | 20 | 0 | 0 | 0 | 0 | 50 |

## Outcome mix per variant (%, all targets pooled): who ends the episode

| variant | n | victory (our kill) | opp_crash (bot hit the ground) | defeat (bot kill) | crash (we hit the ground) | collision | timeout | other | G>9 steps %: ours | G>9 steps %: bot |
|---|---|---|---|---|---|---|---|---|---|---|
| han_111 | 20 | 5.0 | 25.0 | 40.0 | 10.0 | 5.0 | 15.0 | 0.0 | 5.48 | 6.77 |
| han_110 | 20 | 5.0 | 25.0 | 40.0 | 10.0 | 5.0 | 15.0 | 0.0 | 5.48 | 6.77 |
| han_101 | 20 | 60.0 | 0.0 | 15.0 | 0.0 | 0.0 | 25.0 | 0.0 | 1.88 | 1.05 |
| han_100 | 20 | 60.0 | 0.0 | 15.0 | 0.0 | 0.0 | 25.0 | 0.0 | 1.88 | 1.05 |
| han_011 | 20 | 5.0 | 60.0 | 30.0 | 5.0 | 0.0 | 0.0 | 0.0 | 6.64 | 15.33 |
| han_010 | 20 | 5.0 | 60.0 | 30.0 | 5.0 | 0.0 | 0.0 | 0.0 | 6.64 | 15.33 |
| han_001 | 20 | 35.0 | 10.0 | 15.0 | 0.0 | 0.0 | 40.0 | 0.0 | 4.99 | 12.37 |
| han_000 | 20 | 35.0 | 10.0 | 15.0 | 0.0 | 0.0 | 40.0 | 0.0 | 4.99 | 12.37 |

## Bot maneuver usage (share of steps, all targets pooled)

| variant | straight | climb | lopping | split_s | attitude | position | high_yoyo | low_yoyo |
|---|---|---|---|---|---|---|---|---|
| han_111 | 0.0 | 11.3 | 9.5 | 9.2 | 7.0 | 63.0 | 0.0 | 0.0 |
| han_110 | 0.0 | 11.3 | 9.5 | 9.2 | 7.0 | 63.0 | 0.0 | 0.0 |
| han_101 | 0.0 | 1.8 | 0.0 | 0.0 | 0.8 | 97.4 | 0.0 | 0.0 |
| han_100 | 0.0 | 1.8 | 0.0 | 0.0 | 0.8 | 97.4 | 0.0 | 0.0 |
| han_011 | 0.0 | 0.0 | 7.6 | 16.3 | 7.7 | 68.5 | 0.0 | 0.0 |
| han_010 | 0.0 | 0.0 | 7.6 | 16.3 | 7.7 | 68.5 | 0.0 | 0.0 |
| han_001 | 0.0 | 0.0 | 0.0 | 0.0 | 1.1 | 98.9 | 0.0 | 0.0 |
| han_000 | 0.0 | 0.0 | 0.0 | 0.0 | 1.1 | 98.9 | 0.0 | 0.0 |

# Start set: `defensive` (10 episodes per cell)

## Win % per target and variant (n per cell in the header)

| target | 111 | 110 | 101 | 100 | 011 | 010 | 001 | 000 | pooled win % [95% CI] | pooled loss | pooled tie | G>9 steps % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R50@50 | 40 | 40 | 100 | 100 | 70 | 70 | 100 | 100 | 77.5 [67, 85] | 22.5 | 0.0 | 9.01 |
| R50@110 | 20 | 20 | 100 | 100 | 100 | 100 | 70 | 70 | 72.5 [62, 81] | 12.5 | 15.0 | 14.82 |
| **Han DDQN (Table I)** | 86 | 86 | 70 | 71 | 56 | 56 | 53 | 54 | 66.4 (mean of the 8 rows) | 21.6 | 12.0 | - |

Variant columns: SP (height + velocity protection) ES (escape) YY (yo-yo) as bits, 1 = on.

## Full Win / Loss / Tie (%) of the full tree (`han_111`) and the weakest tree (`han_000`)

| target | variant | win | loss | tie | victory | opp_crash | defeat | crash | collision | mutual_crash | out_of_bounds | timeout |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R50@50 | han_111 | 40 | 60 | 0 | 10 | 30 | 10 | 50 | 0 | 0 | 0 | 0 |
| R50@50 | han_000 | 100 | 0 | 0 | 80 | 20 | 0 | 0 | 0 | 0 | 0 | 0 |
| R50@110 | han_111 | 20 | 50 | 30 | 10 | 10 | 40 | 10 | 0 | 0 | 0 | 30 |
| R50@110 | han_000 | 70 | 0 | 30 | 70 | 0 | 0 | 0 | 0 | 0 | 0 | 30 |

## Outcome mix per variant (%, all targets pooled): who ends the episode

| variant | n | victory (our kill) | opp_crash (bot hit the ground) | defeat (bot kill) | crash (we hit the ground) | collision | timeout | other | G>9 steps %: ours | G>9 steps %: bot |
|---|---|---|---|---|---|---|---|---|---|---|
| han_111 | 20 | 10.0 | 20.0 | 25.0 | 30.0 | 0.0 | 15.0 | 0.0 | 7.20 | 7.59 |
| han_110 | 20 | 10.0 | 20.0 | 25.0 | 30.0 | 0.0 | 15.0 | 0.0 | 7.20 | 7.59 |
| han_101 | 20 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 11.03 | 4.61 |
| han_100 | 20 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 11.03 | 4.61 |
| han_011 | 20 | 5.0 | 80.0 | 0.0 | 15.0 | 0.0 | 0.0 | 0.0 | 12.02 | 14.16 |
| han_010 | 20 | 5.0 | 80.0 | 0.0 | 15.0 | 0.0 | 0.0 | 0.0 | 12.02 | 14.16 |
| han_001 | 20 | 75.0 | 10.0 | 0.0 | 0.0 | 0.0 | 15.0 | 0.0 | 18.68 | 24.91 |
| han_000 | 20 | 75.0 | 10.0 | 0.0 | 0.0 | 0.0 | 15.0 | 0.0 | 18.68 | 24.91 |

## Bot maneuver usage (share of steps, all targets pooled)

| variant | straight | climb | lopping | split_s | attitude | position | high_yoyo | low_yoyo |
|---|---|---|---|---|---|---|---|---|
| han_111 | 0.0 | 10.3 | 5.8 | 1.5 | 15.1 | 67.3 | 0.0 | 0.0 |
| han_110 | 0.0 | 10.3 | 5.8 | 1.5 | 15.1 | 67.3 | 0.0 | 0.0 |
| han_101 | 0.0 | 7.8 | 0.0 | 0.0 | 18.3 | 74.0 | 0.0 | 0.0 |
| han_100 | 0.0 | 7.8 | 0.0 | 0.0 | 18.3 | 74.0 | 0.0 | 0.0 |
| han_011 | 0.0 | 0.0 | 1.9 | 7.1 | 18.3 | 72.7 | 0.0 | 0.0 |
| han_010 | 0.0 | 0.0 | 1.9 | 7.1 | 18.3 | 72.7 | 0.0 | 0.0 |
| han_001 | 0.0 | 0.0 | 0.0 | 0.0 | 12.5 | 87.5 | 0.0 | 0.0 |
| han_000 | 0.0 | 0.0 | 0.0 | 0.0 | 12.5 | 87.5 | 0.0 | 0.0 |

