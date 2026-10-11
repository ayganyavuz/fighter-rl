# Eval summary — pool78_all_20261011.json

Config `stage1_4_stage4`, 10 episodes per (target, opponent, geometry) cell, deterministic. Targets: S12_final, S14_35M, S14_final.

## Botlara karşı (6 scripted bot) — 6 rakip

| Hedef | n | Win% | Defeat% | Çarpışma% | Çakılma% | RakipÇak% | Timeout% |
|---|---|---|---|---|---|---|---|
| S12_final | 240 | 98.3 | 0.0 | 1.7 | 0.0 | 0.0 | 0.0 |
| S14_35M | 240 | 94.6 | 0.0 | 5.4 | 0.0 | 0.0 | 0.0 |
| S14_final | 240 | 98.3 | 0.0 | 1.7 | 0.0 | 0.0 | 0.0 |

Başlangıca göre Win% / Defeat% / Çarpışma% / Çakılma%:

| Başlangıç | S12_final | S14_35M | S14_final |
|---|---|---|---|
| RANDOM | 100.0 / 0.0 / 0.0 / 0.0 | 95.0 / 0.0 / 5.0 / 0.0 | 98.3 / 0.0 / 1.7 / 0.0 |
| NEUTRAL | 93.3 / 0.0 / 6.7 / 0.0 | 83.3 / 0.0 / 16.7 / 0.0 | 95.0 / 0.0 / 5.0 / 0.0 |
| OFFENSIVE | 100.0 / 0.0 / 0.0 / 0.0 | 100.0 / 0.0 / 0.0 / 0.0 | 100.0 / 0.0 / 0.0 / 0.0 |
| DEFENSIVE | 100.0 / 0.0 / 0.0 / 0.0 | 100.0 / 0.0 / 0.0 / 0.0 | 100.0 / 0.0 / 0.0 / 0.0 |

Ort. metrikler (biz vs rakip, maç başına):

| Başlangıç | S12_final | S14_35M | S14_final |
|---|---|---|---|
| RANDOM | E 39513 vs 23463; Üst. 636 vs 37; WEZ 16.5 vs 0.0; Fine 12.8 vs 0.0; VF 8.8 vs 0.0 | E 39493 vs 21366; Üst. 659 vs 41; WEZ 16.1 vs 0.4; Fine 9.8 vs 0.0; VF 2.4 vs 0.0 | E 40054 vs 23734; Üst. 634 vs 33; WEZ 16.4 vs 0.3; Fine 10.8 vs 0.0; VF 3.5 vs 0.0 |
| NEUTRAL | E 31006 vs 23616; Üst. 190 vs 8; WEZ 18.5 vs 1.9; Fine 5.0 vs 0.0; VF 1.9 vs 0.0 | E 30929 vs 23594; Üst. 259 vs 37; WEZ 16.3 vs 3.2; Fine 5.6 vs 0.3; VF 1.1 vs 0.0 | E 30778 vs 23632; Üst. 203 vs 11; WEZ 17.2 vs 1.0; Fine 6.9 vs 0.0; VF 1.2 vs 0.0 |
| OFFENSIVE | E 37302 vs 22665; Üst. 270 vs 0; WEZ 16.0 vs 0.0; Fine 15.7 vs 0.0; VF 11.4 vs 0.0 | E 37071 vs 22606; Üst. 283 vs 0; WEZ 16.0 vs 0.0; Fine 14.8 vs 0.0; VF 6.0 vs 0.0 | E 37460 vs 22754; Üst. 269 vs 0; WEZ 16.0 vs 0.0; Fine 13.9 vs 0.0; VF 5.9 vs 0.0 |
| DEFENSIVE | E 32553 vs 22303; Üst. 388 vs 204; WEZ 16.0 vs 0.7; Fine 12.5 vs 0.0; VF 7.5 vs 0.0 | E 36651 vs 23506; Üst. 532 vs 189; WEZ 16.1 vs 0.9; Fine 11.5 vs 0.1; VF 3.4 vs 0.0 | E 36321 vs 22628; Üst. 499 vs 202; WEZ 16.0 vs 0.0; Fine 14.1 vs 0.0; VF 4.7 vs 0.0 |
| ALL | E 35093 vs 23012; Üst. 371 vs 62; WEZ 16.7 vs 0.7; Fine 11.5 vs 0.0; VF 7.4 vs 0.0 | E 36036 vs 22768; Üst. 433 vs 67; WEZ 16.1 vs 1.1; Fine 10.4 vs 0.1; VF 3.2 vs 0.0 | E 36153 vs 23187; Üst. 401 vs 61; WEZ 16.4 vs 0.3; Fine 11.4 vs 0.0; VF 3.8 vs 0.0 |

## RL havuzuna karşı — 78 rakip

| Hedef | n | Win% | Defeat% | Çarpışma% | Çakılma% | RakipÇak% | Timeout% |
|---|---|---|---|---|---|---|---|
| S12_final | 3120 | 78.3 | 4.9 | 4.0 | 9.2 | 3.7 | 0.0 |
| S14_35M | 3120 | 81.6 | 4.4 | 5.8 | 4.5 | 3.3 | 0.3 |
| S14_final | 3120 | 84.8 | 2.5 | 5.8 | 3.2 | 3.6 | 0.1 |

Başlangıca göre Win% / Defeat% / Çarpışma% / Çakılma%:

| Başlangıç | S12_final | S14_35M | S14_final |
|---|---|---|---|
| RANDOM | 82.8 / 2.8 / 4.9 / 6.4 | 84.7 / 2.2 / 9.5 / 2.7 | 83.7 / 1.7 / 10.9 / 1.3 |
| NEUTRAL | 87.4 / 1.2 / 5.5 / 4.2 | 80.0 / 5.0 / 9.0 / 3.5 | 86.4 / 0.9 / 7.4 / 2.9 |
| OFFENSIVE | 97.3 / 0.0 / 0.1 / 2.4 | 99.9 / 0.0 / 0.0 / 0.0 | 99.9 / 0.0 / 0.0 / 0.1 |
| DEFENSIVE | 45.6 / 15.5 / 5.4 / 23.6 | 61.8 / 10.5 / 4.7 / 11.9 | 69.1 / 7.4 / 5.0 / 8.3 |

Ort. metrikler (biz vs rakip, maç başına):

| Başlangıç | S12_final | S14_35M | S14_final |
|---|---|---|---|
| RANDOM | E 28836 vs 20501; Üst. 457 vs 126; WEZ 17.5 vs 2.4; Fine 3.9 vs 0.2; VF 0.6 vs 0.0 | E 30468 vs 21673; Üst. 428 vs 90; WEZ 17.0 vs 2.4; Fine 1.4 vs 0.1; VF 0.2 vs 0.0 | E 29778 vs 20711; Üst. 491 vs 97; WEZ 17.9 vs 2.4; Fine 2.7 vs 0.1; VF 0.3 vs 0.0 |
| NEUTRAL | E 27069 vs 23048; Üst. 220 vs 60; WEZ 17.6 vs 1.9; Fine 1.8 vs 0.1; VF 0.2 vs 0.0 | E 26572 vs 21850; Üst. 255 vs 96; WEZ 15.4 vs 2.9; Fine 1.2 vs 0.1; VF 0.2 vs 0.0 | E 26887 vs 21549; Üst. 288 vs 51; WEZ 17.6 vs 1.5; Fine 2.6 vs 0.1; VF 0.3 vs 0.0 |
| OFFENSIVE | E 29346 vs 18994; Üst. 168 vs 7; WEZ 15.9 vs 0.0; Fine 2.5 vs 0.0; VF 0.3 vs 0.0 | E 29769 vs 19613; Üst. 159 vs 1; WEZ 16.0 vs 0.0; Fine 1.2 vs 0.0; VF 0.1 vs 0.0 | E 29705 vs 19319; Üst. 163 vs 0; WEZ 16.1 vs 0.0; Fine 7.1 vs 0.0; VF 0.9 vs 0.0 |
| DEFENSIVE | E 21406 vs 15131; Üst. 267 vs 396; WEZ 8.5 vs 6.1; Fine 0.8 vs 0.2; VF 0.1 vs 0.0 | E 20880 vs 14805; Üst. 340 vs 439; WEZ 10.9 vs 3.5; Fine 0.8 vs 0.1; VF 0.1 vs 0.0 | E 18967 vs 12914; Üst. 343 vs 392; WEZ 12.7 vs 2.2; Fine 1.6 vs 0.1; VF 0.2 vs 0.0 |
| ALL | E 26664 vs 19419; Üst. 278 vs 147; WEZ 14.9 vs 2.6; Fine 2.2 vs 0.1; VF 0.3 vs 0.0 | E 26922 vs 19485; Üst. 296 vs 156; WEZ 14.8 vs 2.2; Fine 1.1 vs 0.1; VF 0.1 vs 0.0 | E 26334 vs 18623; Üst. 321 vs 135; WEZ 16.1 vs 1.5; Fine 3.5 vs 0.1; VF 0.4 vs 0.0 |

## Bot bazında Win% (tüm geometriler)

| Bot | S12_final | S14_35M | S14_final |
|---|---|---|---|
| aggressive | 100.0 (0 çarpışma) | 90.0 (4 çarpışma) | 97.5 (1 çarpışma) |
| break_extend | 97.5 (1 çarpışma) | 95.0 (2 çarpışma) | 100.0 (0 çarpışma) |
| defensive | 100.0 (0 çarpışma) | 95.0 (2 çarpışma) | 100.0 (0 çarpışma) |
| jinking | 97.5 (1 çarpışma) | 97.5 (1 çarpışma) | 100.0 (0 çarpışma) |
| straight | 95.0 (2 çarpışma) | 95.0 (2 çarpışma) | 95.0 (2 çarpışma) |
| weaving | 100.0 (0 çarpışma) | 95.0 (2 çarpışma) | 97.5 (1 çarpışma) |

## Havuz koşusuna göre Win% / Defeat%

| Koşu | S12_final | S14_35M | S14_final |
|---|---|---|---|
| 20260914_003101 | 80.5 / 4.3 | 86.3 / 3.3 | 90.3 / 2.0 |
| 20260916_204943 | 80.3 / 5.8 | 83.7 / 4.5 | 84.8 / 2.5 |
| 20260918_040439 | 77.6 / 5.7 | 82.6 / 4.3 | 86.9 / 2.8 |
| 20260921_140802 | 79.1 / 4.2 | 79.1 / 4.6 | 84.1 / 2.4 |
| 20260930_010732 | 72.3 / 4.1 | 75.0 / 5.7 | 74.8 / 3.0 |

## En zor 5 rakip (Win%)

- **S12_final**: 20260930_010732/34999552 (58%), 20260930_010732/29999616 (62%), 20260930_010732/39999488 (62%), 20260918_040439/29999616 (65%), 20260930_010732/54999296 (65%)
- **S14_35M**: 20260930_010732/29999616 (65%), 20260930_010732/44999424 (65%), 20260921_140802/89998848 (68%), 20260930_010732/34999552 (68%), 20260918_040439/84998912 (70%)
- **S14_final**: 20260930_010732/34999552 (58%), 20260930_010732/39999488 (68%), 20260916_204943/49999360 (70%), 20260916_204943/44999424 (72%), 20260930_010732/29999616 (72%)

