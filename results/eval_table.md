| Policy | Seed | Return (mean ± std) |
|---|---|---|
| full | 0 | -158.2 ± 78.9 |
| full | 1 | -151.6 ± 79.9 |
| full | 2 | -152.9 ± 79.5 |
| no_vel | 0 | -1230.5 ± 347.9 |
| no_vel | 1 | -1212.1 ± 293.0 |
| no_vel | 2 | -1200.4 ± 222.9 |
| stack | 0 | -152.3 ± 83.8 |
| stack | 1 | -150.8 ± 81.9 |
| stack | 2 | -155.1 ± 83.4 |
| random | – | -1209.9 ± 307.7 |

20 episodes per row, reset seeds 1000–1019; SAC policies use deterministic actions, random samples the action space seeded per episode. std is the population std (ddof=0).
