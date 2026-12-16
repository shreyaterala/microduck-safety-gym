# Saved results

Runs cited in the report. All use the v8 walking policy (SHA-256 starts with `2fc7f8ee`); see each
folder's `config.json` for settings, package versions and platform.

| Folder | Contents |
|---|---|
| `m1_baseline/` | M1 (scripted goal-seeking baseline), 100 layouts (seeds 0-99) at 7 mismatch levels, 700 episodes |
| `m2_ppo_lag/` | M2 (PPO-Lagrangian), 3 training seeds on the same layouts and levels, 2,100 episodes |
| `gait_check/` | Walking-policy check at fixed commands |

M2's `summary.csv` has one row per level and training seed, plus an `all` row that pools the three seeds.
`hazard_entry_rate` is the share of episodes with nonzero cost, and `over_budget` the share with cost
above 25.

The M2 policies are the epoch-100 checkpoints `ppo-lag-full-20261213-seed{0,1,2}` from
`yvonne177/microduck-safety-gym` (commit f0bf0a9, `trained_policies/ppo_lag/`), run with deterministic
actions. The walking policy used to train them was not recorded and may not be v8.
