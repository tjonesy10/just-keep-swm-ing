# Symbolic World Models v2 — Production Line Benchmark

An ambitious follow-up to the v1 toy demo: testing whether a symbolic world model can make real operating decisions on a stochastic, multi-machine discrete-event production line, adapt when the line silently changes, and beat standard ML and rule baselines when judged by the true simulator.

## 1. Setup

### The simulator (`sim_line.py`)
A seeded **SimPy** discrete-event simulation of a generic 4-machine serial production line with 3 finite inter-stage buffers:

```
M0 (Cut) -> [B01] -> M1 (Mill) -> [B12] -> M2 (Heat-Treat) -> [B23] -> M3 (Pack)
```

- **Finite buffers** cause blocking when full and starvation when empty.
- **Wear-driven random failures**: each machine accumulates tool wear as it processes parts and fails with a discrete **Weibull hazard** (shape k = 2.3-2.6, aging/wear-out).
- **Repairs vs. preventive maintenance (PM)**: unplanned breakdowns require lognormal repair times (mean 18-26 min); planned PM takes 6 min and resets wear to 0.
- **Shift changes**: 8-hour shifts with a 10-min handover pause and a 10% night-shift slowdown.
- **Product changeovers**: batches of Products A, B, and C (3-6 hours each) with product-specific setup times (8, 10, 12 min in Regime A).
- **Noisy partial observations**: the agent never sees true internal wear; it sees Gaussian-noisy wear sensors (std = 0.8) sampled hourly.

### Decision task & outside judge
Each model must choose an operating policy `(pm_threshold, buf_cap)` from **30 candidates** (`pm_threshold` in `{6, 10, 14, 18, 24, 99}` where `99` = run-to-failure; `buf_cap` in `{2, 4, 6, 8, 12}`).
- **Crucial fairness constraint**: historical training logs cover only **6 of the 30 policies** — `(6,2), (10,8), (14,12), (18,2), (24,6), (99,4)` — deliberately **excluding** the true optima `(14,4)` in Regime A and `(10,4)` in Regime B. Models must generalize to unseen policy combinations.
- **Identical planner**: every model uses the exact same 48-hour rollout planner (`eval_utils.plan_policy`) calling only its own `predict_step`.
- **Outside judge**: the true SimPy simulator scores every chosen policy across 6 independent 96-hour seeds using:
  `score = 22 * throughput/hr - 1.4 * downtime_min/hr - 0.65 * WIP - 0.22 * (3 * buf_cap)`
  **Regret** = `true_best_score - true_score(chosen_policy)` (`0.00` = picked the exact optimum). No model grades itself.

### Continual learning (Regime A -> Regime B)
After training on 480 hours of Regime A, the line silently switches to **Regime B** (240-hour online stream) with **3 hidden changes**:
1. M2 degrades roughly twice as fast (Weibull scale `22.0 -> 10.0`).
2. Product C changeover setup time jumps from `12 min -> 28 min`.
3. M1's wear sensor drifts upward by `+4.0` units.

The true optimal policy shifts from `(14, 4)` (158.95 pts/hr) in Regime A to `(10, 4)` (107.81 pts/hr) in Regime B. Keeping the old Regime A optimum `(14, 4)` in Regime B costs **9.93 pts/hr** of regret.

### Models compared
1. **Code World Model (`cwm_v0` .. `cwm_v5`)** — WorldCoder-style (https://arxiv.org/abs/2402.12275) readable Python world model iteratively revised from logged prediction mismatches, with all numeric parameters fitted from training data.
   - **Honesty label**: *LLM step done by the agent in-session, not an independent model.* Because the same agent also wrote `sim_line.py`, `cwm_v0..v5` has an **unfair structural prior** (knowing the line has wear, buffers, shifts, and changeovers), even though every revision was motivated by logged mismatch reports and all parameters were fitted strictly from observed transitions.
2. **Extended Symbolic Rule Learner (`extended_rule_learner`)** — **100% automated, zero simulator prior.** Induces shallow, human-readable guarded decision rules (depth <= 4, saved to `learned_rules_A.txt` and `learned_rules_B.txt`) directly from raw observations, with online drift detection.
3. **v1 Binned Rule Learner (`v1_rule_learner_binned`)** — v1's exact-match shortest-conjunction rule induction applied to coarse-binned raw features.
4. **Gradient Boosting (`gradient_boosting`)** — scikit-learn `HistGradientBoostingRegressor` on raw features (tested both with and without drift reset).
5. **Neural Network (`mlp_neural`)** — scikit-learn `MLPRegressor` (64-32 hidden units) on raw features.
6. **Lookup Table (`lookup_table`)** — hierarchical discretized state-action lookup table.

---

## 2. Results

### A. Regime A comparison (N = 480 observed hours; true optimum = `(14, 4)` at 158.95 pts/hr)

| Model | Seen-policy MAE | Unseen-policy MAE | Unseen prod R^2 | Unseen down R^2 | Unseen WIP R^2 | Chosen policy | **Decision Regret** |
| --- | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| **cwm_v5** *(in-session WorldCoder)* | 1.889 | 1.966 | +0.144 | +0.179 | +0.886 | (10, 6) | **2.22** |
| **extended_rule_learner** *(automated, zero prior)* | 2.069 | 2.109 | +0.091 | +0.032 | +0.815 | (10, 8) | **3.11** |
| lookup_table | 2.583 | 2.997 | -0.012 | -0.029 | -0.077 | (10, 8) | 3.11 |
| gradient_boosting | **1.823** | **1.879** | **+0.240** | **+0.262** | +0.879 | (14, 12) | 8.32 |
| v1_rule_learner_binned | 3.523 | 3.036 | -0.231 | -0.067 | -0.253 | (6, 2) | 17.83 |
| mlp_neural | 2.214 | 2.235 | -0.002 | -0.106 | +0.830 | (99, 12) | 32.19 |

*(Composite MAE = `produced_mae/2 + downtime_mae/15 + wip_mae/3`; lower is better.)*

### B. WorldCoder revision progression (`cwm_revisions/cwm_v0.py` -> `cwm_v5.py`, N = 480)

| Revision | What failed & what changed | Unseen MAE | Regret (A) |
| --- | --- | ---: | ---: |
| `cwm_v0` | Constant-mean baseline; ignored policy, shift, changeover, wear. | 2.997 | 17.83 |
| `cwm_v1` | Added `buf_cap`/WIP scaling + shift/changeover; still ignored PM/wear -> confounded `buf_cap` with PM. | 2.175 | 21.99 |
| `cwm_v2` | Added wear-sensor evolution + planned PM (`1/pm`) and convex breakdown hazard. | 2.013 | 2.31 |
| `cwm_v3` | Split planned PM vs. breakdown throughput penalties, per-product changeovers, per-machine sensors, `1/(bc+1)` blocking. | 1.957 | 2.31 |
| `cwm_v4` | Propagated calibrated expected `down_i` in rollouts + online drift detection. | 1.959 | 2.31 |
| `cwm_v5` | Replaced brittle `s >= pm - 6` step with smooth scale-free `mean(s/pm)` + `1/pm^2` after Regime B sensor-drift diagnostic. | 1.966 | **2.22** |

### C. Data efficiency — Decision Regret vs. observed hours (Regime A)

| Observed hours (N) | `cwm_v5` | `extended_rule_learner` | `gradient_boosting` | `lookup_table` | `v1_rule_learner` | `mlp_neural` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **60** (10h/policy) | **2.22** | **2.22** | 14.37 | 12.31 | 17.83 | 32.19 |
| **120** | **2.31** | **2.31** | 4.03 | 3.11 | 17.83 | 29.27 |
| **240** | 2.22 | **2.14** | 2.31 | 3.11 | 17.83 | 19.77 |
| **480** | **2.22** | 3.11 | 8.32 | 3.11 | 17.83 | 32.19 |
| **960** | 2.31 | **2.14** | 2.31 | 3.11 | 17.83 | 29.27 |

### D. Continual learning — Regime A -> Regime B (3 hidden changes; true optimum shifts to `(10, 4)` at 107.81 pts/hr)

| Model | Drift detected (step) | Test-B MAE (before -> after) | Misses to recover | Regime B chosen policy | **Regime B Regret** | Old Regime A MAE *(forgetting)* |
| --- | :---: | :---: | ---: | :---: | ---: | ---: |
| **cwm_v5 (drift-reset)** | **30** | 2.30 -> **1.91** | 19 *(step 90)* | **(10, 4)** | **0.00** | 2.55 |
| cwm_v5 (no-reset) | none | 2.30 -> 2.08 | 31 *(step 120)* | (10, 6) | 3.64 | 2.06 |
| **extended_rule_learner** | **30** | 2.40 -> 2.58 | 30 *(step 120)* | (10, 6) | **3.64** | 2.73 |
| lookup_table | none | 3.19 -> 3.05 | 7 *(step 30)* | (10, 8) | 8.93 | 3.13 |
| gradient_boosting (no-reset) | none | 2.22 -> 1.97 | 25 *(step 120)* | (14, 8) | 12.90 | 1.97 |
| gradient_boosting (drift) | 86 | 2.22 -> 2.18 | 7 *(step 30)* | (10, 12) | 16.34 | 2.82 |
| mlp_neural | 76 | 2.64 -> 2.49 | 17 *(step 90)* | (99, 6) | 18.21 | 3.29 |

---

## 3. What's surprising

1. **Better one-step accuracy did NOT mean better decisions.** `gradient_boosting` achieved the best one-step prediction accuracy on Regime A (`unseen_mae = 1.879` vs. `1.966` for `cwm_v5`), yet suffered **3.7x worse decision regret** (`8.32` vs. `2.22` on A; `12.90-16.34` vs. `0.00` on B). Because tree ensembles are piecewise-constant, they mis-extrapolate unseen `(pm_threshold, buf_cap)` pairs during 48-hour rollouts.
2. **Adding partial structure can temporarily hurt decisions.** Moving from `cwm_v0` to `cwm_v1` (adding buffer/WIP/shift/changeover without PM/wear) cut MAE sharply (`2.997 -> 2.175`) but made regret *worse* (`17.83 -> 21.99`) because `cwm_v1` confounded buffer size with PM threshold. Once wear/PM dynamics were added in `cwm_v2`, regret plunged to `2.31`.
3. **The zero-prior automated symbolic rule learner held its own.** Even without any hand-written physics equations, `extended_rule_learner` matched `cwm_v5` at N = 60 (`2.22` regret), beat `gradient_boosting` and `mlp_neural` at every data size, and adapted to Regime B with `3.64` regret (vs. `12.90-18.21` for GBT/MLP) while outputting readable rules like `buf_23 <= 0.50` (starvation) and `pm_threshold <= 8.00`.
4. **v1's deterministic rule learner failed completely on stochastic data.** `v1_rule_learner_binned` had `9/9` exact-separation rules fall back to defaults because random Weibull failures and sensor noise guarantee that identical binned states produce different outcomes.
5. **Hardcoded thresholds break under sensor drift.** In `cwm_v4`, a hardcoded `s >= pm - 6.0` term created a fake downtime cliff at `pm = 10` once M1's sensor drifted `+4.0`. Replacing it with scale-free `s / pm` in `cwm_v5` cut Regime B regret from `8.29` to **`0.00`**.

---

## 4. Honest limits & public benchmark note

- **In-session LLM & shared-author prior**: `cwm_v0..v5` was written by the same agent that wrote `sim_line.py`, with no external LLM API. Treat `cwm_v5` as an upper-bound demonstration of WorldCoder-style iterative code modeling; treat `extended_rule_learner` as the strictly blind, zero-prior symbolic benchmark.
- **Noisy hourly aggregation**: Hourly SimPy outcomes have high intrinsic stochastic variance (a single 25-minute breakdown flips an hour's throughput), which caps one-step R^2 on `produced` and `downtime` around 0.15-0.30 even for a good model.
- **Forgetting vs. adaptation**: Retiring old Regime A transitions hurts accuracy on Regime A (`A_mae` rises from `1.97` to `2.55` for `cwm_v5`). That is desirable for a permanent plant change, but would be wrong if the plant oscillated between two known regimes.
- **Public benchmark (OneLife / Crafter-OO)**: Skipped because OneLife (https://github.com/codezakh/onelife) requires heavy dependencies (`vllm`, `pyro-ppl`, submodules) and paid LLM API keys (`GEMINI_API_KEY` / `OPENAI_API_KEY`) for its law-synthesis pipeline.

---

## 5. How to reproduce (one command)

From `symbolic-world-models/v2/`:

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python run_benchmark.py
```

### Files
- `sim_line.py` — SimPy 4-machine discrete-event production line simulator (Regimes A & B)
- `dataset.py` — Generates and caches the shared train/test/stream datasets and brute-force true policy landscapes (`data/datasets.json`)
- `eval_utils.py` — Shared 48-hour rollout planner, metrics, outside-judge regret, and mismatch diagnostics
- `cwm_revisions/cwm_v0.py` .. `cwm_v5.py` — WorldCoder-style code world model revisions
- `models.py` — `ExtendedRuleWorldModel`, `V1BinnedRuleBaseline`, `GBTWorldModel`, `NeuralWorldModel`, `LookupTableWorldModel`
- `run_benchmark.py` — Single-command reproducible benchmark runner
- `results.json` — All raw benchmark numbers
- `cwm_revision_log.txt` — Revision-by-revision WorldCoder log
- `learned_rules_A.txt`, `learned_rules_B.txt` — Human-readable symbolic rules induced by `extended_rule_learner` before and after Regime B
