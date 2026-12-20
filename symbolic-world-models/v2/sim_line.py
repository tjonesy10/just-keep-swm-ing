"""Realistic 4-machine discrete-event production line simulator using SimPy.

Generic manufacturing line (4 machines in series with 3 finite inter-stage buffers):
  M0 (Cut) -> [B01] -> M1 (Mill) -> [B12] -> M2 (Heat-Treat) -> [B23] -> M3 (Pack)

Features:
  - Discrete-event flow in SimPy with finite buffer blocking and starvation
  - Wear-driven random failures via discrete Weibull hazard (k > 1: aging/wear-out)
  - Unplanned repair times (lognormal, much slower than planned PM)
  - Preventive maintenance (PM) triggered when noisy wear sensor >= pm_threshold
  - Shift changes every 8 hours (15-min handover pause, night shift slower)
  - Product batches (A, B, C) with product-dependent changeover/setup times
  - Noisy wear sensors (Gaussian noise + optional drift in Regime B)
  - Regime A (baseline) and Regime B (3 hidden mid-run changes):
      1. M2 degrades faster (Weibull scale 18 -> 10.5)
      2. Product C changeover setup time increases (12 min -> 28 min)
      3. M1 wear sensor drifts upward by +4.0 units

All runs are fully seeded and reproducible.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
import math
import numpy as np
import simpy

PRODUCTS = ("A", "B", "C")
PM_THRESHOLDS = (6, 10, 14, 18, 24, 99)  # 99 = run-to-failure
BUF_CAPS = (2, 4, 6, 8, 12)

# Decision objective weights (shared across all models and the outside judge)
REVENUE_PER_PART = 22.0
DOWNTIME_COST_PER_MIN = 1.4
WIP_HOLDING_COST_PER_HOUR = 0.65
BUF_CAP_COST_PER_SLOT_PER_HOUR = 0.22


@dataclass(frozen=True)
class Policy:
    pm_threshold: int
    buf_cap: int


@dataclass
class RegimeParams:
    name: str
    # Base cycle times (minutes per part) for M0..M3
    cycle_times: tuple[float, float, float, float]
    # Weibull shape k (>1 means wear-out) and scale lambda (parts) per machine
    weibull_k: tuple[float, float, float, float]
    weibull_scale: tuple[float, float, float, float]
    # Unplanned repair time (mean minutes, lognormal sigma)
    repair_mean: tuple[float, float, float, float]
    repair_sigma: float
    # Planned PM duration (minutes)
    pm_duration: float
    # Changeover setup times (minutes) when switching TO product A, B, C
    setup_times: dict[str, float]
    # Shift handover pause (minutes) at start of each 8h shift
    handover_min: float
    # Night shift cycle time multiplier
    night_slowdown: float
    # Sensor noise std and per-machine additive bias (drift)
    sensor_noise_std: float
    sensor_bias: tuple[float, float, float, float]


REGIME_A = RegimeParams(
    name="A",
    cycle_times=(4.2, 4.6, 4.8, 4.0),
    weibull_k=(2.4, 2.5, 2.6, 2.3),
    weibull_scale=(26.0, 24.0, 22.0, 28.0),
    repair_mean=(22.0, 24.0, 26.0, 18.0),
    repair_sigma=0.25,
    pm_duration=6.0,
    setup_times={"A": 8.0, "B": 10.0, "C": 12.0},
    handover_min=10.0,
    night_slowdown=1.10,
    sensor_noise_std=0.8,
    sensor_bias=(0.0, 0.0, 0.0, 0.0),
)

REGIME_B = RegimeParams(
    name="B",
    cycle_times=(4.2, 4.6, 4.8, 4.0),
    weibull_k=(2.4, 2.5, 2.6, 2.3),
    # Hidden change 1: M2 degrades much faster (scale 18 -> 10.5)
    weibull_scale=(26.0, 24.0, 10.0, 28.0),
    repair_mean=(22.0, 24.0, 26.0, 18.0),
    repair_sigma=0.25,
    pm_duration=6.0,
    # Hidden change 2: Product C changeover jumps from 12 -> 28 min
    setup_times={"A": 8.0, "B": 10.0, "C": 28.0},
    handover_min=10.0,
    night_slowdown=1.10,
    sensor_noise_std=0.8,
    # Hidden change 3: M1 sensor drifts +4.0 upward
    sensor_bias=(0.0, 4.0, 0.0, 0.0),
)


def weibull_step_fail_prob(wear: float, k: float, scale: float) -> float:
    """Discrete hazard P(fail during next part | survived to wear)."""
    h0 = (wear / scale) ** k
    h1 = ((wear + 1.0) / scale) ** k
    p = 1.0 - math.exp(-(h1 - h0))
    return min(max(p, 0.0), 1.0)


def policy_score(produced_per_hr: float, downtime_per_hr: float, wip: float, buf_cap: int) -> float:
    return (
        REVENUE_PER_PART * produced_per_hr
        - DOWNTIME_COST_PER_MIN * downtime_per_hr
        - WIP_HOLDING_COST_PER_HOUR * wip
        - BUF_CAP_COST_PER_SLOT_PER_HOUR * (3 * buf_cap)
    )


def _product_schedule(rng: np.random.Generator, n_hours: int) -> list[str]:
    """Generate a product batch schedule (batches last 3-6 hours)."""
    sched = []
    cur = str(rng.choice(PRODUCTS))
    while len(sched) < n_hours:
        run_len = int(rng.integers(3, 7))
        sched.extend([cur] * run_len)
        others = [p for p in PRODUCTS if p != cur]
        cur = str(rng.choice(others))
    return sched[:n_hours]


def simulate_episode(
    policy: Policy,
    n_hours: int = 48,
    regime: RegimeParams = REGIME_A,
    seed: int = 0,
    product_sched: list[str] | None = None,
) -> dict:
    """Run a full SimPy discrete-event simulation for n_hours (60 min/step).

    Returns hourly transitions (obs, action, next_obs, metrics) plus episode totals.
    """
    rng = np.random.default_rng(seed)
    env = simpy.Environment()
    sched = product_sched if product_sched is not None else _product_schedule(rng, n_hours)

    buffers = [simpy.Store(env, capacity=policy.buf_cap) for _ in range(3)]

    # Internal machine states
    wear = [0.0, 0.0, 0.0, 0.0]
    last_product = [sched[0]] * 4
    down_flag = [0, 0, 0, 0]
    in_process = [0, 0, 0, 0]

    # Per-hour accumulators
    hr_produced = [0]
    hr_downtime = [0.0]
    hr_pm_count = [0]
    hr_bd_count = [0]
    hr_wip_samples: list[float] = []

    def current_hour() -> int:
        return min(int(env.now // 60.0), n_hours - 1)

    def current_shift() -> int:
        return (current_hour() // 8) % 2  # 0=day, 1=night

    def read_sensors() -> list[float]:
        out = []
        for i in range(4):
            val = wear[i] + regime.sensor_bias[i] + float(rng.normal(0.0, regime.sensor_noise_std))
            out.append(round(max(0.0, val), 2))
        return out

    def machine_proc(idx: int):
        part_id = 0
        while True:
            # Wait for upstream part (M0 has infinite raw material)
            if idx == 0:
                part_id += 1
                part = (part_id, sched[current_hour()])
            else:
                part = yield buffers[idx - 1].get()

            _, prod = part

            # Check shift handover at start of every 8-hour shift (once per shift per machine)
            t_in_shift = env.now % 480.0
            if t_in_shift < 0.01 and env.now > 0.0:
                yield env.timeout(regime.handover_min)

            # Check product changeover
            if prod != last_product[idx]:
                setup = regime.setup_times[prod]
                yield env.timeout(setup)
                last_product[idx] = prod

            # Check preventive maintenance using NOISY sensor reading
            noisy_w = wear[idx] + regime.sensor_bias[idx] + float(rng.normal(0.0, regime.sensor_noise_std))
            if policy.pm_threshold < 99 and noisy_w >= policy.pm_threshold:
                down_flag[idx] = 1
                t0 = env.now
                yield env.timeout(regime.pm_duration)
                hr_downtime[0] += env.now - t0
                hr_pm_count[0] += 1
                wear[idx] = 0.0
                down_flag[idx] = 0

            # Process part
            in_process[idx] = 1
            base_ct = regime.cycle_times[idx]
            if current_shift() == 1:
                base_ct *= regime.night_slowdown
            # Slight cycle-time jitter (+/- 5%)
            ct = base_ct * float(rng.uniform(0.95, 1.05))
            yield env.timeout(ct)

            # Check Weibull wear-driven random breakdown during processing
            p_fail = weibull_step_fail_prob(wear[idx], regime.weibull_k[idx], regime.weibull_scale[idx])
            if float(rng.random()) < p_fail:
                down_flag[idx] = 1
                t0 = env.now
                mu = math.log(regime.repair_mean[idx]) - 0.5 * (regime.repair_sigma ** 2)
                rep = float(rng.lognormal(mu, regime.repair_sigma))
                yield env.timeout(rep)
                hr_downtime[0] += env.now - t0
                hr_bd_count[0] += 1
                wear[idx] = 0.0
                down_flag[idx] = 0
            else:
                wear[idx] += 1.0

            in_process[idx] = 0

            # Put part into downstream buffer (blocks if full) or finish
            if idx < 3:
                yield buffers[idx].put(part)
            else:
                hr_produced[0] += 1

    def wip_sampler():
        while True:
            wip = sum(len(b.items) for b in buffers) + sum(in_process)
            hr_wip_samples.append(float(wip))
            yield env.timeout(5.0)

    for i in range(4):
        env.process(machine_proc(i))
    env.process(wip_sampler())

    def snapshot(hr_idx: int) -> dict:
        sens = read_sensors()
        prev_p = sched[hr_idx - 1] if hr_idx > 0 else sched[0]
        return {
            "shift": (hr_idx // 8) % 2,
            "hour_in_shift": hr_idx % 8,
            "product": sched[hr_idx],
            "prev_product": prev_p,
            "changeover": int(sched[hr_idx] != prev_p),
            "buf_01": len(buffers[0].items),
            "buf_12": len(buffers[1].items),
            "buf_23": len(buffers[2].items),
            "sensor_0": sens[0],
            "sensor_1": sens[1],
            "sensor_2": sens[2],
            "sensor_3": sens[3],
            "down_0": down_flag[0],
            "down_1": down_flag[1],
            "down_2": down_flag[2],
            "down_3": down_flag[3],
        }

    transitions = []
    tot_prod = 0
    tot_down = 0.0
    tot_wip = 0.0
    tot_pm = 0
    tot_bd = 0

    obs = snapshot(0)
    for h in range(n_hours):
        hr_produced[0] = 0
        hr_downtime[0] = 0.0
        hr_pm_count[0] = 0
        hr_bd_count[0] = 0
        hr_wip_samples.clear()

        env.run(until=(h + 1) * 60.0)

        next_obs = snapshot(min(h + 1, n_hours - 1))
        avg_wip = float(np.mean(hr_wip_samples)) if hr_wip_samples else 0.0
        metrics = {
            "produced": int(hr_produced[0]),
            "downtime": round(float(hr_downtime[0]), 2),
            "wip": round(avg_wip, 2),
            "pm_count": int(hr_pm_count[0]),
            "breakdowns": int(hr_bd_count[0]),
        }
        transitions.append({
            "obs": obs,
            "action": {"pm_threshold": policy.pm_threshold, "buf_cap": policy.buf_cap},
            "next_obs": next_obs,
            "metrics": metrics,
        })
        tot_prod += metrics["produced"]
        tot_down += metrics["downtime"]
        tot_wip += avg_wip
        tot_pm += metrics["pm_count"]
        tot_bd += metrics["breakdowns"]
        obs = next_obs

    prod_hr = tot_prod / n_hours
    down_hr = tot_down / n_hours
    wip_hr = tot_wip / n_hours
    return {
        "policy": asdict(policy),
        "regime": regime.name,
        "n_hours": n_hours,
        "produced_per_hr": round(prod_hr, 4),
        "downtime_per_hr": round(down_hr, 4),
        "wip_avg": round(wip_hr, 4),
        "pm_per_hr": round(tot_pm / n_hours, 4),
        "breakdowns_per_hr": round(tot_bd / n_hours, 4),
        "score": round(policy_score(prod_hr, down_hr, wip_hr, policy.buf_cap), 4),
        "transitions": transitions,
    }


def evaluate_policy_true(
    policy: Policy,
    regime: RegimeParams = REGIME_A,
    seeds: tuple[int, ...] = (100, 101, 102, 103, 104, 105),
    n_hours: int = 96,
) -> dict:
    """Outside judge: score a policy across multiple independent seeds in the true sim."""
    runs = [simulate_episode(policy, n_hours=n_hours, regime=regime, seed=s) for s in seeds]
    return {
        "policy": asdict(policy),
        "score": round(float(np.mean([r["score"] for r in runs])), 4),
        "score_std": round(float(np.std([r["score"] for r in runs])), 4),
        "produced_per_hr": round(float(np.mean([r["produced_per_hr"] for r in runs])), 4),
        "downtime_per_hr": round(float(np.mean([r["downtime_per_hr"] for r in runs])), 4),
        "wip_avg": round(float(np.mean([r["wip_avg"] for r in runs])), 4),
        "breakdowns_per_hr": round(float(np.mean([r["breakdowns_per_hr"] for r in runs])), 4),
    }


if __name__ == "__main__":
    print("=== True policy landscape (Regime A vs Regime B, 6 seeds x 96h) ===")
    for reg in (REGIME_A, REGIME_B):
        rows = []
        for pm in PM_THRESHOLDS:
            for bc in BUF_CAPS:
                rows.append(evaluate_policy_true(Policy(pm, bc), regime=reg))
        rows.sort(key=lambda r: -r["score"])
        print(f"\nRegime {reg.name}: best={rows[0]['policy']} score={rows[0]['score']} "
              f"(prod={rows[0]['produced_per_hr']}/h, down={rows[0]['downtime_per_hr']}m/h, wip={rows[0]['wip_avg']})")
        print(f"          2nd ={rows[1]['policy']} score={rows[1]['score']}")
        print(f"          worst={rows[-1]['policy']} score={rows[-1]['score']}")
