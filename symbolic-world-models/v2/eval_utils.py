"""Shared evaluation, rollout planner, and metrics for all v2 world models."""
from __future__ import annotations
import numpy as np
from sim_line import Policy, PM_THRESHOLDS, BUF_CAPS, policy_score

# Fixed 48-hour product schedule used by all models during policy planning
PLAN_SCHED_48H = (
    ["A"] * 4 + ["B"] * 4 + ["C"] * 4 + ["A"] * 4
    + ["C"] * 4 + ["B"] * 4 + ["A"] * 4 + ["B"] * 4
    + ["C"] * 4 + ["A"] * 4 + ["B"] * 4 + ["C"] * 4
)


def init_plan_obs(sched: list[str] = PLAN_SCHED_48H) -> dict:
    return {
        "shift": 0,
        "hour_in_shift": 0,
        "product": sched[0],
        "prev_product": sched[0],
        "changeover": 0,
        "buf_01": 0,
        "buf_12": 0,
        "buf_23": 0,
        "sensor_0": 0.0,
        "sensor_1": 0.0,
        "sensor_2": 0.0,
        "sensor_3": 0.0,
        "down_0": 0,
        "down_1": 0,
        "down_2": 0,
        "down_3": 0,
    }


def evaluate_predictions(model, transitions: list[dict]) -> dict:
    """Compute one-step MAE and R^2 on key outcomes and next-state variables."""
    y_true = {k: [] for k in ("produced", "downtime", "wip", "sensor_mean", "buf_mean")}
    y_pred = {k: [] for k in ("produced", "downtime", "wip", "sensor_mean", "buf_mean")}
    for t in transitions:
        nobs, met = model.predict_step(t["obs"], t["action"])
        for k in ("produced", "downtime", "wip"):
            y_true[k].append(float(t["metrics"][k]))
            y_pred[k].append(float(met[k]))
        y_true["sensor_mean"].append(float(np.mean([t["next_obs"][f"sensor_{i}"] for i in range(4)])))
        y_pred["sensor_mean"].append(float(np.mean([nobs[f"sensor_{i}"] for i in range(4)])))
        y_true["buf_mean"].append(float(np.mean([t["next_obs"][f"buf_{b}"] for b in ("01", "12", "23")])))
        y_pred["buf_mean"].append(float(np.mean([nobs[f"buf_{b}"] for b in ("01", "12", "23")])))

    out = {}
    for k in y_true:
        yt = np.array(y_true[k])
        yp = np.array(y_pred[k])
        mae = float(np.mean(np.abs(yt - yp)))
        ss_res = float(np.sum((yt - yp) ** 2))
        ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-9 else 0.0
        out[f"{k}_mae"] = round(mae, 3)
        out[f"{k}_r2"] = round(r2, 3)
    # Composite normalized error (lower is better)
    out["composite_mae"] = round(
        out["produced_mae"] / 2.0 + out["downtime_mae"] / 15.0 + out["wip_mae"] / 3.0, 3
    )
    return out


def rollout_policy_with_model(model, policy: Policy, sched: list[str] = PLAN_SCHED_48H) -> dict:
    """Roll out a 48-hour trajectory using ONLY the model's predict_step."""
    obs = init_plan_obs(sched)
    action = {"pm_threshold": policy.pm_threshold, "buf_cap": policy.buf_cap}
    prods, downs, wips = [], [], []
    for h, prod in enumerate(sched):
        prev_p = sched[h - 1] if h > 0 else sched[0]
        obs["shift"] = (h // 8) % 2
        obs["hour_in_shift"] = h % 8
        obs["product"] = prod
        obs["prev_product"] = prev_p
        obs["changeover"] = int(prod != prev_p)

        next_obs, met = model.predict_step(obs, action)
        prods.append(max(0.0, float(met["produced"])))
        downs.append(max(0.0, float(met["downtime"])))
        wips.append(max(0.0, float(met["wip"])))

        # Advance state with physical bounds
        obs = dict(next_obs)
        for b in ("buf_01", "buf_12", "buf_23"):
            obs[b] = float(np.clip(obs.get(b, 0.0), 0.0, float(policy.buf_cap)))
        for i in range(4):
            obs[f"sensor_{i}"] = float(max(0.0, obs.get(f"sensor_{i}", 0.0)))
            obs[f"down_{i}"] = float(np.clip(obs.get(f"down_{i}", 0.0), 0.0, 1.0))

    mp, md, mw = float(np.mean(prods)), float(np.mean(downs)), float(np.mean(wips))
    return {
        "produced_per_hr": mp,
        "downtime_per_hr": md,
        "wip_avg": mw,
        "predicted_score": policy_score(mp, md, mw, policy.buf_cap),
    }


def plan_policy(model, true_landscape: dict) -> dict:
    """Every model uses this exact planner to pick (pm_threshold, buf_cap).
    Then the outside judge (true_landscape) scores the chosen policy and computes regret.
    """
    best_pred_score = -1e18
    best_pol = None
    best_roll = None
    for pm in PM_THRESHOLDS:
        for bc in BUF_CAPS:
            pol = Policy(pm, bc)
            roll = rollout_policy_with_model(model, pol)
            if roll["predicted_score"] > best_pred_score:
                best_pred_score = roll["predicted_score"]
                best_pol = pol
                best_roll = roll

    true_best = max(true_landscape.values(), key=lambda r: r["score"])
    chosen_key = f"{best_pol.pm_threshold},{best_pol.buf_cap}"
    true_chosen = true_landscape[chosen_key]
    regret = round(float(true_best["score"] - true_chosen["score"]), 4)
    return {
        "chosen_policy": {"pm_threshold": best_pol.pm_threshold, "buf_cap": best_pol.buf_cap},
        "predicted_score": round(float(best_pred_score), 3),
        "true_score": true_chosen["score"],
        "true_best_policy": true_best["policy"],
        "true_best_score": true_best["score"],
        "regret": regret,
        "true_produced_per_hr": true_chosen["produced_per_hr"],
        "true_downtime_per_hr": true_chosen["downtime_per_hr"],
        "true_wip_avg": true_chosen["wip_avg"],
    }


def diagnose_mismatches(model, transitions: list[dict], label: str = "train") -> str:
    """Generate a compact diagnostic report of where the model fails on observed transitions."""
    res_prod, res_down, res_wip = [], [], []
    by_pm = {}
    by_bc = {}
    by_shift = {0: [], 1: []}
    by_co = {0: [], 1: []}
    by_co_prod = {"A": [], "B": [], "C": []}
    for t in transitions:
        _, met = model.predict_step(t["obs"], t["action"])
        ep = t["metrics"]["produced"] - met["produced"]
        ed = t["metrics"]["downtime"] - met["downtime"]
        ew = t["metrics"]["wip"] - met["wip"]
        res_prod.append(ep)
        res_down.append(ed)
        res_wip.append(ew)
        pm = t["action"]["pm_threshold"]
        bc = t["action"]["buf_cap"]
        by_pm.setdefault(pm, []).append((ep, ed, ew))
        by_bc.setdefault(bc, []).append((ep, ed, ew))
        by_shift[t["obs"]["shift"]].append(ep)
        by_co[t["obs"]["changeover"]].append(ep)
        if t["obs"]["changeover"]:
            by_co_prod[t["obs"]["product"]].append(ep)

    lines = [f"=== Mismatch Report ({label}, n={len(transitions)}) ==="]
    lines.append(
        f"Overall MAE: produced={np.mean(np.abs(res_prod)):.3f}, "
        f"downtime={np.mean(np.abs(res_down)):.3f}, wip={np.mean(np.abs(res_wip)):.3f}"
    )
    lines.append("Mean residual (true - pred) by pm_threshold:")
    for pm in sorted(by_pm):
        arr = np.array(by_pm[pm])
        lines.append(f"  pm={pm:2d}: prod={arr[:,0].mean():+.2f}, down={arr[:,1].mean():+.2f}, wip={arr[:,2].mean():+.2f}")
    lines.append("Mean residual (true - pred) by buf_cap:")
    for bc in sorted(by_bc):
        arr = np.array(by_bc[bc])
        lines.append(f"  bc={bc:2d}: prod={arr[:,0].mean():+.2f}, down={arr[:,1].mean():+.2f}, wip={arr[:,2].mean():+.2f}")
    lines.append(
        f"Prod residual by shift: day={np.mean(by_shift[0]):+.2f}, night={np.mean(by_shift[1]):+.2f}"
    )
    lines.append(
        f"Prod residual by changeover: no={np.mean(by_co[0]):+.2f}, yes={np.mean(by_co[1]):+.2f} "
        + " ".join(f"(to {p}:{np.mean(v):+.2f})" for p, v in by_co_prod.items() if v)
    )
    return "\n".join(lines)
