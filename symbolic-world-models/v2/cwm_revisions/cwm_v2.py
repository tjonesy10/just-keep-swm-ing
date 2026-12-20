"""WorldCoder-style Code World Model — Revision 2.

Changes from v1 (motivated by v1 mismatch report):
  1. v1 had huge U-shaped downtime residuals by pm_threshold (+6.65 at pm=6, -5.35 at pm=14,
     +3.05 at pm=99) and confounded buf_cap with pm_threshold because downtime was ignored.
  2. Add explicit wear-sensor evolution per machine: wear rises with parts processed and resets
     when hitting pm_threshold or breaking down (approximated in expectation per hour).
  3. Model downtime from two physical terms:
       - Planned PM rate: ~ 1 / pm_threshold (0 if pm_threshold >= 99) + immediate trigger
         if current sensor_i is close to pm_threshold
       - Unplanned breakdown hazard: convex power law in effective operating wear (wear^p)
         and current observed sensor wear
  4. Link production directly to predicted downtime, shift, changeover, and buffer capacity.
  All parameters are estimated purely from the observed training transitions.
"""
from __future__ import annotations
import math
import numpy as np


class CodeWorldModelV2:
    name = "cwm_v2"

    def __init__(self):
        self.w_down = None
        self.w_prod = None
        self.w_wip = None
        self.buf_eq_frac = [0.6, 0.5, 0.4]
        self.sensor_stay_alpha = 0.35
        self.wear_cap_scale = 0.52  # steady-state mean sensor / effective cycle
        self.rtf_wear_mean = 14.0   # estimated mean sensor under run-to-failure

    def _eff_wear_cap(self, pm: float) -> float:
        return min(pm, self.rtf_wear_mean * 1.8) if pm < 99 else self.rtf_wear_mean * 1.8

    def _down_feats(self, obs: dict, action: dict) -> list[float]:
        pm = float(action["pm_threshold"])
        sensors = [float(obs[f"sensor_{i}"]) for i in range(4)]
        mean_s = float(np.mean(sensors))
        max_s = float(np.max(sensors))
        # Planned PM rate (inverse of threshold when PM is active)
        pm_rate = (1.0 / pm) if pm < 99 else 0.0
        # Immediate PM likelihood this hour from current sensors
        near_pm = sum(1.0 for s in sensors if pm < 99 and s >= pm - 6.0) / 4.0
        # Effective operating wear for Weibull-like breakdown hazard (convex in wear)
        eff_w = min(pm, 28.0) if pm < 99 else 28.0
        hazard_policy = (eff_w / 20.0) ** 2.2
        hazard_state = (mean_s / 15.0) ** 2.0
        return [1.0, pm_rate, near_pm, hazard_policy, hazard_state, max_s / 20.0]

    def _prod_feats(self, obs: dict, action: dict, pred_down: float) -> list[float]:
        bc = float(action["buf_cap"])
        bsum = float(obs["buf_01"] + obs["buf_12"] + obs["buf_23"])
        buf_fill = bsum / max(1.0, 3.0 * bc)
        return [
            1.0,
            pred_down / 60.0,
            float(obs["shift"]),
            float(obs["changeover"]),
            1.0 - math.exp(-bc / 2.5),
            buf_fill,
        ]

    @staticmethod
    def _wip_feats(obs: dict, action: dict) -> list[float]:
        bc = float(action["buf_cap"])
        bsum = float(obs["buf_01"] + obs["buf_12"] + obs["buf_23"])
        return [1.0, bc, bsum]

    def fit(self, transitions: list[dict]):
        # Estimate run-to-failure mean sensor from high-pm transitions if present
        high_s = [
            np.mean([t["next_obs"][f"sensor_{i}"] for i in range(4)])
            for t in transitions if t["action"]["pm_threshold"] >= 24
        ]
        if high_s:
            self.rtf_wear_mean = float(np.mean(high_s))

        # Fit downtime model (ridge-regularized least squares for low-data stability)
        Xd = np.array([self._down_feats(t["obs"], t["action"]) for t in transitions])
        yd = np.array([t["metrics"]["downtime"] for t in transitions], dtype=float)
        reg = 1e-2 * np.eye(Xd.shape[1])
        reg[0, 0] = 0.0
        self.w_down = np.linalg.solve(Xd.T @ Xd + reg, Xd.T @ yd)

        # Fit production model using predicted downtime (consistent with rollout!)
        pred_downs = np.maximum(0.0, Xd @ self.w_down)
        Xp = np.array([
            self._prod_feats(t["obs"], t["action"], float(pd))
            for t, pd in zip(transitions, pred_downs)
        ])
        yp = np.array([t["metrics"]["produced"] for t in transitions], dtype=float)
        regp = 1e-2 * np.eye(Xp.shape[1])
        regp[0, 0] = 0.0
        self.w_prod = np.linalg.solve(Xp.T @ Xp + regp, Xp.T @ yp)

        # Fit WIP model
        Xw = np.array([self._wip_feats(t["obs"], t["action"]) for t in transitions])
        yw = np.array([t["metrics"]["wip"] for t in transitions], dtype=float)
        regw = 1e-2 * np.eye(Xw.shape[1])
        regw[0, 0] = 0.0
        self.w_wip = np.linalg.solve(Xw.T @ Xw + regw, Xw.T @ yw)

        for i, b in enumerate(("buf_01", "buf_12", "buf_23")):
            fracs = [t["next_obs"][b] / max(1.0, float(t["action"]["buf_cap"])) for t in transitions]
            self.buf_eq_frac[i] = float(np.mean(fracs))

        # Estimate steady-state sensor ratio to pm_threshold for PM policies
        ratios = []
        for t in transitions:
            pm = float(t["action"]["pm_threshold"])
            if pm < 99:
                ms = float(np.mean([t["next_obs"][f"sensor_{i}"] for i in range(4)]))
                ratios.append(ms / pm)
        if ratios:
            self.wear_cap_scale = float(np.mean(ratios))
        return self

    def predict_step(self, obs: dict, action: dict) -> tuple[dict, dict]:
        pm = float(action["pm_threshold"])
        bc = float(action["buf_cap"])

        pred_down = max(0.0, float(np.dot(self._down_feats(obs, action), self.w_down)))
        pred_prod = max(0.0, float(np.dot(self._prod_feats(obs, action, pred_down), self.w_prod)))
        pred_wip = max(0.0, float(np.dot(self._wip_feats(obs, action), self.w_wip)))

        nobs = dict(obs)
        # Update buffers toward equilibrium
        for i, b in enumerate(("buf_01", "buf_12", "buf_23")):
            eq = self.buf_eq_frac[i] * bc
            nobs[b] = float(np.clip(0.55 * float(obs[b]) + 0.45 * eq, 0.0, bc))

        # Update wear sensors: relax toward policy's steady-state operating wear
        target_s = (self.wear_cap_scale * pm) if pm < 99 else self.rtf_wear_mean
        for i in range(4):
            cur = float(obs[f"sensor_{i}"])
            nobs[f"sensor_{i}"] = max(0.0, self.sensor_stay_alpha * cur + (1.0 - self.sensor_stay_alpha) * target_s)

        return nobs, {
            "produced": pred_prod,
            "downtime": pred_down,
            "wip": pred_wip,
        }
