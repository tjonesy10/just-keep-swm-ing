"""WorldCoder-style Code World Model — Revision 3.

Changes from v2 (motivated by v2 mismatch report):
  1. v2 still under-predicted production at pm=6/10 (+0.45) and over-predicted at pm=18 (-0.37)
     because it lumped short planned PM stops and long unplanned breakdowns into one downtime number.
     Fix: pass separate planned-PM and unplanned-breakdown terms into the production model.
  2. v2 used a single shared changeover indicator and a single shared sensor target across machines.
     Fix: product-specific changeover indicators (co_A, co_B, co_C) and per-machine sensor dynamics
     (each machine tracks its own observed wear-ratio / drift, plus down_i state).
  3. Replace the hand-guessed exp(-buf_cap/2.5) with a physics-motivated blocking-loss term
     1 / (buf_cap + 1) fitted from data.
"""
from __future__ import annotations
import numpy as np


class CodeWorldModelV3:
    name = "cwm_v3"

    def __init__(self):
        self.w_down = None
        self.w_prod = None
        self.w_wip = None
        self.buf_eq_frac = [0.6, 0.5, 0.4]
        self.sensor_models = [None] * 4  # per-machine linear sensor update weights
        self.pm_down_coeff = 0.0
        self.bd_down_coeff = 0.0

    @staticmethod
    def _wear_terms(obs: dict, action: dict) -> tuple[float, float, float, float, list[float]]:
        pm = float(action["pm_threshold"])
        sensors = [float(obs[f"sensor_{i}"]) for i in range(4)]
        pm_rate = (1.0 / pm) if pm < 99 else 0.0
        near_pm = sum(1.0 for s in sensors if pm < 99 and s >= pm - 6.0) / 4.0
        eff_w = min(pm, 26.0) if pm < 99 else 26.0
        hazard_policy = (eff_w / 20.0) ** 2.3
        hazard_state = float(np.mean([(s / 15.0) ** 2.0 for s in sensors]))
        return pm_rate, near_pm, hazard_policy, hazard_state, sensors

    def _down_feats(self, obs: dict, action: dict) -> list[float]:
        pm_rate, near_pm, hazard_policy, hazard_state, sensors = self._wear_terms(obs, action)
        downs = sum(float(obs[f"down_{i}"]) for i in range(4))
        return [
            1.0,
            pm_rate,
            near_pm,
            hazard_policy,
            hazard_state,
            sensors[2] / 15.0,  # M2 is often bottleneck; per-machine sensitivity
            downs,
        ]

    def _prod_feats(self, obs: dict, action: dict, pred_down: float) -> list[float]:
        pm_rate, near_pm, hazard_policy, hazard_state, _ = self._wear_terms(obs, action)
        bc = float(action["buf_cap"])
        bsum = float(obs["buf_01"] + obs["buf_12"] + obs["buf_23"])
        buf_fill = bsum / max(1.0, 3.0 * bc)
        co = int(obs["changeover"])
        co_a = float(co and obs["product"] == "A")
        co_b = float(co and obs["product"] == "B")
        co_c = float(co and obs["product"] == "C")
        handover = float(obs["hour_in_shift"] == 0)
        return [
            1.0,
            pred_down / 60.0,
            pm_rate,          # lets planned PM have smaller throughput penalty than breakdowns
            hazard_policy,    # unplanned breakdown starvation penalty
            float(obs["shift"]),
            handover,
            co_a,
            co_b,
            co_c,
            1.0 / (bc + 1.0),  # finite-buffer blocking/starvation loss
            buf_fill,
        ]

    @staticmethod
    def _wip_feats(obs: dict, action: dict) -> list[float]:
        bc = float(action["buf_cap"])
        bsum = float(obs["buf_01"] + obs["buf_12"] + obs["buf_23"])
        return [1.0, bc, bsum]

    @staticmethod
    def _sensor_feats(obs: dict, action: dict, idx: int) -> list[float]:
        pm = float(action["pm_threshold"])
        cur = float(obs[f"sensor_{idx}"])
        eff_pm = min(pm, 26.0) if pm < 99 else 26.0
        is_pm = float(pm < 99)
        return [1.0, cur, eff_pm, is_pm]

    @staticmethod
    def _ridge(X: np.ndarray, y: np.ndarray, lam: float = 0.05) -> np.ndarray:
        reg = lam * np.eye(X.shape[1])
        reg[0, 0] = 0.0
        return np.linalg.solve(X.T @ X + reg, X.T @ y)

    def fit(self, transitions: list[dict]):
        Xd = np.array([self._down_feats(t["obs"], t["action"]) for t in transitions])
        yd = np.array([t["metrics"]["downtime"] for t in transitions], dtype=float)
        self.w_down = self._ridge(Xd, yd, lam=0.1)

        pred_downs = np.maximum(0.0, Xd @ self.w_down)
        Xp = np.array([
            self._prod_feats(t["obs"], t["action"], float(pd))
            for t, pd in zip(transitions, pred_downs)
        ])
        yp = np.array([t["metrics"]["produced"] for t in transitions], dtype=float)
        self.w_prod = self._ridge(Xp, yp, lam=0.1)

        Xw = np.array([self._wip_feats(t["obs"], t["action"]) for t in transitions])
        yw = np.array([t["metrics"]["wip"] for t in transitions], dtype=float)
        self.w_wip = self._ridge(Xw, yw, lam=0.05)

        for i, b in enumerate(("buf_01", "buf_12", "buf_23")):
            fracs = [t["next_obs"][b] / max(1.0, float(t["action"]["buf_cap"])) for t in transitions]
            self.buf_eq_frac[i] = float(np.mean(fracs))

        for i in range(4):
            Xs = np.array([self._sensor_feats(t["obs"], t["action"], i) for t in transitions])
            ys = np.array([float(t["next_obs"][f"sensor_{i}"]) for t in transitions])
            self.sensor_models[i] = self._ridge(Xs, ys, lam=0.1)
        return self

    def predict_step(self, obs: dict, action: dict) -> tuple[dict, dict]:
        bc = float(action["buf_cap"])
        pred_down = max(0.0, float(np.dot(self._down_feats(obs, action), self.w_down)))
        pred_prod = max(0.0, float(np.dot(self._prod_feats(obs, action, pred_down), self.w_prod)))
        pred_wip = max(0.0, float(np.dot(self._wip_feats(obs, action), self.w_wip)))

        nobs = dict(obs)
        for i, b in enumerate(("buf_01", "buf_12", "buf_23")):
            eq = self.buf_eq_frac[i] * bc
            nobs[b] = float(np.clip(0.55 * float(obs[b]) + 0.45 * eq, 0.0, bc))

        for i in range(4):
            s_next = float(np.dot(self._sensor_feats(obs, action, i), self.sensor_models[i]))
            nobs[f"sensor_{i}"] = max(0.0, s_next)
            nobs[f"down_{i}"] = 0

        return nobs, {
            "produced": pred_prod,
            "downtime": pred_down,
            "wip": pred_wip,
        }
