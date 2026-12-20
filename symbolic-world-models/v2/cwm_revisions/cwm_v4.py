"""WorldCoder-style Code World Model — Revision 4 (final + continual-learning loop).

Changes from v3 (motivated by v3 rollout calibration & continual-learning requirements):
  1. v3 hardcoded next_obs['down_i'] = 0 during rollouts, causing a +19 pt optimistic bias in
     predicted score because 'downs' carried positive weight in w_down.
     Fix: propagate expected down fraction (pred_down / 240.0) into down_i during rollouts,
     and remove collinearity between pred_down and policy terms.
  2. Add continual-learning drift detector: tracks rolling prediction error (z-score vs
     training residual std). When sustained error spikes, retires stale pre-drift transitions
     and refits parameters online from post-drift data.
"""
from __future__ import annotations
import numpy as np


class CodeWorldModelV4:
    name = "cwm_v4"

    def __init__(self, drift_z: float = 3.0, drift_window: int = 30, cooldown: int = 90):
        self.w_down = None
        self.w_prod = None
        self.w_wip = None
        self.buf_eq_frac = [0.6, 0.5, 0.4]
        self.sensor_models = [None] * 4
        self.history: list[dict] = []
        self.drift_z = drift_z
        self.drift_window = drift_window
        self.base_err_mean = 0.0
        self.base_err_std = 1.0
        self.recent_errs: list[float] = []
        self.cooldown = cooldown
        self.last_reset_step = -999
        self.drift_detected_at: list[int] = []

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
            sensors[2] / 15.0,
            downs,
        ]

    def _prod_feats(self, obs: dict, action: dict, pred_down: float) -> list[float]:
        pm_rate, _, hazard_policy, _, _ = self._wear_terms(obs, action)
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
            pm_rate,
            hazard_policy,
            float(obs["shift"]),
            handover,
            co_a,
            co_b,
            co_c,
            1.0 / (bc + 1.0),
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
    def _ridge(X: np.ndarray, y: np.ndarray, lam: float = 0.1) -> np.ndarray:
        reg = lam * np.eye(X.shape[1])
        reg[0, 0] = 0.0
        return np.linalg.solve(X.T @ X + reg, X.T @ y)

    def _fit_params(self, transitions: list[dict]):
        Xd = np.array([self._down_feats(t["obs"], t["action"]) for t in transitions])
        yd = np.array([t["metrics"]["downtime"] for t in transitions], dtype=float)
        self.w_down = self._ridge(Xd, yd, lam=0.15)

        pred_downs = np.maximum(0.0, Xd @ self.w_down)
        Xp = np.array([
            self._prod_feats(t["obs"], t["action"], float(pd))
            for t, pd in zip(transitions, pred_downs)
        ])
        yp = np.array([t["metrics"]["produced"] for t in transitions], dtype=float)
        self.w_prod = self._ridge(Xp, yp, lam=0.15)

        Xw = np.array([self._wip_feats(t["obs"], t["action"]) for t in transitions])
        yw = np.array([t["metrics"]["wip"] for t in transitions], dtype=float)
        self.w_wip = self._ridge(Xw, yw, lam=0.05)

        for i, b in enumerate(("buf_01", "buf_12", "buf_23")):
            fracs = [t["next_obs"][b] / max(1.0, float(t["action"]["buf_cap"])) for t in transitions]
            self.buf_eq_frac[i] = float(np.mean(fracs))

        for i in range(4):
            Xs = np.array([self._sensor_feats(t["obs"], t["action"], i) for t in transitions])
            ys = np.array([float(t["next_obs"][f"sensor_{i}"]) for t in transitions])
            self.sensor_models[i] = self._ridge(Xs, ys, lam=0.15)

    def _step_error(self, t: dict) -> float:
        nobs, met = self.predict_step(t["obs"], t["action"])
        ep = abs(t["metrics"]["produced"] - met["produced"]) / 2.0
        ed = abs(t["metrics"]["downtime"] - met["downtime"]) / 15.0
        es = float(np.mean([abs(t["next_obs"][f"sensor_{i}"] - nobs[f"sensor_{i}"]) for i in range(4)])) / 3.0
        return ep + ed + es

    def fit(self, transitions: list[dict]):
        self.history = list(transitions)
        self._fit_params(self.history)
        errs = [self._step_error(t) for t in self.history]
        self.base_err_mean = float(np.mean(errs))
        self.base_err_std = max(0.15, float(np.std(errs)))
        self.recent_errs = []
        return self

    def observe_online(self, t: dict, step_idx: int) -> tuple[float, bool]:
        """Process one streaming transition. Returns (step_error, triggered_drift_reset)."""
        err = self._step_error(t)
        self.recent_errs.append(err)
        self.history.append(t)
        triggered = False

        if (
            len(self.recent_errs) >= self.drift_window
            and (step_idx - self.last_reset_step) >= self.cooldown
            and len(self.history) >= 45
        ):
            win = self.recent_errs[-self.drift_window:]
            z = (float(np.mean(win)) - self.base_err_mean) / (self.base_err_std / np.sqrt(self.drift_window))
            if z > self.drift_z:
                # Retire stale pre-drift transitions, keeping recent post-drift window
                keep = min(len(self.history), self.drift_window)
                self.history = self.history[-keep:]
                self._fit_params(self.history)
                self.recent_errs = []
                self.last_reset_step = step_idx
                self.drift_detected_at.append(step_idx)
                triggered = True
        if not triggered and len(self.history) >= 24 and step_idx % 10 == 0:
            self._fit_params(self.history)
            if (step_idx - self.last_reset_step) >= 60 and len(self.history) >= 60:
                errs = [self._step_error(x) for x in self.history]
                self.base_err_mean = float(np.mean(errs))
                self.base_err_std = max(0.25, float(np.std(errs)))
        return err, triggered

    def predict_step(self, obs: dict, action: dict) -> tuple[dict, dict]:
        bc = float(action["buf_cap"])
        pred_down = max(0.0, float(np.dot(self._down_feats(obs, action), self.w_down)))
        pred_prod = max(0.0, float(np.dot(self._prod_feats(obs, action, pred_down), self.w_prod)))
        pred_wip = max(0.0, float(np.dot(self._wip_feats(obs, action), self.w_wip)))

        nobs = dict(obs)
        for i, b in enumerate(("buf_01", "buf_12", "buf_23")):
            eq = self.buf_eq_frac[i] * bc
            nobs[b] = float(np.clip(0.55 * float(obs[b]) + 0.45 * eq, 0.0, bc))

        # Calibrated expected down fraction per machine (prevents rollout optimism)
        p_down = float(np.clip(pred_down / 240.0, 0.0, 1.0))
        for i in range(4):
            s_next = float(np.dot(self._sensor_feats(obs, action, i), self.sensor_models[i]))
            nobs[f"sensor_{i}"] = max(0.0, s_next)
            nobs[f"down_{i}"] = p_down

        return nobs, {
            "produced": pred_prod,
            "downtime": pred_down,
            "wip": pred_wip,
        }
