"""WorldCoder-style Code World Model — Revision 1.

Changes from v0 (motivated by v0 mismatch report):
  1. WIP scales strongly with buf_cap and current buffer occupancy (v0 had -6.1 at bc=2, +12.3 at bc=12).
  2. Production depends on shift (day vs night) and product changeover (yes vs no), plus a
     diminishing-returns buffer term (1 - exp(-buf_cap / tau)).
  3. Buffer levels relax toward an estimated equilibrium fraction of buf_cap.

Still missing: explicit wear-sensor evolution, PM-trigger vs breakdown hazard U-curve in downtime.
"""
from __future__ import annotations
import math
import numpy as np


class CodeWorldModelV1:
    name = "cwm_v1"

    def __init__(self):
        self.w_prod = None
        self.w_wip = None
        self.mean_down = 30.0
        self.buf_eq_frac = [0.6, 0.5, 0.4]

    @staticmethod
    def _prod_feats(obs: dict, action: dict) -> list[float]:
        bc = float(action["buf_cap"])
        return [
            1.0,
            float(obs["shift"]),
            float(obs["changeover"]),
            1.0 - math.exp(-bc / 3.0),
        ]

    @staticmethod
    def _wip_feats(obs: dict, action: dict) -> list[float]:
        bc = float(action["buf_cap"])
        bsum = float(obs["buf_01"] + obs["buf_12"] + obs["buf_23"])
        return [1.0, bc, bsum]

    def fit(self, transitions: list[dict]):
        Xp = np.array([self._prod_feats(t["obs"], t["action"]) for t in transitions])
        yp = np.array([t["metrics"]["produced"] for t in transitions], dtype=float)
        self.w_prod, *_ = np.linalg.lstsq(Xp, yp, rcond=None)

        Xw = np.array([self._wip_feats(t["obs"], t["action"]) for t in transitions])
        yw = np.array([t["metrics"]["wip"] for t in transitions], dtype=float)
        self.w_wip, *_ = np.linalg.lstsq(Xw, yw, rcond=None)

        self.mean_down = float(np.mean([t["metrics"]["downtime"] for t in transitions]))
        for i, b in enumerate(("buf_01", "buf_12", "buf_23")):
            fracs = [t["next_obs"][b] / max(1.0, float(t["action"]["buf_cap"])) for t in transitions]
            self.buf_eq_frac[i] = float(np.mean(fracs))
        return self

    def predict_step(self, obs: dict, action: dict) -> tuple[dict, dict]:
        bc = float(action["buf_cap"])
        prod = float(np.dot(self._prod_feats(obs, action), self.w_prod))
        wip = float(np.dot(self._wip_feats(obs, action), self.w_wip))

        nobs = dict(obs)
        for i, b in enumerate(("buf_01", "buf_12", "buf_23")):
            eq = self.buf_eq_frac[i] * bc
            nobs[b] = 0.5 * float(obs[b]) + 0.5 * eq

        return nobs, {
            "produced": max(0.0, prod),
            "downtime": max(0.0, self.mean_down),
            "wip": max(0.0, wip),
        }
