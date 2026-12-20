"""WorldCoder-style Code World Model — Revision 0 (naive baseline).

Hypothesis v0:
  - Constant average production rate, downtime, and WIP estimated from training mean.
  - Sensors advance by a constant mean delta; buffers stay near mean.
  - Ignores pm_threshold, buf_cap, shift, changeover, and wear.
"""
from __future__ import annotations
import numpy as np


class CodeWorldModelV0:
    name = "cwm_v0"

    def __init__(self):
        self.mean_prod = 8.0
        self.mean_down = 30.0
        self.mean_wip = 10.0

    def fit(self, transitions: list[dict]):
        self.mean_prod = float(np.mean([t["metrics"]["produced"] for t in transitions]))
        self.mean_down = float(np.mean([t["metrics"]["downtime"] for t in transitions]))
        self.mean_wip = float(np.mean([t["metrics"]["wip"] for t in transitions]))
        return self

    def predict_step(self, obs: dict, action: dict) -> tuple[dict, dict]:
        nobs = dict(obs)
        return nobs, {
            "produced": self.mean_prod,
            "downtime": self.mean_down,
            "wip": self.mean_wip,
        }
