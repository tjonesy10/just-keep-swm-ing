"""Competing world models for v2 benchmark (all share fit / predict_step / observe_online).

Models:
  1. ExtendedRuleWorldModel  : automated readable guarded-rule learner (no simulator prior)
  2. V1BinnedRuleBaseline    : v1 exact-match rule induction applied to binned raw features
  3. NeuralWorldModel        : scikit-learn MLPRegressor on raw features
  4. GBTWorldModel           : scikit-learn HistGradientBoostingRegressor on raw features
  5. LookupTableWorldModel   : discretized state-action lookup table
"""
from __future__ import annotations
from collections import defaultdict
import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor, export_text
from sklearn.preprocessing import StandardScaler

PROD_MAP = {"A": 0.0, "B": 1.0, "C": 2.0}
FEATURE_NAMES = [
    "shift", "hour_in_shift", "prod_A", "prod_B", "prod_C", "changeover",
    "buf_01", "buf_12", "buf_23",
    "sensor_0", "sensor_1", "sensor_2", "sensor_3",
    "down_0", "down_1", "down_2", "down_3",
    "pm_threshold", "buf_cap",
]
TARGET_NAMES = [
    "produced", "downtime", "wip",
    "buf_01", "buf_12", "buf_23",
    "sensor_0", "sensor_1", "sensor_2", "sensor_3",
    "down_0", "down_1", "down_2", "down_3",
]


def encode_x(obs: dict, action: dict) -> list[float]:
    p = obs["product"]
    return [
        float(obs["shift"]),
        float(obs["hour_in_shift"]),
        float(p == "A"),
        float(p == "B"),
        float(p == "C"),
        float(obs["changeover"]),
        float(obs["buf_01"]),
        float(obs["buf_12"]),
        float(obs["buf_23"]),
        float(obs["sensor_0"]),
        float(obs["sensor_1"]),
        float(obs["sensor_2"]),
        float(obs["sensor_3"]),
        float(obs["down_0"]),
        float(obs["down_1"]),
        float(obs["down_2"]),
        float(obs["down_3"]),
        float(action["pm_threshold"]),
        float(action["buf_cap"]),
    ]


def encode_y(t: dict) -> list[float]:
    m = t["metrics"]
    n = t["next_obs"]
    return [
        float(m["produced"]),
        float(m["downtime"]),
        float(m["wip"]),
        float(n["buf_01"]),
        float(n["buf_12"]),
        float(n["buf_23"]),
        float(n["sensor_0"]),
        float(n["sensor_1"]),
        float(n["sensor_2"]),
        float(n["sensor_3"]),
        float(n["down_0"]),
        float(n["down_1"]),
        float(n["down_2"]),
        float(n["down_3"]),
    ]


def decode_y(obs: dict, action: dict, y: np.ndarray) -> tuple[dict, dict]:
    bc = float(action["buf_cap"])
    nobs = dict(obs)
    nobs["buf_01"] = float(np.clip(y[3], 0.0, bc))
    nobs["buf_12"] = float(np.clip(y[4], 0.0, bc))
    nobs["buf_23"] = float(np.clip(y[5], 0.0, bc))
    for i in range(4):
        nobs[f"sensor_{i}"] = float(max(0.0, y[6 + i]))
        nobs[f"down_{i}"] = float(np.clip(y[10 + i], 0.0, 1.0))
    metrics = {
        "produced": float(max(0.0, y[0])),
        "downtime": float(max(0.0, y[1])),
        "wip": float(max(0.0, y[2])),
    }
    return nobs, metrics


class _DriftMixin:
    """Shared online drift detection & refitting helper."""
    def _init_drift(self, use_drift: bool = True, drift_z: float = 2.0, window: int = 30, cooldown: int = 180):
        self.use_drift = use_drift
        self.drift_z = drift_z
        self.drift_window = window
        self.cooldown = cooldown
        self.history: list[dict] = []
        self.recent_errs: list[float] = []
        self.base_err_mean = 0.0
        self.base_err_std = 1.0
        self.last_reset = -999
        self.drift_detected_at: list[int] = []

    def _step_err(self, t: dict) -> float:
        nobs, met = self.predict_step(t["obs"], t["action"])
        ep = abs(t["metrics"]["produced"] - met["produced"]) / 2.0
        ed = abs(t["metrics"]["downtime"] - met["downtime"]) / 15.0
        es = float(np.mean([abs(t["next_obs"][f"sensor_{i}"] - nobs[f"sensor_{i}"]) for i in range(4)])) / 3.0
        return ep + ed + es

    def _calibrate_baseline(self):
        # Use last 20% as a held-out calibration slice so flexible models don't underestimate their baseline error
        n = len(self.history)
        if n >= 50:
            split = int(0.8 * n)
            self._fit_impl(self.history[:split])
            errs = [self._step_err(t) for t in self.history[split:]]
            self._fit_impl(self.history)
        else:
            errs = [self._step_err(t) for t in self.history]
        self.base_err_mean = float(np.mean(errs))
        self.base_err_std = max(0.35, float(np.std(errs)))
        self.recent_errs = []

    def observe_online(self, t: dict, step_idx: int) -> tuple[float, bool]:
        err = self._step_err(t)
        self.recent_errs.append(err)
        self.history.append(t)
        triggered = False
        if (
            self.use_drift
            and len(self.recent_errs) >= self.drift_window
            and (step_idx - self.last_reset) >= self.cooldown
            and len(self.history) >= 60
        ):
            win = self.recent_errs[-self.drift_window:]
            z = (float(np.mean(win)) - self.base_err_mean) / (self.base_err_std / np.sqrt(self.drift_window))
            if z > self.drift_z:
                self.history = self.history[-self.drift_window:]
                self._fit_impl(self.history)
                self.recent_errs = []
                self.last_reset = step_idx
                self.drift_detected_at.append(step_idx)
                triggered = True
        if not triggered and step_idx % 40 == 0 and len(self.history) >= 30:
            self._fit_impl(self.history)
            if self.last_reset > 0 and (step_idx - self.last_reset) == 90 and len(self.recent_errs) >= 40:
                self.base_err_mean = float(np.mean(self.recent_errs[-40:]))
                self.base_err_std = max(0.35, float(np.std(self.recent_errs[-40:])))
        return err, triggered


class ExtendedRuleWorldModel(_DriftMixin):
    """Automated symbolic guarded-rule learner (shallow readable rules per target).

    Zero simulator prior: sees only raw obs + action fields, induces compact
    if-then guarded rules (depth <= 4) that humans can inspect via to_text().
    """
    name = "extended_rule_learner"

    def __init__(self, max_depth: int = 4, min_samples_leaf: int = 8, use_drift: bool = True):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.trees: list[DecisionTreeRegressor] = []
        self._init_drift(use_drift=use_drift)

    def _fit_impl(self, transitions: list[dict]):
        X = np.array([encode_x(t["obs"], t["action"]) for t in transitions])
        Y = np.array([encode_y(t) for t in transitions])
        leaf = max(2, min(self.min_samples_leaf, len(transitions) // 10))
        self.trees = []
        for j in range(Y.shape[1]):
            tr = DecisionTreeRegressor(
                max_depth=self.max_depth, min_samples_leaf=leaf, random_state=0
            )
            tr.fit(X, Y[:, j])
            self.trees.append(tr)

    def fit(self, transitions: list[dict]):
        self.history = list(transitions)
        self._fit_impl(self.history)
        self._calibrate_baseline()
        return self

    def predict_step(self, obs: dict, action: dict) -> tuple[dict, dict]:
        x = np.array([encode_x(obs, action)])
        y = np.array([tr.predict(x)[0] for tr in self.trees])
        return decode_y(obs, action, y)

    def to_text(self, target_indices=(0, 1, 2)) -> str:
        parts = []
        for j in target_indices:
            parts.append(f"=== Rules for {TARGET_NAMES[j]} ===")
            parts.append(export_text(self.trees[j], feature_names=FEATURE_NAMES, decimals=2))
        return "\n".join(parts)


class V1BinnedRuleBaseline(_DriftMixin):
    """v1 exact-match guarded rule induction applied to coarse-binned raw features.

    For each binned target value, searches for a short conjunction (1-2 literals)
    separating transitions that produced that bin from those that didn't.
    Because the v2 line is stochastic and noisy, exact separation often fails
    and falls back to majority/default prediction (documented honestly).
    """
    name = "v1_rule_learner_binned"

    def __init__(self, use_drift: bool = False):
        self.rules = {}
        self.defaults = {}
        self.memo_fallbacks = 0
        self.total_rules_tried = 0
        self._init_drift(use_drift=use_drift)

    @staticmethod
    def _bin_state(obs: dict, action: dict) -> dict:
        ms = float(np.mean([obs[f"sensor_{i}"] for i in range(4)]))
        bs = float(obs["buf_01"] + obs["buf_12"] + obs["buf_23"])
        return {
            "shift": int(obs["shift"]),
            "changeover": int(obs["changeover"]),
            "pm": int(action["pm_threshold"]),
            "bc": int(action["buf_cap"]),
            "wear_bin": 0 if ms < 5 else (1 if ms < 11 else 2),
            "buf_bin": 0 if bs < 4 else (1 if bs < 12 else 2),
        }

    @staticmethod
    def _bin_val(val: float, edges: tuple[float, ...]) -> int:
        for i, e in enumerate(edges):
            if val < e:
                return i
        return len(edges)

    BIN_SPECS = {
        "produced": ((6.0, 9.0, 12.0), (4.5, 7.5, 10.5, 13.5)),
        "downtime": ((15.0, 35.0, 55.0), (7.5, 25.0, 45.0, 65.0)),
        "wip": ((6.0, 12.0, 20.0), (4.0, 9.0, 16.0, 26.0)),
    }

    def _induce_target(self, states: list[dict], labels: list[int]):
        """v1-style exact separation: find 1- or 2-literal conjunction matching ONLY pos."""
        counts = defaultdict(int)
        for lab in labels:
            counts[lab] += 1
        default_lab = max(counts, key=counts.get)
        lits = []
        for k in states[0]:
            for v in sorted({s[k] for s in states}):
                lits.append((k, "==", v))
                lits.append((k, "!=", v))

        learned = []
        for lab in sorted(counts):
            if lab == default_lab:
                continue
            self.total_rules_tried += 1
            pos = [s for s, l in zip(states, labels) if l == lab]
            neg = [s for s, l in zip(states, labels) if l != lab]
            good = [
                (k, op, v) for (k, op, v) in lits
                if all((s[k] == v if op == "==" else s[k] != v) for s in pos)
            ]
            found = None
            for l1 in good:
                if not any((s[l1[0]] == l1[2] if l1[1] == "==" else s[l1[0]] != l1[2]) for s in neg):
                    found = [l1]
                    break
            if found is None:
                for i in range(len(good)):
                    for j in range(i + 1, len(good)):
                        c = (good[i], good[j])
                        if not any(
                            all((s[k] == v if op == "==" else s[k] != v) for k, op, v in c)
                            for s in neg
                        ):
                            found = list(c)
                            break
                    if found is not None:
                        break
            if found is not None:
                learned.append((lab, found))
            else:
                self.memo_fallbacks += 1
        return learned, default_lab

    def _fit_impl(self, transitions: list[dict]):
        states = [self._bin_state(t["obs"], t["action"]) for t in transitions]
        self.rules = {}
        self.defaults = {}
        self.memo_fallbacks = 0
        self.total_rules_tried = 0
        for name, (edges, _) in self.BIN_SPECS.items():
            labs = [self._bin_val(float(t["metrics"][name]), edges) for t in transitions]
            self.rules[name], self.defaults[name] = self._induce_target(states, labs)
        # Mean next-state stats for rollout continuity
        self.mean_buf_frac = float(np.mean([
            (t["next_obs"]["buf_01"] + t["next_obs"]["buf_12"] + t["next_obs"]["buf_23"])
            / max(1.0, 3.0 * t["action"]["buf_cap"])
            for t in transitions
        ]))
        self.mean_sensor = float(np.mean([
            np.mean([t["next_obs"][f"sensor_{i}"] for i in range(4)]) for t in transitions
        ]))

    def fit(self, transitions: list[dict]):
        self.history = list(transitions)
        self._fit_impl(self.history)
        self._calibrate_baseline()
        return self

    def predict_step(self, obs: dict, action: dict) -> tuple[dict, dict]:
        st = self._bin_state(obs, action)
        met = {}
        for name, (_, centers) in self.BIN_SPECS.items():
            chosen = self.defaults[name]
            for lab, cond in self.rules[name]:
                if all((st[k] == v if op == "==" else st[k] != v) for k, op, v in cond):
                    chosen = lab
                    break
            met[name] = centers[chosen]
        nobs = dict(obs)
        bc = float(action["buf_cap"])
        for b in ("buf_01", "buf_12", "buf_23"):
            nobs[b] = self.mean_buf_frac * bc
        for i in range(4):
            nobs[f"sensor_{i}"] = self.mean_sensor
            nobs[f"down_{i}"] = 0.0
        return nobs, met


class NeuralWorldModel(_DriftMixin):
    """Scikit-learn MLPRegressor baseline on raw features."""
    name = "mlp_neural"

    def __init__(self, use_drift: bool = False):
        self.scaler_x = StandardScaler()
        self.scaler_y = StandardScaler()
        self.mlp = None
        self._init_drift(use_drift=use_drift)

    def _fit_impl(self, transitions: list[dict]):
        X = np.array([encode_x(t["obs"], t["action"]) for t in transitions])
        Y = np.array([encode_y(t) for t in transitions])
        Xs = self.scaler_x.fit_transform(X)
        Ys = self.scaler_y.fit_transform(Y)
        self.mlp = MLPRegressor(
            hidden_layer_sizes=(64, 32),
            max_iter=600,
            alpha=0.15,
            random_state=0,
            early_stopping=False,
        )
        self.mlp.fit(Xs, Ys)

    def fit(self, transitions: list[dict]):
        self.history = list(transitions)
        self._fit_impl(self.history)
        self._calibrate_baseline()
        return self

    def predict_step(self, obs: dict, action: dict) -> tuple[dict, dict]:
        x = self.scaler_x.transform(np.array([encode_x(obs, action)]))
        ys = self.mlp.predict(x)
        y = self.scaler_y.inverse_transform(ys)[0]
        return decode_y(obs, action, y)


class GBTWorldModel(_DriftMixin):
    """Scikit-learn HistGradientBoostingRegressor baseline on raw features."""
    name = "gradient_boosting"

    def __init__(self, use_drift: bool = True):
        self.models: list[HistGradientBoostingRegressor] = []
        self._init_drift(use_drift=use_drift)

    def _fit_impl(self, transitions: list[dict]):
        X = np.array([encode_x(t["obs"], t["action"]) for t in transitions])
        Y = np.array([encode_y(t) for t in transitions])
        min_leaf = max(4, min(15, len(transitions) // 12))
        self.models = []
        for j in range(Y.shape[1]):
            m = HistGradientBoostingRegressor(
                max_depth=4,
                max_iter=50,
                learning_rate=0.08,
                min_samples_leaf=min_leaf,
                random_state=0,
            )
            m.fit(X, Y[:, j])
            self.models.append(m)

    def fit(self, transitions: list[dict]):
        self.history = list(transitions)
        self._fit_impl(self.history)
        self._calibrate_baseline()
        return self

    def predict_step(self, obs: dict, action: dict) -> tuple[dict, dict]:
        x = np.array([encode_x(obs, action)])
        y = np.array([m.predict(x)[0] for m in self.models])
        return decode_y(obs, action, y)


class LookupTableWorldModel(_DriftMixin):
    """Discretized lookup table with hierarchical fallback:
       (pm, bc, shift, changeover) -> (pm, bc) -> global mean.
    """
    name = "lookup_table"

    def __init__(self, use_drift: bool = False):
        self.fine = {}
        self.coarse = {}
        self.global_mean = None
        self._init_drift(use_drift=use_drift)

    def _fit_impl(self, transitions: list[dict]):
        g_fine = defaultdict(list)
        g_coarse = defaultdict(list)
        all_y = []
        for t in transitions:
            y = encode_y(t)
            all_y.append(y)
            pm = int(t["action"]["pm_threshold"])
            bc = int(t["action"]["buf_cap"])
            k_fine = (pm, bc, int(t["obs"]["shift"]), int(t["obs"]["changeover"]))
            g_fine[k_fine].append(y)
            g_coarse[(pm, bc)].append(y)
        self.fine = {k: np.mean(v, axis=0) for k, v in g_fine.items()}
        self.coarse = {k: np.mean(v, axis=0) for k, v in g_coarse.items()}
        self.global_mean = np.mean(all_y, axis=0)

    def fit(self, transitions: list[dict]):
        self.history = list(transitions)
        self._fit_impl(self.history)
        self._calibrate_baseline()
        return self

    def predict_step(self, obs: dict, action: dict) -> tuple[dict, dict]:
        pm = int(action["pm_threshold"])
        bc = int(action["buf_cap"])
        k_fine = (pm, bc, int(obs["shift"]), int(obs["changeover"]))
        if k_fine in self.fine:
            y = self.fine[k_fine]
        elif (pm, bc) in self.coarse:
            y = self.coarse[(pm, bc)]
        else:
            y = self.global_mean
        return decode_y(obs, action, y)
