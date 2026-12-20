"""Generate reproducible shared datasets for all models in v2.

Historical training policies (6 of 30) deliberately exclude the true optima
(14, 4) in Regime A and (10, 4) in Regime B so models must generalize across
the policy space to make good decisions.
"""
from __future__ import annotations
import json
from pathlib import Path
from sim_line import (
    Policy, REGIME_A, REGIME_B, PM_THRESHOLDS, BUF_CAPS,
    simulate_episode, evaluate_policy_true,
)

TRAIN_POLICIES = [
    Policy(6, 2),
    Policy(10, 8),
    Policy(14, 12),
    Policy(18, 2),
    Policy(24, 6),
    Policy(99, 4),
]

HELD_OUT_POLICIES = [
    Policy(14, 4),
    Policy(10, 4),
    Policy(14, 6),
    Policy(18, 6),
    Policy(10, 2),
    Policy(24, 8),
]


def build_datasets(out_dir: str = "data") -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 960 hourly transitions in Regime A (160 hours per historical policy, interleaved in 10h blocks)
    # Interleaving ensures any prefix N in {60, 120, 240, 480, 960} covers all 6 historical policies equally.
    per_pol_A = [
        simulate_episode(pol, n_hours=160, regime=REGIME_A, seed=10 + i)["transitions"]
        for i, pol in enumerate(TRAIN_POLICIES)
    ]
    train_A = []
    for block in range(16):  # 16 blocks x 10h x 6 policies = 960
        for p_idx in range(len(TRAIN_POLICIES)):
            train_A.extend(per_pol_A[p_idx][block * 10 : (block + 1) * 10])

    # Held-out test sets (Regime A): in-distribution policies (new seeds) + unseen policies
    test_A_seen_pol = []
    for i, pol in enumerate(TRAIN_POLICIES):
        test_A_seen_pol.extend(simulate_episode(pol, n_hours=40, regime=REGIME_A, seed=200 + i)["transitions"])
    test_A_unseen_pol = []
    for i, pol in enumerate(HELD_OUT_POLICIES):
        test_A_unseen_pol.extend(simulate_episode(pol, n_hours=40, regime=REGIME_A, seed=300 + i)["transitions"])

    # Continual learning stream (Regime B): 240 hourly transitions (40h per historical policy, interleaved in 5h blocks)
    per_pol_B = [
        simulate_episode(pol, n_hours=40, regime=REGIME_B, seed=400 + i)["transitions"]
        for i, pol in enumerate(TRAIN_POLICIES)
    ]
    stream_B = []
    for block in range(8):  # 8 blocks x 5h x 6 policies = 240
        for p_idx in range(len(TRAIN_POLICIES)):
            stream_B.extend(per_pol_B[p_idx][block * 5 : (block + 1) * 5])

    # Held-out test set (Regime B): unseen policies
    test_B_unseen_pol = []
    for i, pol in enumerate(HELD_OUT_POLICIES):
        test_B_unseen_pol.extend(simulate_episode(pol, n_hours=40, regime=REGIME_B, seed=500 + i)["transitions"])

    # True brute-force policy landscape (outside judge) for Regime A and Regime B
    true_A = {}
    true_B = {}
    for pm in PM_THRESHOLDS:
        for bc in BUF_CAPS:
            k = f"{pm},{bc}"
            true_A[k] = evaluate_policy_true(Policy(pm, bc), regime=REGIME_A)
            true_B[k] = evaluate_policy_true(Policy(pm, bc), regime=REGIME_B)

    payload = {
        "train_A": train_A,
        "test_A_seen_pol": test_A_seen_pol,
        "test_A_unseen_pol": test_A_unseen_pol,
        "stream_B": stream_B,
        "test_B_unseen_pol": test_B_unseen_pol,
        "true_landscape_A": true_A,
        "true_landscape_B": true_B,
    }
    with open(out / "datasets.json", "w") as f:
        json.dump(payload, f)
    return payload


def load_datasets(out_dir: str = "data") -> dict:
    p = Path(out_dir) / "datasets.json"
    if not p.exists():
        return build_datasets(out_dir)
    with open(p) as f:
        return json.load(f)


if __name__ == "__main__":
    d = build_datasets()
    print("Built datasets:", {k: len(v) for k, v in d.items()})
    for reg, key in [("A", "true_landscape_A"), ("B", "true_landscape_B")]:
        best = max(d[key].values(), key=lambda r: r["score"])
        old_opt = d[key]["14,4"]
        print(f"Regime {reg} best: {best['policy']} score={best['score']} | (14,4) score={old_opt['score']}")
