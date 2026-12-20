"""Run the full v2 symbolic world model benchmark in one command.

Usage:
    venv/bin/python run_benchmark.py

Produces:
    results.json
    cwm_revision_log.txt
    learned_rules_A.txt
    learned_rules_B.txt
"""
from __future__ import annotations
import json
import time
import warnings
import numpy as np

warnings.filterwarnings("ignore")

from dataset import load_datasets
from eval_utils import evaluate_predictions, plan_policy
from cwm_revisions.cwm_v0 import CodeWorldModelV0
from cwm_revisions.cwm_v1 import CodeWorldModelV1
from cwm_revisions.cwm_v2 import CodeWorldModelV2
from cwm_revisions.cwm_v3 import CodeWorldModelV3
from cwm_revisions.cwm_v4 import CodeWorldModelV4
from cwm_revisions.cwm_v5 import CodeWorldModelV5
from models import (
    ExtendedRuleWorldModel,
    V1BinnedRuleBaseline,
    NeuralWorldModel,
    GBTWorldModel,
    LookupTableWorldModel,
)

DATA_SIZES = [60, 120, 240, 480, 960]


def run_all() -> dict:
    t0 = time.time()
    data = load_datasets("data")
    train_480 = data["train_A"][:480]
    test_A_seen = data["test_A_seen_pol"]
    test_A_unseen = data["test_A_unseen_pol"]
    stream_B = data["stream_B"]
    test_B_unseen = data["test_B_unseen_pol"]
    land_A = data["true_landscape_A"]
    land_B = data["true_landscape_B"]

    results = {}

    # 1. WorldCoder iterative revision progression (v0 -> v5) on N=480
    print("=== 1. WorldCoder revision progression (N=480, Regime A) ===")
    rev_notes = {
        "cwm_v0": "Naive constant-mean baseline (ignores policy, shift, changeover, wear).",
        "cwm_v1": "Added buf_cap/WIP scaling, shift & changeover effects; still ignored PM/wear -> confounded buf_cap with PM.",
        "cwm_v2": "Added wear-sensor evolution + planned PM (1/pm) and convex breakdown hazard -> regret fell 21.99 -> 2.31.",
        "cwm_v3": "Separated planned PM vs breakdown throughput penalties, per-product changeovers, per-machine sensors, 1/(bc+1) blocking.",
        "cwm_v4": "Propagated calibrated expected down_i in rollouts + online drift detection.",
        "cwm_v5": "Replaced hardcoded 's >= pm - 6' step with scale-free 'mean(s/pm)' + 1/pm^2 after Regime B sensor-drift diagnostic.",
    }
    revisions = []
    rev_lines = []
    for cls in (
        CodeWorldModelV0, CodeWorldModelV1, CodeWorldModelV2,
        CodeWorldModelV3, CodeWorldModelV4, CodeWorldModelV5,
    ):
        m = cls().fit(train_480)
        ev_u = evaluate_predictions(m, test_A_unseen)
        pl = plan_policy(m, land_A)
        row = {
            "revision": m.name,
            "note": rev_notes[m.name],
            "test_unseen": ev_u,
            "decision": pl,
        }
        revisions.append(row)
        line = (
            f"{m.name:8s} | comp_mae={ev_u['composite_mae']:.3f} "
            f"prod_r2={ev_u['produced_r2']:+.3f} down_r2={ev_u['downtime_r2']:+.3f} wip_r2={ev_u['wip_r2']:+.3f} "
            f"| chosen={pl['chosen_policy']} regret={pl['regret']:.2f}"
        )
        print(" ", line)
        rev_lines.append(line + "\n  Change: " + rev_notes[m.name])
    results["worldcoder_revisions"] = revisions
    with open("cwm_revision_log.txt", "w") as f:
        f.write("\n".join(rev_lines) + "\n")

    # 2. Main comparison across all 6 models at N=480 (Regime A)
    print("\n=== 2. Model comparison on Regime A (N=480) ===")
    model_specs = [
        ("cwm_v5", lambda: CodeWorldModelV5()),
        ("extended_rule_learner", lambda: ExtendedRuleWorldModel(use_drift=True)),
        ("v1_rule_learner_binned", lambda: V1BinnedRuleBaseline(use_drift=False)),
        ("gradient_boosting", lambda: GBTWorldModel(use_drift=True)),
        ("mlp_neural", lambda: NeuralWorldModel(use_drift=True)),
        ("lookup_table", lambda: LookupTableWorldModel(use_drift=True)),
    ]
    main_cmp = []
    for name, ctor in model_specs:
        m = ctor().fit(train_480)
        ev_s = evaluate_predictions(m, test_A_seen)
        ev_u = evaluate_predictions(m, test_A_unseen)
        pl = plan_policy(m, land_A)
        row = {
            "model": name,
            "test_seen_pol": ev_s,
            "test_unseen_pol": ev_u,
            "decision": pl,
        }
        if hasattr(m, "memo_fallbacks"):
            row["v1_exact_rule_fallbacks"] = f"{m.memo_fallbacks}/{m.total_rules_tried}"
        if name == "extended_rule_learner":
            with open("learned_rules_A.txt", "w") as f:
                f.write(m.to_text() + "\n")
        main_cmp.append(row)
        print(
            f"  {name:24s} | seen_mae={ev_s['composite_mae']:.3f} unseen_mae={ev_u['composite_mae']:.3f} "
            f"| pol={pl['chosen_policy']} regret={pl['regret']:.2f}"
        )
    results["regime_A_comparison_N480"] = main_cmp

    # 3. Data-efficiency curve (N = 60, 120, 240, 480, 960)
    print("\n=== 3. Data-efficiency curve (unseen-policy MAE & decision regret) ===")
    curve = []
    for n in DATA_SIZES:
        sub = data["train_A"][:n]
        row = {"n_transitions": n, "models": {}}
        parts = []
        for name, ctor in model_specs:
            m = ctor().fit(sub)
            ev_u = evaluate_predictions(m, test_A_unseen)
            pl = plan_policy(m, land_A)
            row["models"][name] = {
                "composite_mae": ev_u["composite_mae"],
                "produced_r2": ev_u["produced_r2"],
                "downtime_r2": ev_u["downtime_r2"],
                "wip_r2": ev_u["wip_r2"],
                "chosen_policy": pl["chosen_policy"],
                "regret": pl["regret"],
            }
            parts.append(f"{name[:6]}:{pl['regret']:.1f}")
        curve.append(row)
        print(f"  N={n:3d} | regret -> " + "  ".join(parts))
    results["data_efficiency"] = curve

    # 4. Continual learning: Regime A (480h) -> silent switch to Regime B (240h stream)
    print("\n=== 4. Continual learning (Regime A -> Regime B, 3 hidden changes) ===")
    cl_specs = [
        ("cwm_v5 (drift-reset)", lambda: CodeWorldModelV5(drift_z=2.0, drift_window=30, cooldown=180)),
        ("cwm_v5 (no-reset)", lambda: CodeWorldModelV5(drift_z=99.0, drift_window=30, cooldown=999)),
        ("extended_rule_learner", lambda: ExtendedRuleWorldModel(use_drift=True)),
        ("gradient_boosting (drift)", lambda: GBTWorldModel(use_drift=True)),
        ("gradient_boosting (no-reset)", lambda: GBTWorldModel(use_drift=False)),
        ("mlp_neural", lambda: NeuralWorldModel(use_drift=True)),
        ("lookup_table", lambda: LookupTableWorldModel(use_drift=True)),
    ]
    cl_rows = []
    for label, ctor in cl_specs:
        m = ctor().fit(train_480)
        evB_before = evaluate_predictions(m, test_B_unseen)
        plB_before = plan_policy(m, land_B)
        miss_thresh = m.base_err_mean + 1.0 * m.base_err_std
        errs_stream = []
        high_err_misses = 0
        # Evaluate test_B_unseen every 30 steps to measure recovery trajectory
        recovery_curve = [{"step": 0, "test_B_mae": evB_before["composite_mae"]}]
        for idx, t in enumerate(stream_B, 1):
            err, _ = m.observe_online(t, idx)
            errs_stream.append(err)
            if err > miss_thresh:
                high_err_misses += 1
            if idx % 30 == 0:
                recovery_curve.append({
                    "step": idx,
                    "test_B_mae": evaluate_predictions(m, test_B_unseen)["composite_mae"],
                })
        # Final refit on accumulated post-drift history
        if hasattr(m, "_fit_params"):
            m._fit_params(m.history)
        elif hasattr(m, "_fit_impl"):
            m._fit_impl(m.history)

        evB_after = evaluate_predictions(m, test_B_unseen)
        plB_after = plan_policy(m, land_B)
        evA_after = evaluate_predictions(m, test_A_unseen)

        # Misses-to-recover: count of high-error misses before first checkpoint within 5% of final test_B_mae
        target_mae = evB_after["composite_mae"] * 1.05
        rec_step = None
        for pt in recovery_curve[1:]:
            if pt["test_B_mae"] <= target_mae:
                rec_step = pt["step"]
                break
        misses_to_rec = (
            sum(1 for e in errs_stream[:rec_step] if e > miss_thresh)
            if rec_step is not None else high_err_misses
        )

        if label == "extended_rule_learner":
            with open("learned_rules_B.txt", "w") as f:
                f.write(m.to_text() + "\n")

        row = {
            "model": label,
            "drift_detected_at": list(m.drift_detected_at),
            "test_B_mae_before": evB_before["composite_mae"],
            "test_B_mae_after": evB_after["composite_mae"],
            "test_B_prod_r2_after": evB_after["produced_r2"],
            "test_B_down_r2_after": evB_after["downtime_r2"],
            "test_B_wip_r2_after": evB_after["wip_r2"],
            "regime_B_regret_before": plB_before["regret"],
            "regime_B_decision_after": plB_after,
            "high_error_misses_total": high_err_misses,
            "recovery_checkpoint_step": rec_step,
            "misses_to_recover": misses_to_rec,
            "forgetting_test_A_mae_after": evA_after["composite_mae"],
            "recovery_curve": recovery_curve,
        }
        cl_rows.append(row)
        print(
            f"  {label:28s} | drift={str(m.drift_detected_at):6s} | B_mae {evB_before['composite_mae']:.2f}->{evB_after['composite_mae']:.2f} "
            f"| misses_rec={misses_to_rec:2d} (step {rec_step}) | B_pol={plB_after['chosen_policy']} B_reg={plB_after['regret']:5.2f} "
            f"| A_mae={evA_after['composite_mae']:.2f}"
        )
    results["continual_learning_A_to_B"] = cl_rows

    results["elapsed_sec"] = round(time.time() - t0, 2)
    with open("results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nDone in {results['elapsed_sec']}s. Saved results.json.")
    return results


if __name__ == "__main__":
    run_all()
