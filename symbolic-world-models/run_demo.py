"""Run the symbolic world model demo and write results.

Usage: python3 run_demo.py
Writes results.json, learned_model_before_change.txt, learned_model_after_update.txt
"""
import json, random
from collections import defaultdict
from env import State, INITIAL, ACTIONS, step
from learner import SymbolicWorldModel, LookupBaseline

SEEDS = [0, 1, 2, 3, 4]


def explore(seed, n_steps, regime="A", start=INITIAL, policy=None):
    rng = random.Random(seed)
    s = start
    out = []
    for _ in range(n_steps):
        a = policy(rng, s) if policy else rng.choice(ACTIONS)
        s2 = step(s, a, regime)
        out.append((s.as_dict(), a, s2.as_dict()))
        s = s2
    return out


def random_operator(rng, s):
    # a plausible operator: mostly moves work forward, sometimes tries things out of order
    return rng.choices(ACTIONS, weights=[3, 3, 3, 1, 2])[0]


def key(t):
    s, a, s2 = t
    return (tuple(sorted(s.items())), a)


def accuracy(model, transitions):
    if not transitions:
        return None
    ok = sum(model.predict(s, a) == s2 for s, a, s2 in transitions)
    return ok / len(transitions)


def per_action(model, transitions):
    tot, hit = defaultdict(int), defaultdict(int)
    for s, a, s2 in transitions:
        tot[a] += 1
        hit[a] += model.predict(s, a) == s2
    return {a: round(hit[a] / tot[a], 3) for a in sorted(tot)}


def unique(transitions):
    seen, out = set(), []
    for t in transitions:
        k = key(t)
        if k not in seen:
            seen.add(k)
            out.append(t)
    return out


def r3(x):
    return None if x is None else round(x, 3)


results = {"seeds": SEEDS, "part1_heldout": [], "part2_continual": [], "part3_learning_curve": []}

# ---------------- Part 1: learn from a log, test on held-out transitions ----------------
for seed in SEEDS:
    log = explore(seed, 300, "A", policy=random_operator)
    train_stream = log[:200]
    train_keys = {key(t) for t in train_stream}
    heldout = [t for t in unique(log[200:]) if key(t) not in train_keys]
    # also a held-out set from a different start state, to reach states the log rarely visits
    other = explore(1000 + seed, 300, "A", start=State("down", 2, 2, 3, 5), policy=None)
    heldout_other = [t for t in unique(other) if key(t) not in train_keys]

    swm, lut = SymbolicWorldModel(), LookupBaseline()
    for s, a, s2 in train_stream:
        swm.observe(s, a, s2)
        lut.observe(s, a, s2)
    changed = [t for t in heldout if t[0] != t[2]]
    results["part1_heldout"].append({
        "seed": seed,
        "train_transitions": len(train_stream),
        "train_unique_state_action": len(train_keys),
        "heldout_unseen": len(heldout),
        "heldout_unseen_with_change": len(changed),
        "swm_train": r3(accuracy(swm, train_stream)),
        "swm_heldout": r3(accuracy(swm, heldout)),
        "lookup_heldout": r3(accuracy(lut, heldout)),
        "heldout_other_start": len(heldout_other),
        "swm_heldout_other_start": r3(accuracy(swm, heldout_other)),
        "lookup_heldout_other_start": r3(accuracy(lut, heldout_other)),
        "swm_heldout_per_action": per_action(swm, heldout),
    })
    if seed == 0:
        model_text_A = swm.to_text()

# ---------------- Part 2: the world changes; update on prediction failures ----------------
for seed in SEEDS:
    log = explore(seed, 200, "A", policy=random_operator)
    swm = SymbolicWorldModel()
    naive = SymbolicWorldModel(detect_change=False)
    for s, a, s2 in log:
        swm.observe(s, a, s2)
        naive.observe(s, a, s2)
    if seed == 0:
        before_txt = swm.to_text()

    stream_B = explore(500 + seed, 150, "B", policy=random_operator)
    test_B = unique(explore(900 + seed, 400, "B", start=State("down", 1, 1, 2, 3)))
    test_A = unique(explore(700 + seed, 400, "A", start=State("down", 1, 1, 2, 3)))

    acc_B_before = accuracy(swm, test_B)
    failures, updates, curve = 0, 0, []
    naive_failures = 0
    first_failure_at = None
    for i, (s, a, s2) in enumerate(stream_B, 1):
        pred = swm.predict(s, a)
        if pred != s2:
            failures += 1
            if first_failure_at is None:
                first_failure_at = i
            swm.observe(s, a, s2)   # learn from the surprise
            updates += 1
        else:
            swm.data[a].append((dict(s), dict(s2)))  # confirmed; keep as evidence, no re-induce
        if naive.predict(s, a) != s2:
            naive_failures += 1
            naive.observe(s, a, s2, i)
        if i % 10 == 0:
            curve.append({"step": i, "test_B": r3(accuracy(swm, test_B))})
    if seed == 0:
        after_txt = swm.to_text()
        curve0 = curve
    results["part2_continual"].append({
        "seed": seed,
        "test_B_before_change_model": r3(acc_B_before),
        "stream_B_steps": len(stream_B),
        "prediction_failures_in_stream": failures,
        "first_failure_at_step": first_failure_at,
        "updates": updates,
        "test_B_after_updates": r3(accuracy(swm, test_B)),
        "test_A_after_updates_forgetting_check": r3(accuracy(swm, test_A)),
        "contradictions_detected": len(swm.contradictions),
        "transitions_retired": sum(swm.dropped.values()),
        "naive_no_change_detection_stream_failures": naive_failures,
        "naive_no_change_detection_test_B_after": r3(accuracy(naive, test_B)),
    })

# ---------------- Part 3: learning curve vs amount of experience ----------------
for n in [10, 20, 40, 80, 160, 320]:
    accs, luts = [], []
    for seed in SEEDS:
        log = explore(seed, n, "A", policy=random_operator)
        keys = {key(t) for t in log}
        test = [t for t in unique(explore(900 + seed, 400, "A", start=State("down", 1, 1, 2, 3))) if key(t) not in keys]
        swm, lut = SymbolicWorldModel(), LookupBaseline()
        for s, a, s2 in log:
            swm.observe(s, a, s2)
            lut.observe(s, a, s2)
        accs.append(accuracy(swm, test))
        luts.append(accuracy(lut, test))
    results["part3_learning_curve"].append({
        "train_steps": n,
        "swm_heldout_mean": r3(sum(accs) / len(accs)),
        "lookup_heldout_mean": r3(sum(luts) / len(luts)),
    })

# ---------------- Part 4: a corner case never seen, then learned from two surprises ----------------
log = explore(3, 300, "A", policy=random_operator)
train = log[:200]
keys = {key(t) for t in train}
held = [t for t in unique(log[200:]) if key(t) not in keys]
m = SymbolicWorldModel()
for s_, a, s2 in train:
    m.observe(s_, a, s2)
misses = [t for t in held if m.predict(t[0], t[1]) != t[2]]
before_rule = m.to_text().split("  finished:")[1].split("  wear:")[0].strip()
for s_, a, s2 in misses:
    m.observe(s_, a, s2)
after_rule = m.to_text().split("  finished:")[1].split("  wear:")[0].strip()
results["part4_unseen_corner_case"] = {
    "seed": 3,
    "heldout": len(held),
    "misses_before": len(misses),
    "missed_transitions": [{"state": s_, "action": a, "true_next": s2} for s_, a, s2 in misses],
    "finished_rule_before": before_rule,
    "finished_rule_after_learning_from_misses": after_rule,
    "heldout_accuracy_after": r3(accuracy(m, held)),
}

# ---------------- Part 5: multi-step rollouts (planning-style check) ----------------
def reachable_states(regime, ship_cap=40):
    seen, frontier = {INITIAL}, [INITIAL]
    while frontier:
        s_ = frontier.pop()
        for a in ACTIONS:
            t = step(s_, a, regime)
            if t not in seen and t.shipped < ship_cap:
                seen.add(t)
                frontier.append(t)
    return sorted(seen, key=lambda x: tuple(map(str, (x.machine, x.queue, x.finished, x.wear, x.shipped))))


def one_step_reachable(model, regime):
    rs = reachable_states(regime)
    tot = ok = 0
    for s_ in rs:
        for a in ACTIONS:
            tot += 1
            ok += model.predict(s_.as_dict(), a) == step(s_, a, regime).as_dict()
    return ok / tot, tot


def rollout_acc(model, regime, seed, horizon=5, n=200):
    """Start from states the cell can actually reach, apply 5 random actions,
    and check the model's simulated end state equals the real one."""
    rng = random.Random(seed)
    rs = reachable_states(regime)
    ok = 0
    for _ in range(n):
        s_env = rng.choice(rs)
        s_mod = s_env.as_dict()
        for a in [rng.choice(ACTIONS) for _ in range(horizon)]:
            s_env = step(s_env, a, regime)
            s_mod = model.predict(s_mod, a)
        ok += s_mod == s_env.as_dict()
    return ok / n


roll = []
for seed in SEEDS:
    log = explore(seed, 200, "A", policy=random_operator)
    m = SymbolicWorldModel()
    for s_, a, s2 in log:
        m.observe(s_, a, s2)
    accA, nA = one_step_reachable(m, "A")
    row = {"seed": seed, "one_step_all_reachable_A_before": r3(accA), "reachable_state_action_pairs_A": nA,
           "rollout5_regime_A_before": r3(rollout_acc(m, "A", 40 + seed))}
    for i, (s_, a, s2) in enumerate(explore(500 + seed, 150, "B", policy=random_operator), 1):
        if m.predict(s_, a) != s2:
            m.observe(s_, a, s2, i)
        else:
            m.data[a].append((dict(s_), dict(s2)))
    accB, nB = one_step_reachable(m, "B")
    row["one_step_all_reachable_B_after_updates"] = r3(accB)
    row["rollout5_regime_B_after_updates"] = r3(rollout_acc(m, "B", 60 + seed))
    roll.append(row)
    if seed == 0:
        pddl_A = None
results["part5_rollouts"] = roll

# PDDL-like export of the seed-0 model before and after the change
m = SymbolicWorldModel()
for s_, a, s2 in explore(0, 200, "A", policy=random_operator):
    m.observe(s_, a, s2)
with open("domain_before_change.pddl", "w") as f:
    f.write(m.to_pddl_like() + "\n")
with open("update_log_seed0.txt", "w") as f:
    f.write("\n".join(m.events) + "\n")
for i, (s_, a, s2) in enumerate(explore(500, 150, "B", policy=random_operator), 1):
    if m.predict(s_, a) != s2:
        m.observe(s_, a, s2, i)
    else:
        m.data[a].append((dict(s_), dict(s2)))
with open("domain_after_update.pddl", "w") as f:
    f.write(m.to_pddl_like() + "\n")
with open("update_log_seed0.txt", "a") as f:
    f.write("\n".join(m.events) + "\n")

results["part2_seed0_recovery_curve"] = curve0
results["learned_model_regime_A_seed0"] = before_txt
results["learned_model_after_update_seed0"] = after_txt

with open("results.json", "w") as f:
    json.dump(results, f, indent=2)
with open("learned_model_before_change.txt", "w") as f:
    f.write(before_txt + "\n")
with open("learned_model_after_update.txt", "w") as f:
    f.write(after_txt + "\n")

print(json.dumps({k: v for k, v in results.items() if not k.startswith("learned")}, indent=1))
print("\n=== learned model, regime A (seed 0) ===\n" + before_txt)
print("\n=== learned model after the change and updates (seed 0) ===\n" + after_txt)
