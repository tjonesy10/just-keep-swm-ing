"""Rule-induction learner for a symbolic world model (no LLM involved).

The model is a set of readable rules, one group per action and state variable:

    action complete:
      finished:
        if machine == 'running' and finished <= 2: finished += 1
        otherwise: finished unchanged
      ...

Learning = for every (action, variable, outcome) find the shortest set of
conditions that separates the transitions where that outcome happened from
those where it did not (outcomes are "add k", "set to c", or "unchanged").

Continual update = add each new transition. If it contradicts an older one
(same state and action, different result), the world has changed: drop the
older transitions of that action, up to and including the contradicted one,
then re-induce. If a variable's outcomes cannot be separated by conditions
(typically old and new behaviour mixed together), also drop that action's
oldest transitions until they can.
"""
from __future__ import annotations
import itertools
from collections import defaultdict

NUMERIC_OPS = ["==", "!=", ">=", "<=", ">", "<"]
UNCHANGED = ("unchanged",)


def is_memo(c):
    return isinstance(c, tuple) and bool(c) and c[0] == "MEMO"


class SymbolicWorldModel:
    def __init__(self, detect_change=True):
        self.data = defaultdict(list)      # action -> list of (state_dict, next_state_dict)
        self.rules = defaultdict(dict)     # action -> variable -> list of (outcome, condition)
        self.detect_change = detect_change
        self.contradictions = []           # (action, state) where the world disagreed with its past
        self.dropped = defaultdict(int)    # action -> transitions retired
        self.events = []                   # human-readable update log

    # ---------- recording ----------
    def observe(self, s: dict, a: str, s2: dict, step_no=None):
        s, s2 = dict(s), dict(s2)
        if self.detect_change:
            # Exact contradiction: same full state and action, different result.
            idx = [i for i, (ps, p2) in enumerate(self.data[a]) if ps == s and p2 != s2]
            if idx:
                cut = max(idx) + 1
                self.contradictions.append((a, s))
                self.dropped[a] += cut
                self.events.append(
                    f"step {step_no}: contradiction on '{a}' in state {self._short(s)}; "
                    f"retired {cut} older '{a}' transitions")
                del self.data[a][:cut]
        self.data[a].append((s, s2))
        self.induce(a)
        if self.detect_change:
            guard = 0
            while any(is_memo(c) for v in self.rules[a] for _, c in self.rules[a][v]) \
                    and len(self.data[a]) > 1 and guard < 10000:
                del self.data[a][0]
                self.dropped[a] += 1
                guard += 1
                self.induce(a)
            if guard:
                self.events.append(f"step {step_no}: '{a}' rules could not be separated; "
                                   f"retired {guard} oldest '{a}' transitions")

    @staticmethod
    def _short(s):
        return "{" + ", ".join(f"{k}={v}" for k, v in s.items()) + "}"

    # ---------- outcomes per variable ----------
    def outcomes_for(self, action, v):
        rows = self.data[action]
        changed = [(s, s2) for s, s2 in rows if s[v] != s2[v]]
        numeric = bool(rows) and isinstance(rows[0][0][v], int)
        if changed and numeric:
            deltas = {s2[v] - s[v] for s, s2 in changed}
            targets = {s2[v] for s, s2 in changed}
            kind = "add" if len(deltas) == 1 else ("set" if len(targets) == 1 else "set_each")
        else:
            kind = "set"
        labels = []
        for s, s2 in rows:
            if s[v] == s2[v]:
                labels.append(UNCHANGED)
            elif kind == "add":
                labels.append(("add", s2[v] - s[v]))
            else:
                labels.append(("set", s2[v]))
        return labels

    @staticmethod
    def apply_outcome(s, v, outcome):
        out = dict(s)
        if outcome == UNCHANGED:
            return out
        if outcome[0] == "add":
            out[v] = out[v] + outcome[1]
        else:
            out[v] = outcome[1]
        return out

    # ---------- condition language ----------
    def clock_variables(self):
        """Variables that only ever go up across the whole experience and take
        many values (like a running counter or clock). They tend to stand in for
        'when' rather than 'why', so they are not used in rule conditions."""
        rows = [r for a in self.data for r in self.data[a]]
        if not rows:
            return set()
        clocks = set()
        for v in rows[0][0]:
            if not isinstance(rows[0][0][v], int):
                continue
            vals = [s[v] for s, _ in rows] + [s2[v] for _, s2 in rows]
            ups = all(s2[v] >= s[v] for s, s2 in rows)
            if ups and len(set(vals)) >= 5:
                clocks.add(v)
        return clocks

    def literals(self, action, target=None):
        states = [s for s, _ in self.data[action]]
        lits = []
        if not states:
            return lits
        clocks = self.clock_variables() - {target}
        for v in states[0]:
            if v in clocks:
                continue
            vals = sorted({s[v] for s in states}, key=str)
            if isinstance(states[0][v], int):
                for c in vals:
                    for op in NUMERIC_OPS:
                        lits.append((v, op, c))
            else:
                for c in vals:
                    lits.append((v, "==", c))
                    lits.append((v, "!=", c))
        return lits

    @staticmethod
    def holds(lit, s):
        v, op, c = lit
        x = s[v]
        return {"==": x == c, "!=": x != c, ">=": x >= c, "<=": x <= c,
                ">": x > c, "<": x < c}[op]

    def _separate(self, pos, neg, lits):
        if not neg:
            return []
        good = [l for l in lits if all(self.holds(l, s) for s in pos)]
        good = [l for l in good if any(not self.holds(l, s) for s in neg)]
        for k in range(1, 4):
            for combo in itertools.combinations(good, k):
                if not any(all(self.holds(l, s) for l in combo) for s in neg):
                    return list(combo)
        return None

    # ---------- induction ----------
    def induce(self, action):
        rows = self.data[action]
        if not rows:
            self.rules[action] = {}
            return
        out = {}
        for v in rows[0][0]:
            lits = self.literals(action, target=v)
            labels = self.outcomes_for(action, v)
            groups = defaultdict(list)
            for (s, _), lab in zip(rows, labels):
                groups[lab].append(s)
            rules = []
            for lab, pos in groups.items():
                if lab == UNCHANGED:
                    continue
                neg = [s for (s, _), l in zip(rows, labels) if l != lab]
                cond = self._separate(pos, neg, lits)
                if cond is None:
                    cond = ("MEMO", [dict(s) for s in pos])
                rules.append((lab, cond))
            rules.sort(key=lambda r: (-(len(r[1]) if isinstance(r[1], list) else 99), str(r[0])))
            out[v] = rules
        self.rules[action] = out

    # ---------- prediction ----------
    def predict(self, s: dict, a: str) -> dict:
        out = dict(s)
        for v, rules in self.rules.get(a, {}).items():
            for outcome, cond in rules:
                hit = (s in cond[1]) if is_memo(cond) else all(self.holds(l, s) for l in cond)
                if hit:
                    out = self.apply_outcome(out, v, outcome)
                    break
        return out

    # ---------- printing ----------
    @staticmethod
    def _fmt_lit(l):
        v, op, c = l
        return f"{v} {op} {c!r}" if isinstance(c, str) else f"{v} {op} {c}"

    def to_text(self):
        lines = []
        for a in sorted(self.data):
            lines.append(f"action {a}:")
            any_rule = False
            for v, rules in self.rules[a].items():
                if not rules:
                    continue
                any_rule = True
                lines.append(f"  {v}:")
                for outcome, cond in rules:
                    c = ("state in memorised list" if is_memo(cond)
                         else " and ".join(self._fmt_lit(l) for l in cond) or "always")
                    if outcome[0] == "add":
                        e = f"{v} {'+' if outcome[1] > 0 else '-'}= {abs(outcome[1])}"
                    else:
                        e = f"{v} = {outcome[1]!r}" if isinstance(outcome[1], str) else f"{v} = {outcome[1]}"
                    lines.append(f"    if {c}: {e}")
                lines.append(f"    otherwise: {v} unchanged")
            if not any_rule:
                lines.append("  (no change ever observed)")
        return "\n".join(lines)

    # ---------- export as a PDDL-like domain (STRIPS-style) ----------
    def to_pddl_like(self, name="production-cell"):
        lines = [f"(define (domain {name}))".replace("))", ")")]
        for a in sorted(self.data):
            for conds, effs in self._rule_combos(a):
                pre = " ".join(f"({self._fmt_lit(l)})" for l in conds) or "()"
                eff = " ".join(effs) if effs else "()"
                lines.append(f"  (:action {a}")
                lines.append(f"    :precondition (and {pre})")
                lines.append(f"    :effect (and {eff}))")
        return "\n".join(lines)

    def _rule_combos(self, a):
        """Group observed states by the model's predicted whole-state outcome,
        then describe each group's condition."""
        groups = {}
        for s, _ in self.data[a]:
            p = self.predict(s, a)
            effs = []
            for v in s:
                if p[v] != s[v]:
                    if isinstance(s[v], int):
                        d = p[v] - s[v]
                        effs.append(f"({'increase' if d > 0 else 'decrease'} ({v}) {abs(d)})")
                    else:
                        effs.append(f"(assign ({v}) {p[v]})")
            groups.setdefault(tuple(effs), []).append(s)
        out = []
        all_states = [s for s, _ in self.data[a]]
        lits = self.literals(a)
        for effs, pos in groups.items():
            if not effs:
                continue
            neg = [s for s in all_states if s not in pos]
            cond = self._separate(pos, neg, lits)
            out.append((cond if isinstance(cond, list) else [], list(effs)))
        return out


class LookupBaseline:
    """Memorises exact (state, action) -> next state; predicts no change if unseen."""
    def __init__(self):
        self.table = {}

    def observe(self, s, a, s2, step_no=None):
        self.table[(tuple(sorted(s.items())), a)] = dict(s2)

    def predict(self, s, a):
        return self.table.get((tuple(sorted(s.items())), a), dict(s))
