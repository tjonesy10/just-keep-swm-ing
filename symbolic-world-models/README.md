# How to create symbolic world models

Written Dec 19, 2026, in answer to: "Can you figure out how to create Symbolic world models?" (https://neocognition.io/blog/continual-learning-is-world-modeling)

## v2 production line benchmark

A follow-up lives in [`v2/`](v2/). It tests whether a symbolic world model can choose operating policies on a stochastic 4-machine SimPy line, adapt after hidden plant changes, and beat standard ML and rule baselines when the true simulator scores the chosen policy. See [`v2/README.md`](v2/README.md) for the setup, decision-regret results, and caveats.

## 1. What the NeoCognition post means by a symbolic world model

The post, "Continual learning is world modeling" (NeoCognition Team, December 2026), argues that learning a job means building a model of that job. Its definition:

> "We call this a symbolic world model (SWM): the deep knowledge, structure, and workflows that define a job, written as structured files and code, that agents build while doing the job."

It gives three reasons the model should be symbolic and kept outside the model weights. Business software runs on symbolic rules. A company's unwritten rules change often. And a model written as files and code can be read, tested and corrected by people.

Their current SWM has three parts:
1. **A map of the software.** What each screen and button does, how it responds, and how things are laid out.
2. **Knowledge of the business.** Policies, conventions, vendors, people, and how the work is judged. Much of this is tacit and has to be picked up from history, feedback and colleagues.
3. **Programmatic skills.** Executable programs for units of work, including their steps, exception handling, and pre- and postconditions. The post contrasts these with Markdown skill files, which an agent still has to interpret each time. It cites SkillWeaver (Zheng et al., 2025, https://arxiv.org/abs/2504.07079) for programmatic skills.

**How this ties continual learning to world modeling.** The agent works through tasks. Every step is also a test of the SWM. What it learns gets consolidated into the map, the knowledge or the skills, and later steps use the model. In the post's animated example (Odoo vendor bills), task 1 took 74 actions by the agent plus 5 skill runs. Task 5 was done with 17 skill runs and no actions of its own. Two failed reviews (a missing owner sign-off, a missing vendor document) became business knowledge. The post calls this recursive self-improvement, and contrasts it with memory notes, which it calls "expansive": notes pile up, while an SWM compresses.

**Results the post claims (not independently checked):**
- On ApprenticeBench, an accounting job: DeepSeek V4.1 Flash with an SWM reaches 86% success at $0.14 per task. Opus 5.5 with memory notes reaches 88% at $12.29.
- An SWM from a $312 learning run takes Qwen 3.8 27B to 80%. Fine-tuning leaves it at 11% or below.
- On a 150-question exam about the job, Opus 5.5 scores 116 of 150 with the SWM and 26 without it.
- The post also reports gains on OSWorld 2.1, AutomationBench and ServeLearnBench.

**What the post does not give:** the learning algorithm, prompts, code, or a paper. The page links only its citations and benchmarks: SkillWeaver, ApprenticeBench (https://apprenticebench.com/), OSWorld 2.1 (https://arxiv.org/abs/2606.29537), AutomationBench (https://arxiv.org/abs/2604.18934), and ServeLearnBench (https://arxiv.org/abs/2610.07792, code at https://github.com/Infini-AI-Lab/ServeLearnBench). I found no public NeoCognition code for building SWMs. So the recipe below is put together from the research literature, not copied from NeoCognition.

## 2. A step-by-step recipe

1. **Choose the state and actions, and log transitions.** Write down the variables that describe the situation (for example machine = idle/running/down, queue = 2) and the actions available. Record every step as (state before, action, state after), plus any feedback or reward, such as a review pass or fail. NeoCognition's "map" and "knowledge" are built from this kind of record. The state must be symbolic: named fields, not pixels.
2. **Pick a representation people can read.** Options are readable code (a Python transition function), guarded rules ("if machine is running and wear is 2, then machine becomes down"), or a PDDL-style domain of preconditions and effects. For a business job, add a knowledge file of policies and a library of executable skills.
3. **Learn the rules from the log.** Either have an LLM write or edit the code or rules from the transitions (WorldCoder, GIF-MCTS, Code World Models, PoE-World), or use program synthesis or rule induction without an LLM (AutumnSynth, classical action-model learners, or the small learner in this demo). Either way, prefer the simplest rules that explain the observations.
4. **Check against held-out transitions.** Replay transitions the learner never saw and measure how often the predicted next state is exactly right. Also run multi-step rollouts, because small one-step errors add up. Keep the misses: they show which corner cases were never observed.
5. **Update when a prediction fails, and keep doing it.** Every real step is a test. When the prediction is wrong, add the new transition and revise the rules. If the same situation now gives a different result than before, the world has changed, so retire the outdated evidence instead of mixing old and new. Track accuracy over time to see whether the model recovers. This loop is the continual learning.

## 3. Main approaches (primary sources only)

Dates are the arXiv submission dates shown on each abstract page, which I checked on Dec 19, 2026.

| Approach | How it works | Inputs needed | How it updates | Strengths | Limits | Code |
| --- | --- | --- | --- | --- | --- | --- |
| **WorldCoder** (Tang, Key, Ellis; arXiv Feb 19, 2024) https://arxiv.org/abs/2402.12275 | An LLM writes the world model as Python code: a transition function and a reward function. It refines the code using transitions the code cannot explain. It prefers models that are "optimistic" about reaching reward. | Interaction experience (state, action, reward, next state) in gridworlds and task planning; an LLM | Refinement: the LLM fixes its program using the transitions it got wrong. Knowledge transfers to new environments by editing the old code. | Sample-efficient compared with deep RL; code can be inspected | Needs an LLM; tested on gridworlds and planning tasks | https://github.com/haotang1995/worldcoder |
| **GIF-MCTS** (Dainese et al.; arXiv May 24, 2024; NeurIPS 2024) https://arxiv.org/abs/2405.15383 | An LLM generates a code world model, and Monte Carlo tree search guides generating, improving and fixing it, using unit tests and trajectories as feedback | Offline RL trajectories plus text descriptions of the environment (the Code World Models Benchmark, 18 environments) | Offline: it improves code against the fixed dataset | More accurate code than the baselines; planning with the code is fast | Offline setting; needs an LLM | https://github.com/nicoladainese96/code-world-models |
| **Code World Models for General Game Playing** (Lehrach et al.; arXiv Oct 6, 2025) https://arxiv.org/abs/2510.04542 | An LLM turns natural-language rules and game trajectories into Python functions for transitions, legal moves and termination, plus value and hidden-state inference functions. MCTS then plans on that model. | Game rules in text and/or trajectories; an LLM | Not a continual-learning method as described; the model is synthesized for each game | Matched or beat Gemini 2.5 Pro in 9 of 10 games; the rules can be checked | Board and card games | No code link found on the arXiv pages |
| **PoE-World** (Piriyakulkij et al.; arXiv May 16, 2025) https://arxiv.org/abs/2505.10819 | An LLM synthesizes many small programmatic "experts", combined as a weighted product, to give a stochastic world model | A few observations from Atari Pong and Montezuma's Revenge (object states) | New experts can be added and reweighted (my reading of the method; I did not check the update details in the code) | Learns complex, stochastic dynamics from little data | Needs an LLM; object-level state | https://github.com/topwasu/poe-world |
| **OneLife** (Khan et al.; arXiv Oct 14, 2025; ICLR 2026) https://arxiv.org/abs/2510.12088 | Probabilistic program laws, each with a precondition and an effect, that switch on only in relevant states. Learned from a single life of unguided exploration. | Object-oriented symbolic state from Crafter-OO; an LLM drives exploration | Laws are optimized within a probabilistic programming framework | Handles stochastic dynamics and sparse rules | Research setting in one game family | https://github.com/codezakh/onelife |
| **Autumn / AutumnSynth** (Das, Solar-Lezama, Tenenbaum, Tavares; POPL 2023) https://dl.acm.org/doi/10.1145/3571249 and https://www.basis.ai/blog/autumn/ (Feb 1, 2023) | Program synthesis in the Autumn language finds the source code of simple 2D games from observed frames and actions | Observed grid states and actions | Synthesis over the observations (I did not verify incremental updating) | No LLM needed; causal, readable programs | Small grid games | No public repo verified (the ACM page returned 403 to my fetch) |
| **AutumnBench / WorldTest** (Warrier et al.; arXiv Oct 22, 2025) https://arxiv.org/abs/2510.19788 | A benchmark that tests world models with questions about the whole environment, such as reachability and interventions, not just next-step prediction | 43 grid-world environments, 129 tasks | n/a (evaluation) | Close to the post's 150-question "what-if" exam; humans beat frontier models | Grid worlds | Not checked |
| **Action-model learning / PDDL** (e.g. Juba, Le, Stern, "Safe Learning of Lifted Action Models", arXiv Jul 9, 2021, https://arxiv.org/abs/2107.04169; and "Do LLMs Need a Domain? Learning Action Models for Generalized Planning", Benyamin, Shperberg, Stern, arXiv Dec 17, 2026, https://arxiv.org/abs/2612.28069) | Learns action preconditions and effects (a PDDL domain) from observed trajectories | Fully observed state trajectories with actions | Re-learn from the accumulated trajectories | No LLM needed; outputs a planner-ready domain. The 2026 paper found models from classical learners helped an open LLM plan, while domains the LLM wrote itself roughly halved coverage (their numbers). | Assumes structured, fully observed states | Not checked |
| **Neuro-symbolic synergy (NeSyS)** (Zhao et al.; arXiv Feb 11, 2026; COLM 2026) https://arxiv.org/abs/2602.10480 | Pairs an LLM world model with executable symbolic rules. The rules rerank the LLM's predicted transitions, and each side trains on what the other explains poorly. | Trajectories from ScienceWorld, WebShop, PlanCraft | Alternating training between the neural and symbolic parts | More accurate and data-efficient than either alone (their claim) | Hybrid, so less fully readable | https://github.com/tianyi-lab/NeSyS |

How these relate to the post: the post's SWM is broader than a transition function. It adds a software map, business knowledge and executable skills, and it is learned while doing real work. The transition-learning methods above are the best-documented way to build the predictive core. SkillWeaver, which the post cites, covers the skill part.

## 4. The demo

Folder: `symbolic-world-models/` (this directory). From the repo root, `cd symbolic-world-models` first.

| File | What it is |
| --- | --- |
| env.py | A generic toy production cell. State: machine (idle/running/down), queue (cap 3), finished (cap 3), wear, shipped. Actions: arrive, start, complete, repair, ship. An action whose conditions aren't met does nothing. |
| learner.py | The symbolic world model learner, plus a lookup-table baseline |
| run_demo.py | Runs all experiments over 5 seeds and writes the results |
| test_demo.py | A few unit checks for the cell and the learner |
| results.json, run_output.txt | Actual outputs |
| learned_model_before_change.txt, learned_model_after_update.txt | The learned rules, readable |
| domain_before_change.pddl, domain_after_update.pddl | The same rules exported in a PDDL-like form |
| update_log_seed0.txt | What the learner retired after the change (seed 0) |

Run it with: `python3 run_demo.py` (Python 3, standard library only, a few seconds). Optional: `python3 -m unittest test_demo.py`.

**No LLM was used.** The box has no LLM API key, and nothing was bought or signed up for. The learner is plain rule induction:
- For each action and each state variable, it lists the outcomes seen ("add 1", "set to down", "unchanged").
- For each outcome it searches for the shortest condition (1 to 3 comparisons such as queue <= 2 or machine == 'down') that is true whenever that outcome happened and never when it didn't.
- If no condition can separate them, it falls back to memorizing the states.
- One guard: a variable that only ever goes up and takes many values, like the shipped counter, is treated as a clock and not used in conditions. Without this guard, after the change the learner wrote rules like "shipped != 10", which used time as a stand-in for the cause.

**How it updates:**
- Each new transition is added.
- If the rules for that action can no longer be separated by conditions, old and new behavior are mixed, so the learner retires that action's oldest transitions until they can.
- If the same full state and action gives a different result than before, it retires the older transitions up to that point.

This is a stand-in for the "LLM edits its code when a prediction fails" step in WorldCoder. The loop is the same; only the way rules are proposed differs.

### Results (means over seeds 0–4; ranges in results.json)

**Part 1: learn from 200 logged steps, test on transitions never seen (unseen state-action pairs).**

| | Symbolic world model | Lookup table |
| --- | --- | --- |
| Training transitions | 1.000 | – |
| Held-out, unseen pairs (about 76 per seed) | **0.995** (0.975–1.000) | 0.491 |
| Held-out from a different starting state | **0.998** | 0.519 |

The lookup table scores about 0.5 because it predicts "no change" for anything unseen, and many unseen actions do nothing.

**Part 3: held-out accuracy vs. amount of experience (unseen pairs only).**

| Logged steps | 10 | 20 | 40 | 80 | 160 | 320 |
| --- | --- | --- | --- | --- | --- | --- |
| Symbolic world model | 0.614 | 0.725 | 0.853 | 0.990 | 0.996 | 0.996 |
| Lookup table | 0.525 | 0.525 | 0.525 | 0.525 | 0.525 | 0.528 |

**Part 2: the world changes.** After 200 steps, the cell quietly changes: the machine now breaks down at wear 2 instead of 3. The learner then sees 150 more steps.

| | Mean |
| --- | --- |
| Test accuracy on the changed cell, before any update | 0.900 |
| Prediction failures during the 150 steps, with change handling | 3.2 (2–5) |
| Test accuracy on the changed cell, after updates | **0.999** (0.997–1.000) |
| Same stream, but just adding data with no retiring of old evidence: failures | 12.0 (10–15) |
| Same, test accuracy after | 0.908 |
| Accuracy on the old cell after adapting (the old behavior is intentionally replaced) | 0.952 |

For seed 0, test accuracy on the changed cell by step was 0.902 through step 30, 0.934 at step 40, and 1.000 from step 50 on.

**Part 4: a corner case never seen.** In seed 3, the first 200 steps never included finishing a job while the finished-goods buffer was full (3). The learned rule said "if machine == 'running': finished += 1", and it missed 2 of 79 held-out transitions. After learning from those 2 misses, the rule became "if machine == 'running' and finished <= 2: finished += 1", and held-out accuracy went to 1.000.

**Part 5: exhaustive and multi-step checks.**
- One-step accuracy over every reachable state-action pair (21,800 pairs): 0.970 before the change, 0.976 after adapting.
- 5-step rollouts from reachable start states, checking the final state: 0.918 before, 0.934 after.
- The remaining errors come from the finished-buffer cap in seeds where it was rarely seen.

### The learned rules (seed 0)

Before the change:
~~~
action complete:
  machine:
    if machine != 'idle' and wear == 2: machine = 'down'
    if machine != 'idle' and wear <= 1: machine = 'idle'
    otherwise: machine unchanged
  wear:
    if machine == 'running': wear += 1
...
action repair:
  wear:
    if machine == 'down': wear -= 3
~~~

After the change and the updates:
~~~
action complete:
  machine:
    if machine == 'running' and wear != 0: machine = 'down'
    if machine != 'idle' and wear == 0: machine = 'idle'
    otherwise: machine unchanged
...
action repair:
  wear:
    if machine == 'down': wear = 0
~~~

Both match the true behavior. "wear != 0" while running means wear is 1 or more, so the machine goes down after that job. Repair learned "wear = 0" once it had seen the machine down at two different wear levels. Some learned conditions are equivalent to the true ones but worded differently, such as "machine != 'idle'" where the truth is "running". That is harmless here but worth a review by a person.

### Limits of the demo
- It is a tiny, fully observed, deterministic world with named variables. Real jobs have messier observations, hidden state and noise.
- The learner only proposes conditions that are conjunctions of up to 3 comparisons, and effects of the form "add k" or "set to c".
- The "clock variable" guard is a heuristic.
- Retiring old evidence assumes a lasting change. It would be wrong if the world alternated between regimes.
- No LLM was involved, so this does not test the LLM-written-code approach. With an API key, the same loop could ask an LLM to propose or repair rules, then check them with the same held-out tests.

## 5. Where this could apply in manufacturing (generic)

- **Machine and line behavior.** Learn rules such as "the filler stops when the downstream buffer is full" or "changeover takes a setup step" from PLC, MES or event logs written as state, action and next state. Then predict jams and test what-if schedules against the learned rules.
- **Maintenance thresholds.** The demo's hidden change is like a wear or failure threshold that shifts after a tooling or material change. Prediction failures flag the drift, and the readable rule shows what changed.
- **ERP and process rules.** Approval limits, who signs off on what, and how exceptions are handled are exactly the tacit business knowledge in the post. A symbolic model of them can be audited by the people who know the process.
- **Agent skills.** Repeated office or planning tasks can become checked, executable skills, so a smaller model can run them reliably.

Keep anything company-confidential out of public write-ups of such a model.
