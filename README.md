# just-keep-swm-ing
Just Keep SWM-ing
A hypothetical approach to creating Symbolic World Models (NeoCognition, 2026)
https://neocognition.io/blog/continual-learning-is-world-modeling

## Demo

A working symbolic world model demo lives in [`symbolic-world-models/`](symbolic-world-models/).
That folder has the plain-language write-up, the toy production cell, the rule-induction learner, and saved run artifacts.

Python 3, standard library only:

```bash
cd symbolic-world-models
python3 run_demo.py
python3 -m unittest test_demo.py
```

`run_demo.py` writes `results.json`. Over 5 seeds, held-out next-state accuracy is about 99.5% for the symbolic world model and about 49.1% for a lookup-table baseline.
