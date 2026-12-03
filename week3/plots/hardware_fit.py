"""results/hardware_fit.csv: decay rate b of Var[d_1 C] (log Var = a - b n) on
hardware vs noiseless, over n = 4..12 (main job n = 4, 6; extension n = 8..12),
with 95% bootstrap intervals from resampling the draws at every n. Hardware
variances have the shot-noise floor subtracted.
"""
import importlib.util
import json

import numpy as np
import pandas as pd

from bp import SEED
from bp.ansatz import hea, observable
from bp.config import N_BOOT
from bp.data import ROOT, results_dir
from bp.hardware import counts_to_probs, ps_gradients
from bp.sim import zero_state

spec_ = importlib.util.spec_from_file_location("hw", ROOT / "week3/experiments/15_ibm_hardware.py")
hw = importlib.util.module_from_spec(spec_)
spec_.loader.exec_module(hw)
R = results_dir(3)
NMIN = 4

grads = {}            # (source, cost, n) -> (per-draw gradients, per-draw shot-noise variance)
for set_name in ("main", "ext"):
    spec = hw.SETS[set_name]
    counts = json.loads((R / f"{spec['tag']}_counts.json").read_text())
    for n in spec["ns"]:
        if n < NMIN:
            continue
        L, theta = spec["make_draws"](n)
        sets = hw.shifted_sets(theta)
        exact = hea(n, L).probabilities(sets, zero_state(n, len(sets)))
        raw = np.array([counts_to_probs(c, n) for c in counts[str(n)]])
        N = spec["shots"][n]
        for cost in ("global", "local"):
            o = observable(n, cost)
            g, _ = ps_gradients(exact, o, spec["draws"], None)
            grads[("noiseless", cost, n)] = (g, np.zeros_like(g))
            g, _ = ps_gradients(raw, o, spec["draws"], N)
            s2 = (raw @ o ** 2 - (raw @ o) ** 2).reshape(-1, 2)
            grads[("hardware", cost, n)] = (g, (s2[:, 0] + s2[:, 1]) / (4 * N))


def fit(ns, vs):
    return -np.polyfit(ns, np.log(vs), 1)[0]


rng = np.random.default_rng([SEED, 17])
rows = []
for source in ("noiseless", "hardware"):
    for cost in ("global", "local"):
        ns = sorted(n for (s, c, n) in grads if s == source and c == cost)
        point = [grads[(source, cost, n)][0].var(ddof=1) - grads[(source, cost, n)][1].mean() for n in ns]
        boots = []
        for _ in range(N_BOOT):
            vs = []
            for n in ns:
                g, fl = grads[(source, cost, n)]
                i = rng.integers(0, len(g), len(g))
                vs.append(max(g[i].var(ddof=1) - fl[i].mean(), 1e-12))
            boots.append(fit(ns, vs))
        lo, hi = np.percentile(boots, [2.5, 97.5])
        rows.append(dict(source=source, cost=cost, n_min=min(ns), n_max=max(ns), b=fit(ns, point), b_lo=lo, b_hi=hi))
df = pd.DataFrame(rows)
df.to_csv(R / "hardware_fit.csv", index=False)
print(df.to_string(float_format="%.3f"))
