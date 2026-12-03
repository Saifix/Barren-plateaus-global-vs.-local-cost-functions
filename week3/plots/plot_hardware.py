"""figures/hardware.{pdf,png}: gradient variance on IBM quantum hardware.

(a) Var[d_1 C] vs n for both costs, n = 2..12 (main job n <= 6, extension job
n >= 8): noiseless simulation at the same draws (line), hardware (filled, 95%
bootstrap interval), readout-corrected hardware (open) and the shot-noise
floor (dotted). (b) Local/global variance ratio, hardware vs noiseless.
(c) Hardware variance relative to noiseless.
Reads results/hardware.csv and results/hardware_ext.csv (whichever exist); with
``dry-run`` it uses the FakeFez dry runs instead (figure hardware_dryrun).
"""
import json
import sys

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

from bp.data import results_dir
from bp.style import COLORS, IEEE_FULL, save, use_style

use_style()
R = results_dir(3)
dry = "dry-run" in sys.argv
suffix = "_dryrun" if dry else ""
parts, backends = [], set()
for tag in ("hardware", "hardware_ext"):
    p = R / f"{tag}{suffix}.csv"
    if p.exists():
        parts.append(pd.read_csv(p))
        backends.add(json.loads((R / f"{tag}{suffix}_job.json").read_text())["backend"])
if not parts:
    sys.exit("no hardware results")
df = pd.concat(parts, ignore_index=True)
ns = sorted(df.n.unique())


def sel(cost, source):
    return df[(df.cost == cost) & (df.source == source)].sort_values("n")


fig, axes = plt.subplots(1, 3, figsize=(IEEE_FULL, 2.2), gridspec_kw=dict(width_ratios=[1.4, 1, 1]))
ax = axes[0]
for cost in ("global", "local"):
    c = COLORS[cost]
    ref, hw, ro = sel(cost, "noiseless"), sel(cost, "hardware"), sel(cost, "hardware_readout_corrected")
    ax.plot(ref.n, ref["var"], color=c, lw=1.1)
    ax.errorbar(hw.n - 0.1, hw["var"], yerr=[hw["var"] - hw.var_lo, hw.var_hi - hw["var"]], fmt="o",
                color=c, ms=3.2, lw=0.7, capsize=1.5)
    ax.plot(ro.n + 0.1, ro["var"], "o", mfc="white", color=c, ms=3.2, mew=0.8)
    ax.plot(hw.n, hw.shot_floor, color=c, ls=":", lw=0.9)
ax.axvline(7, color="0.75", lw=0.5)
ax.set_yscale("log")
ax.set_xticks(ns)
ax.set_xlabel("qubits $n$  ($L=\\lceil\\log_2 n\\rceil$)")
ax.set_ylabel("$\\mathrm{Var}[\\partial_1 C]$")
ax.set_title(f"(a) {', '.join(sorted(backends))}")
ax.legend(handles=[Line2D([], [], color=COLORS["global"], lw=1.4, label="global $C_G$"),
                   Line2D([], [], color=COLORS["local"], lw=1.4, label="local $C_L$"),
                   Line2D([], [], color="k", lw=1.1, label="noiseless, same draws"),
                   Line2D([], [], color="k", marker="o", ls="", ms=3.2, label="hardware"),
                   Line2D([], [], color="k", marker="o", mfc="white", ls="", ms=3.2, label="readout-corrected"),
                   Line2D([], [], color="k", ls=":", lw=0.9, label="shot-noise floor")],
          fontsize=5.0, loc="lower left", ncol=1, frameon=True, facecolor="white", edgecolor="none",
          framealpha=0.9)

ax = axes[1]
for source, style in (("noiseless", dict(color="k", lw=1.1, marker="")),
                      ("hardware", dict(color="k", ls="", marker="o", ms=3.2))):
    g, l_ = sel("global", source).set_index("n")["var"], sel("local", source).set_index("n")["var"]
    ax.plot(g.index, (l_ / g).values, **style, label=source)
ax.set_yscale("log")
ax.set_xticks(ns)
ax.set_xlabel("qubits $n$")
ax.set_ylabel("$\\mathrm{Var}[\\partial_1 C_L]\\,/\\,\\mathrm{Var}[\\partial_1 C_G]$")
ax.set_title("(b) local advantage")
ax.legend(fontsize=5.8, loc="upper left")

ax = axes[2]
for cost in ("global", "local"):
    hw = sel(cost, "hardware")
    ref = sel(cost, "noiseless").set_index("n")["var"]
    ax.errorbar(hw.n, hw.ratio_to_noiseless,
                yerr=[(hw["var"] - hw.var_lo) / ref[hw.n].values, (hw.var_hi - hw["var"]) / ref[hw.n].values],
                fmt="o-", color=COLORS[cost], ms=3.2, lw=1, capsize=1.5, mfc="white")
ax.axhline(1, color="0.5", lw=0.6, ls="--")
ax.set_xticks(ns)
ax.set_xlabel("qubits $n$")
ax.set_ylabel("hardware / noiseless")
ax.set_title("(c) variance retained")
fig.tight_layout(w_pad=0.6)
name = "hardware_dryrun" if dry else "hardware"
save(fig, name, 3)
print(f"saved week3/figures/{name}")
