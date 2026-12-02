"""
Langkah 3: Cek visual 40 subjek terpilih (10 detik pertama PPG & ABP)
dan distribusi SBP/DBP (mirip Fig. 2 pada Ali & Atef 2022).
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
FS = 125
COLORS = {"Normotensi": "tab:green", "Hipertensi": "tab:red", "Hipotensi": "tab:blue"}

with open(HERE / "subjects_40.csv") as f:
    subj = list(csv.DictReader(f))

fig, axes = plt.subplots(10, 4, figsize=(20, 26))
for ax, s in zip(axes.flat, subj):
    d = np.loadtxt(HERE / "data" / f"{s['record']}.csv", delimiter=",", skiprows=1)
    n = 10 * FS
    ax.plot(d[:n, 0], d[:n, 2], color=COLORS[s["category"]], lw=0.8)
    ax.set_ylabel("ABP (mmHg)", fontsize=7)
    ax2 = ax.twinx()
    ax2.plot(d[:n, 0], d[:n, 1], color="k", lw=0.6, alpha=0.6)
    ax.set_title(f"{s['record']} | {s['category']} | {float(s['SBP']):.0f}/{float(s['DBP']):.0f} "
                 f"| HR {float(s['HR']):.0f}", fontsize=8)
    ax.tick_params(labelsize=6)
    ax2.tick_params(labelsize=6)
fig.tight_layout()
fig.savefig(HERE / "cek_sinyal_40subjek.png", dpi=80)

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, key in zip(axes, ["SBP", "DBP"]):
    for cat, c in COLORS.items():
        v = [float(s[key]) for s in subj if s["category"] == cat]
        ax.hist(v, bins=np.arange(30, 200, 5), color=c, alpha=0.7, label=f"{cat} (n={len(v)})")
    ax.set_xlabel(f"{key} rata-rata subjek (mmHg)")
    ax.set_ylabel("Jumlah subjek")
    ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(HERE / "distribusi_SBP_DBP.png", dpi=100)
print("Plot tersimpan.")
