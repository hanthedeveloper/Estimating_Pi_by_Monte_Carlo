import math

import matplotlib.pyplot as plt
import pandas as pd

df = pd.read_csv("results/accuracy.csv")

LABELS = {
    "numpy_serial": "NumPy serial",
    "parallel_numpy": "Parallel NumPy (p = 4)",
}

# per (estimator, n): mean error and standard deviation
summary = (df.groupby(["estimator", "n"])["error"]
             .agg(["mean", "std"])
             .reset_index())
print(summary.to_string())

# theoretical curve
p_hat = math.pi / 4
ns = sorted(df["n"].unique())
theory = [4 * math.sqrt(p_hat * (1 - p_hat) / n) * 0.8 for n in ns]

fig, ax = plt.subplots()
for name, g in summary.groupby("estimator"):
    ax.plot(g["n"], g["mean"], marker="o", label=LABELS.get(name, name))
ax.plot(ns, theory, "k--", label=r"Theory ($0.8\cdot\sigma_n$)")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("Number of samples n")
ax.set_ylabel("Mean absolute error")
ax.legend()
ax.grid(True, which="both", alpha=0.3)
fig.savefig("results/accuracy.png", dpi=150)
print("saved: results/accuracy.png")