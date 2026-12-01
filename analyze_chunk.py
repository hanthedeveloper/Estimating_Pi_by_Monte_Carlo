import matplotlib.pyplot as plt

from analyze_speedup import make_table

CHUNKS = [1_000_000, 100_000, 10_000]
PS = [1, 2, 4, 6, 8, 12]


def main():
    fig, ax = plt.subplots()
    for c in CHUNKS:
        t = make_table(f"results/chunk_{c}.csv", "numpy_serial")
        exp = len(str(c)) - 1          # 1_000_000 -> 6, 100_000 -> 5, 10_000 -> 4
        ax.plot(t["workers"], t["speedup"], marker="o",
                label=f"NumPy, block size $10^{{{exp}}}$")

    t_pu = make_table("results/speedup_pure.csv", "pure_serial")
    ax.plot(t_pu["workers"], t_pu["speedup"], marker="s", linestyle="--",
            color="gray", label="Pure Python")
    ax.plot(PS, PS, "k:", label="Ideal")
    ax.axvline(6, color="gray", linestyle=":", alpha=0.4)
    ax.text(6.1, 0.5, "6 physical cores", fontsize=8, color="gray")
    ax.set_xlabel("Number of workers p")
    ax.set_ylabel("Speedup (relative to serial, same block size)")
    ax.set_xticks(PS)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.savefig("results/speedup_chunk.png", dpi=150)
    print("saved: results/speedup_chunk.png")


if __name__ == "__main__":
    main()