"""Small matplotlib figures; the plotted quantities are labeled explicitly."""

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.ticker import FuncFormatter, MaxNLocator


def plot_sweep(rows):
    rows = [row for row in rows if row["status"] == "ok"]
    if not rows:
        raise ValueError("No successful measurements to plot")
    labels = [row["label"] for row in rows]
    fig, axes = plt.subplots(1, 3, figsize=(15, max(4, len(rows) * 0.38)), layout="constrained")
    for ax, key, title, color in zip(
        axes,
        ("wall_ms", "tokens_per_second", "peak_allocated_mib"),
        ("Training update (ms, lower is faster)", "Tokens / second (higher is faster)",
         "Peak allocated VRAM (MiB)"),
        ("#2864a6", "#168477", "#b16b29"),
    ):
        values = [row[key] for row in rows]
        if all(value is None for value in values):
            ax.text(0.5, 0.5, "CUDA memory counters unavailable on CPU", ha="center",
                    va="center", wrap=True, transform=ax.transAxes)
        else:
            error = [row["wall_mad_ms"] for row in rows] if key == "wall_ms" else None
            ax.barh(labels, values, color=color, xerr=error)
            ax.invert_yaxis()
            ax.grid(axis="x", alpha=0.2)
            ax.xaxis.set_major_locator(MaxNLocator(5))
            if key == "tokens_per_second":
                ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value / 1000:g}k"))
        ax.set_title(title, fontsize=11)
    fig.suptitle("Training comparisons: latency, throughput, and live GPU memory. Error bars: MAD.")
    return fig


def model_diagram():
    fig, ax = plt.subplots(figsize=(12, 4), layout="constrained")
    ax.set(xlim=(0, 12), ylim=(0, 4))
    ax.axis("off")
    labels = ["Token IDs\n[B, T]", "Token + position\nembeddings\n[B, T, C]",
              "2 Transformer\nblocks\n[B, T, C]", "Norm + vocabulary\nprojection\n[B, T, V]"]
    for index, label in enumerate(labels):
        x = index * 3 + 0.1
        box = FancyBboxPatch((x, 1.6), 2.5, 1.4, boxstyle="round,pad=0.08",
                             facecolor="#e7f1fa", edgecolor="#2864a6", linewidth=1.5)
        ax.add_patch(box)
        ax.text(x + 1.25, 2.3, label, ha="center", va="center", fontsize=11)
        if index < 3:
            ax.add_patch(FancyArrowPatch((x + 2.6, 2.3), (x + 2.9, 2.3),
                                        arrowstyle="-|>", mutation_scale=15, color="#2864a6"))
    ax.text(6, 0.8, "Inside each block: x + Attention(LayerNorm(x)); then x + MLP(LayerNorm(x))",
            ha="center", fontsize=11)
    ax.text(6, 0.2, "B: batch   T: sequence length   C: width   V: vocabulary", ha="center")
    ax.set_title("A tiny language model uses the same building blocks as a large one", fontsize=14)
    return fig


def memory_diagram(parameter_count):
    fig, ax = plt.subplots(figsize=(9, 3), layout="constrained")
    left = 0
    mib = parameter_count * 4 / 1024**2
    for label, amount, color in [("FP32 weights", mib, "#2864a6"),
                                  ("FP32 gradients", mib, "#168477"),
                                  ("Adam first moment", mib, "#b16b29"),
                                  ("Adam second moment", mib, "#8756a6")]:
        ax.barh(["Persistent tensors"], [amount], left=left, color=color, label=label)
        left += amount
    ax.set_xlabel("MiB = bytes / 1024²")
    ax.set_title("16 bytes per parameter for this FP32 + AdamW setup, once gradients/state exist\n"
                 "+ activations + temporary buffers + CUDA context (not shown)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=2)
    return fig
