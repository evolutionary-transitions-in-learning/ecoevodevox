#!/usr/bin/env python3
"""Plot heatmaps and line plots of habituation sweep results.

Creates a multi-panel figure with:
1. Heatmap of average generations to converge
2. Heatmap of convergence rate (%)
3. Heatmap of final mean fitness
4. Line plot of generations vs accuracy for each clump scale

Usage:
    python scripts/plot_sweep_heatmaps.py results/sweep_results_*.json
    python scripts/plot_sweep_heatmaps.py results/sweep_results_*.json --save fig.png
"""

import argparse
import json
import numpy as np
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import Normalize


def load_results(filepath: str) -> list[dict]:
    with open(filepath) as f:
        return json.load(f)


def aggregate_results(results: list[dict]) -> dict:
    """Group results by condition and compute averages."""
    conditions = defaultdict(list)
    for r in results:
        key = (r["clump_scale"], r["sensory_accuracy"])
        conditions[key].append(r)

    scales = sorted(set(r["clump_scale"] for r in results))
    accuracies = sorted(set(r["sensory_accuracy"] for r in results))

    avg_generations = np.zeros((len(scales), len(accuracies)))
    convergence_rate = np.zeros((len(scales), len(accuracies)))
    avg_fitness = np.zeros((len(scales), len(accuracies)))
    std_generations = np.zeros((len(scales), len(accuracies)))

    for i, scale in enumerate(scales):
        for j, acc in enumerate(accuracies):
            runs = conditions[(scale, acc)]
            gens = [r["generations"] for r in runs]
            avg_generations[i, j] = np.mean(gens)
            std_generations[i, j] = np.std(gens)
            convergence_rate[i, j] = np.mean([r["converged"] for r in runs]) * 100
            avg_fitness[i, j] = np.mean([r["final_mean_fitness"] for r in runs])

    return {
        "scales": scales,
        "accuracies": accuracies,
        "avg_generations": avg_generations,
        "std_generations": std_generations,
        "convergence_rate": convergence_rate,
        "avg_fitness": avg_fitness,
    }


def plot_heatmaps(data: dict, save_path: str | None = None):
    """Create multi-panel heatmap figure."""
    scales = data["scales"]
    accuracies = data["accuracies"]
    scale_labels = [str(s) for s in scales]
    acc_labels = [f"{a:.0%}" for a in accuracies]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # --- Panel 1: Generations to converge ---
    ax = axes[0]
    im = ax.imshow(
        data["avg_generations"],
        cmap="YlOrRd",
        aspect="auto",
        origin="lower",
    )
    ax.set_xticks(range(len(accuracies)))
    ax.set_xticklabels(acc_labels, rotation=45)
    ax.set_yticks(range(len(scales)))
    ax.set_yticklabels(scale_labels)
    ax.set_xlabel("Sensory Accuracy")
    ax.set_ylabel("Clump Scale")
    ax.set_title("Avg Generations to Evolve\nCluster-Tracking")
    fig.colorbar(im, ax=ax, shrink=0.8)

    # Annotate cells
    for i in range(len(scales)):
        for j in range(len(accuracies)):
            val = data["avg_generations"][i, j]
            color = "white" if val > 1000 else "black"
            ax.text(j, i, f"{val:.0f}", ha="center", va="center",
                    fontsize=8, color=color, fontweight="bold")

    # --- Panel 2: Convergence rate ---
    ax = axes[1]
    im = ax.imshow(
        data["convergence_rate"],
        cmap="RdYlGn",
        aspect="auto",
        origin="lower",
        vmin=0,
        vmax=100,
    )
    ax.set_xticks(range(len(accuracies)))
    ax.set_xticklabels(acc_labels, rotation=45)
    ax.set_yticks(range(len(scales)))
    ax.set_yticklabels(scale_labels)
    ax.set_xlabel("Sensory Accuracy")
    ax.set_ylabel("Clump Scale")
    ax.set_title("Convergence Rate (%)")
    fig.colorbar(im, ax=ax, shrink=0.8)

    for i in range(len(scales)):
        for j in range(len(accuracies)):
            val = data["convergence_rate"][i, j]
            color = "white" if val < 50 else "black"
            ax.text(j, i, f"{val:.0f}%", ha="center", va="center",
                    fontsize=8, color=color, fontweight="bold")

    # --- Panel 3: Final mean fitness ---
    ax = axes[2]
    im = ax.imshow(
        data["avg_fitness"],
        cmap="viridis",
        aspect="auto",
        origin="lower",
    )
    ax.set_xticks(range(len(accuracies)))
    ax.set_xticklabels(acc_labels, rotation=45)
    ax.set_yticks(range(len(scales)))
    ax.set_yticklabels(scale_labels)
    ax.set_xlabel("Sensory Accuracy")
    ax.set_ylabel("Clump Scale")
    ax.set_title("Final Mean Fitness\n(optimal = 500)")
    fig.colorbar(im, ax=ax, shrink=0.8)

    for i in range(len(scales)):
        for j in range(len(accuracies)):
            val = data["avg_fitness"][i, j]
            color = "white" if val < 200 else "black"
            ax.text(j, i, f"{val:.0f}", ha="center", va="center",
                    fontsize=8, color=color, fontweight="bold")

    fig.suptitle(
        "Habituation/Sensitization Evolution Sweep\n"
        "(cf. Todd & Miller 1990)",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved heatmaps to {save_path}")
    else:
        plt.show()


def plot_line_charts(data: dict, save_path: str | None = None):
    """Create line plots showing generations vs accuracy for each clump scale."""
    scales = data["scales"]
    accuracies = data["accuracies"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Color palette for clump scales
    colors = plt.cm.plasma(np.linspace(0.1, 0.9, len(scales)))

    # --- Panel 1: Generations vs accuracy (U-shaped curves) ---
    ax = axes[0]
    for i, scale in enumerate(scales):
        gens = data["avg_generations"][i, :]
        stds = data["std_generations"][i, :]
        ax.plot(accuracies, gens, "o-", color=colors[i], label=f"scale={scale}",
                linewidth=2, markersize=5)
        ax.fill_between(accuracies, gens - stds, gens + stds,
                        alpha=0.1, color=colors[i])

    ax.set_xlabel("Sensory Accuracy", fontsize=12)
    ax.set_ylabel("Generations to Evolve Cluster-Tracking", fontsize=12)
    ax.set_title("Evolution Time vs Sensory Accuracy\n(paper predicts U-shaped curves)")
    ax.legend(fontsize=9, loc="upper left")
    ax.set_ylim(0, 2100)
    ax.axhline(y=2000, color="gray", linestyle="--", alpha=0.5, label="Max generations")
    ax.grid(alpha=0.3)

    # --- Panel 2: Generations vs clump scale ---
    ax = axes[1]
    acc_colors = plt.cm.cool(np.linspace(0.1, 0.9, len(accuracies)))
    for j, acc in enumerate(accuracies):
        gens = data["avg_generations"][:, j]
        ax.plot(scales, gens, "s-", color=acc_colors[j], label=f"acc={acc:.0%}",
                linewidth=2, markersize=5)

    ax.set_xlabel("Clump Scale", fontsize=12)
    ax.set_ylabel("Generations to Evolve Cluster-Tracking", fontsize=12)
    ax.set_title("Evolution Time vs Clump Scale\n(paper predicts decline with larger clumps)")
    ax.legend(fontsize=9, loc="upper right")
    ax.set_ylim(0, 2100)
    ax.set_xscale("log")
    ax.set_xticks(scales)
    ax.set_xticklabels([str(s) for s in scales])
    ax.axhline(y=2000, color="gray", linestyle="--", alpha=0.5)
    ax.grid(alpha=0.3)

    fig.suptitle(
        "Cluster-Tracking Evolution: Key Relationships",
        fontsize=14,
        fontweight="bold",
    )

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved line charts to {save_path}")
    else:
        plt.show()


def main():
    parser = argparse.ArgumentParser(description="Plot heatmaps of sweep results")
    parser.add_argument("results_file", type=str, help="Path to sweep results JSON")
    parser.add_argument("--save", type=str, default=None, help="Save plot to file")
    parser.add_argument(
        "--style",
        choices=["heatmaps", "lines", "both"],
        default="both",
        help="Which plots to generate",
    )
    args = parser.parse_args()

    results = load_results(args.results_file)
    data = aggregate_results(results)

    if args.style == "heatmaps":
        plot_heatmaps(data, args.save)
    elif args.style == "lines":
        plot_line_charts(data, args.save)
    else:
        base = Path(args.save).stem if args.save else "sweep"
        ext = Path(args.save).suffix if args.save else ".png"
        parent = Path(args.save).parent if args.save else Path("results")
        plot_heatmaps(data, str(parent / f"{base}_heatmaps{ext}"))
        plot_line_charts(data, str(parent / f"{base}_lines{ext}"))


if __name__ == "__main__":
    main()
