#!/usr/bin/env python3
"""Plot 3D surface of evolution time vs clump_scale vs sensory_accuracy.

Replicates Figure 1 from Todd & Miller (1990):
"Exploring Adaptive Agency III: Simulating the Evolution of Habituation
and Sensitization"

Usage:
    python scripts/plot_sweep_surface.py results/sweep_results_*.json
    python scripts/plot_sweep_surface.py results/sweep_results_*.json --save fig.png
"""

import argparse
import json
import numpy as np
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from matplotlib import cm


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

    for i, scale in enumerate(scales):
        for j, acc in enumerate(accuracies):
            runs = conditions[(scale, acc)]
            avg_generations[i, j] = np.mean([r["generations"] for r in runs])
            convergence_rate[i, j] = np.mean([r["converged"] for r in runs])
            avg_fitness[i, j] = np.mean([r["final_mean_fitness"] for r in runs])

    return {
        "scales": scales,
        "accuracies": accuracies,
        "avg_generations": avg_generations,
        "convergence_rate": convergence_rate,
        "avg_fitness": avg_fitness,
    }


def plot_surface(data: dict, save_path: str | None = None):
    """Create 3D surface plot matching paper Figure 1."""
    scales = data["scales"]
    accuracies = data["accuracies"]
    Z = data["avg_generations"]

    # Create meshgrid for surface
    X, Y = np.meshgrid(accuracies, scales)

    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection="3d")

    # Surface plot
    surf = ax.plot_surface(
        X, Y, Z,
        cmap=cm.viridis,
        edgecolor="k",
        linewidth=0.3,
        alpha=0.85,
    )

    ax.set_xlabel("Sensory Accuracy", fontsize=12, labelpad=10)
    ax.set_ylabel("Clump Scale", fontsize=12, labelpad=10)
    ax.set_zlabel("Generations to Evolve\nCluster-Tracking", fontsize=11, labelpad=10)
    ax.set_title(
        "Evolution of Cluster-Tracking\n(cf. Todd & Miller 1990, Figure 1)",
        fontsize=14,
        pad=20,
    )

    # Match paper orientation: accuracy 50-100% left-right, scale 1-80 front-back
    ax.set_xlim(0.50, 1.00)
    ax.set_zlim(0, 2000)
    ax.view_init(elev=25, azim=-135)

    fig.colorbar(surf, ax=ax, shrink=0.5, label="Generations")

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved to {save_path}")
    else:
        plt.show()


def plot_wireframe(data: dict, save_path: str | None = None):
    """Create wireframe version with data points marked."""
    scales = data["scales"]
    accuracies = data["accuracies"]
    Z = data["avg_generations"]

    X, Y = np.meshgrid(accuracies, scales)

    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection="3d")

    # Wireframe
    ax.plot_wireframe(X, Y, Z, color="steelblue", linewidth=0.8, alpha=0.7)

    # Scatter actual data points
    ax.scatter(
        X.ravel(), Y.ravel(), Z.ravel(),
        c=Z.ravel(), cmap=cm.viridis, s=30, edgecolor="k", linewidth=0.5, zorder=5,
    )

    ax.set_xlabel("Sensory Accuracy", fontsize=12, labelpad=10)
    ax.set_ylabel("Clump Scale", fontsize=12, labelpad=10)
    ax.set_zlabel("Generations", fontsize=11, labelpad=10)
    ax.set_title("Generations to Evolve Cluster-Tracking (Wireframe)", fontsize=14, pad=20)

    ax.set_xlim(0.50, 1.00)
    ax.set_zlim(0, 2000)
    ax.view_init(elev=25, azim=-135)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved to {save_path}")
    else:
        plt.show()


def main():
    parser = argparse.ArgumentParser(description="Plot 3D surface of sweep results")
    parser.add_argument("results_file", type=str, help="Path to sweep results JSON")
    parser.add_argument("--save", type=str, default=None, help="Save plot to file")
    parser.add_argument(
        "--style",
        choices=["surface", "wireframe", "both"],
        default="surface",
        help="Plot style",
    )
    args = parser.parse_args()

    results = load_results(args.results_file)
    data = aggregate_results(results)

    if args.style == "surface":
        plot_surface(data, args.save)
    elif args.style == "wireframe":
        plot_wireframe(data, args.save)
    else:
        # Save both
        base = Path(args.save).stem if args.save else "sweep"
        ext = Path(args.save).suffix if args.save else ".png"
        parent = Path(args.save).parent if args.save else Path("results")
        plot_surface(data, str(parent / f"{base}_surface{ext}"))
        plot_wireframe(data, str(parent / f"{base}_wireframe{ext}"))


if __name__ == "__main__":
    main()
