"""Visualization utilities: optimized route map + GA convergence curve."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import numpy as np


def plot_routes(problem, routes, save_path="outputs/optimized_routes.png"):
    fig, ax = plt.subplots(figsize=(10, 10))

    colors = cm.get_cmap("tab20", max(len(routes), 1))

    depot = problem.depot
    for idx, route in enumerate(routes):
        full_path = [depot] + route + [depot]
        xs = [problem.coords[c][0] for c in full_path]
        ys = [problem.coords[c][1] for c in full_path]
        ax.plot(xs, ys, "-o", color=colors(idx), linewidth=1.5, markersize=5,
                label=f"Vehicle {idx + 1} ({len(route)} stops)")

    # Depot marker
    ax.scatter(*problem.coords[depot], c="black", marker="s", s=180,
               zorder=5, label="Depot")

    ax.set_title(f"Optimized VRP Routes — {problem.num_customers} locations, "
                 f"{len(routes)} vehicles", fontsize=14, fontweight="bold")
    ax.set_xlabel("X coordinate")
    ax.set_ylabel("Y coordinate")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=8,
              ncol=1, frameon=False)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return save_path


def plot_convergence(logbook, convergence_gen=None,
                      save_path="outputs/convergence_curve.png"):
    gens = logbook.select("gen")
    mins = logbook.select("min")
    avgs = logbook.select("avg")

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(gens, mins, label="Best fitness (min distance)", color="#1f77b4", linewidth=2)
    ax.plot(gens, avgs, label="Population average", color="#ff7f0e",
            linewidth=1.2, alpha=0.7, linestyle="--")

    if convergence_gen is not None:
        ax.axvline(convergence_gen, color="green", linestyle=":", linewidth=1.5,
                   label=f"Convergence ≈ gen {convergence_gen}")

    ax.set_title("Genetic Algorithm Convergence", fontsize=14, fontweight="bold")
    ax.set_xlabel("Generation")
    ax.set_ylabel("Total Route Distance (fitness)")
    ax.legend(loc="upper right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return save_path
