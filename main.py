"""
Entry point: builds a VRP instance with 100+ locations, solves it with a
DEAP genetic algorithm, and produces convergence + route visualizations.

Usage:
    python main.py
"""

import sys
import os
import time
import json

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from vrp_solver import VRPProblem, run_ga
from visualize import plot_routes, plot_convergence


def main():
    os.makedirs("outputs", exist_ok=True)

    print("=" * 60)
    print("Vehicle Routing Problem — Genetic Algorithm Optimizer")
    print("=" * 60)

    num_locations = 105
    vehicle_capacity = 50

    problem = VRPProblem(num_locations=num_locations,
                          vehicle_capacity=vehicle_capacity,
                          seed=42)

    print(f"\nProblem size: {num_locations} delivery locations + 1 depot")
    print(f"Vehicle capacity: {vehicle_capacity} units")
    print("Running GA (population=150, generations=300)...\n")

    t0 = time.time()
    result = run_ga(
        problem,
        population_size=150,
        num_generations=300,
        cxpb=0.8,
        mutpb=0.2,
        convergence_patience=40,
        seed=42,
        verbose=True,
    )
    total_time = time.time() - t0

    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)
    print(f"Best total distance : {result['best_fitness']:.2f}")
    print(f"Vehicles used        : {result['num_vehicles_used']}")
    print(f"Convergence generation ≈ {result['convergence_gen']}")
    print(f"Total runtime         : {total_time:.2f} seconds")
    print(f"Sub-60s target met    : {'YES' if total_time < 60 else 'NO'}")

    # Save visualizations
    route_path = plot_routes(problem, result["best_routes"],
                              save_path="outputs/optimized_routes.png")
    conv_path = plot_convergence(result["logbook"],
                                  convergence_gen=result["convergence_gen"],
                                  save_path="outputs/convergence_curve.png")

    print(f"\nSaved route map      -> {route_path}")
    print(f"Saved convergence plot -> {conv_path}")

    # Save a JSON summary of the run
    summary = {
        "num_locations": num_locations,
        "vehicle_capacity": vehicle_capacity,
        "best_total_distance": result["best_fitness"],
        "num_vehicles_used": result["num_vehicles_used"],
        "convergence_generation": result["convergence_gen"],
        "total_generations": 300,
        "runtime_seconds": round(total_time, 2),
    }
    with open("outputs/run_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("Saved run summary     -> outputs/run_summary.json")


if __name__ == "__main__":
    main()
