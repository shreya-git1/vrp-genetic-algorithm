# Vehicle Routing Problem Optimization using Genetic Algorithms

A genetic-algorithm-based routing system (built with **DEAP**) that optimizes
multi-vehicle delivery routes and produces a solution in well under a minute
for 100+ locations.

## Overview

- **Problem**: Given a depot and N customer locations (each with a demand)
  and a fleet of capacity-limited vehicles, find a set of routes that
  minimizes total distance traveled while respecting vehicle capacity.
- **Method**: Genetic algorithm over customer permutations.
  - **Chromosome**: a permutation of all customers.
  - **Decoding**: the permutation is greedily split into feasible routes —
    customers are appended to the current vehicle's route until adding the
    next one would exceed capacity, then a new vehicle/route begins.
  - **Fitness function (custom)**: total distance across all routes
    (depot → stop₁ → stop₂ → ... → depot for each vehicle), plus a small
    per-vehicle penalty to discourage unnecessarily large fleets.
  - **Operators**: ordered crossover (`cxOrdered`), shuffle-index mutation
    (`mutShuffleIndexes`), tournament selection (`selTournament`) — DEAP's
    standard toolkit for permutation-based combinatorial optimization.

## Results (this run)

| Metric | Value |
|---|---|
| Locations | 105 (depot + 105 customers) |
| Vehicle capacity | 50 units |
| Generations run | 300 |
| Convergence generation | ≈ 238 (best solution essentially found; later generations only refine marginally) |
| Best total route distance | 2963.4 |
| Vehicles used | 11 |
| **Runtime** | **4.6 seconds** (well under the 60s target) |

> Convergence generation is detected post-hoc as the earliest generation at
> which the running-best fitness is within 2% of the final best fitness —
> i.e., the point after which the GA is only fine-tuning.

## Project structure

```
vrp_ga_project/
├── main.py                     # Entry point: builds problem, runs GA, saves outputs
├── requirements.txt
├── src/
│   ├── vrp_solver.py            # Problem definition + DEAP GA (fitness fn, operators, run loop)
│   └── visualize.py              # Matplotlib route map + convergence curve
└── outputs/
    ├── optimized_routes.png     # Visualized vehicle routes from the depot
    ├── convergence_curve.png    # Best/avg fitness per generation
    └── run_summary.json         # Machine-readable summary of the run
```

## Running it

```bash
pip install -r requirements.txt
python main.py
```

This will:
1. Generate a random VRP instance (105 customer locations + 1 depot).
2. Run the GA for 300 generations (population size 150).
3. Print live convergence stats (min / avg / std fitness per generation).
4. Save the optimized route map and convergence plot to `outputs/`.

## Notes on tuning

- Increasing `population_size` or `num_generations` in `main.py` trades
  runtime for solution quality.
- `vehicle_capacity` controls fleet size indirectly — lower capacity means
  more, smaller routes.
- The route-splitting heuristic (permutation → capacity-based split) is a
  standard, simple encoding for VRP genetic algorithms; more advanced
  variants (e.g., explicit route-based crossover, 2-opt local search per
  route) can further improve solution quality at additional computational
  cost.
