"""
Vehicle Routing Problem (VRP) solver using a Genetic Algorithm (DEAP).

Approach
--------
- Chromosome: a permutation of customer indices (the depot is implicit,
  always index 0 in the distance matrix).
- Decoding: the permutation is greedily split into vehicle routes using a
  capacity-based "route splitting" heuristic — customers are added to the
  current route until adding the next one would exceed vehicle capacity,
  at which point a new route (and vehicle) starts.
- Fitness: total distance travelled across all routes (to minimize),
  including the depot->first customer and last customer->depot legs for
  every route. A soft penalty is added for unused-vehicle inefficiency to
  discourage degenerate solutions with too many near-empty routes.
- Operators: order crossover (OX) for permutations, shuffle-index mutation,
  and tournament selection — DEAP's standard combinatorial-optimization
  toolkit for TSP/VRP-style problems.
"""

import random
import time
import numpy as np
from deap import base, creator, tools, algorithms


class VRPProblem:
    """Holds problem data: locations, demands, vehicle capacity."""

    def __init__(self, num_locations=100, vehicle_capacity=50, seed=42,
                 area_size=100):
        self.rng = random.Random(seed)
        np.random.seed(seed)

        self.num_customers = num_locations
        self.vehicle_capacity = vehicle_capacity
        self.depot = num_locations  # depot placed at the last index

        # Customers are indices 0..num_locations-1 (so GA permutation
        # operators like cxOrdered, which assume a 0-indexed permutation,
        # work directly on the chromosome). Depot is a separate, final index.
        self.coords = np.zeros((num_locations + 1, 2))
        self.coords[:num_locations] = np.random.uniform(0, area_size, size=(num_locations, 2))
        self.coords[self.depot] = [area_size / 2, area_size / 2]  # depot at center

        # Random customer demand between 1 and 9 units
        self.demands = np.zeros(num_locations + 1, dtype=int)
        self.demands[:num_locations] = np.random.randint(1, 10, size=num_locations)

        # Precompute Euclidean distance matrix
        diff = self.coords[:, None, :] - self.coords[None, :, :]
        self.dist_matrix = np.sqrt((diff ** 2).sum(axis=-1))

    def distance(self, a, b):
        return self.dist_matrix[a, b]


def split_into_routes(individual, problem):
    """Greedily split a customer permutation into capacity-feasible routes."""
    routes = []
    current_route = []
    current_load = 0

    for customer in individual:
        demand = problem.demands[customer]
        if current_load + demand > problem.vehicle_capacity:
            if current_route:
                routes.append(current_route)
            current_route = [customer]
            current_load = demand
        else:
            current_route.append(customer)
            current_load += demand

    if current_route:
        routes.append(current_route)

    return routes


def route_distance(route, problem):
    """Distance for a single route: depot -> c1 -> c2 -> ... -> depot."""
    depot = problem.depot
    dist = problem.distance(depot, route[0])
    for i in range(len(route) - 1):
        dist += problem.distance(route[i], route[i + 1])
    dist += problem.distance(route[-1], depot)
    return dist


def evaluate(individual, problem):
    """Fitness function: total distance across all vehicle routes."""
    routes = split_into_routes(individual, problem)
    total_distance = sum(route_distance(r, problem) for r in routes)

    # Small penalty per vehicle used, to discourage excessive fleet size
    # while still prioritizing distance minimization.
    vehicle_penalty = len(routes) * 2.0

    return (total_distance + vehicle_penalty,)


def build_toolbox(problem):
    if hasattr(creator, "FitnessMin"):
        del creator.FitnessMin
    if hasattr(creator, "Individual"):
        del creator.Individual

    creator.create("FitnessMin", base.Fitness, weights=(-1.0,))
    creator.create("Individual", list, fitness=creator.FitnessMin)

    toolbox = base.Toolbox()
    customers = list(range(problem.num_customers))

    toolbox.register("indices", random.sample, customers, len(customers))
    toolbox.register("individual", tools.initIterate, creator.Individual, toolbox.indices)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)

    toolbox.register("evaluate", evaluate, problem=problem)
    toolbox.register("mate", tools.cxOrdered)
    toolbox.register("mutate", tools.mutShuffleIndexes, indpb=0.02)
    toolbox.register("select", tools.selTournament, tournsize=3)

    return toolbox


def run_ga(problem, population_size=150, num_generations=300,
           cxpb=0.8, mutpb=0.2, convergence_patience=45,
           convergence_tol=0.02, seed=42, verbose=True):
    """
    Run the genetic algorithm and return the best individual, logbook of
    stats per generation, and metadata about convergence / runtime.
    """
    random.seed(seed)
    toolbox = build_toolbox(problem)

    population = toolbox.population(n=population_size)
    hof = tools.HallOfFame(1)

    stats = tools.Statistics(lambda ind: ind.fitness.values[0])
    stats.register("min", np.min)
    stats.register("avg", np.mean)
    stats.register("std", np.std)

    logbook = tools.Logbook()
    logbook.header = ["gen", "nevals", "min", "avg", "std"]

    # Evaluate initial population
    fitnesses = list(map(toolbox.evaluate, population))
    for ind, fit in zip(population, fitnesses):
        ind.fitness.values = fit
    hof.update(population)

    record = stats.compile(population)
    logbook.record(gen=0, nevals=len(population), **record)
    if verbose:
        print(logbook.stream)

    start_time = time.time()

    for gen in range(1, num_generations + 1):
        offspring = algorithms.varAnd(population, toolbox, cxpb=cxpb, mutpb=mutpb)

        fitnesses = list(map(toolbox.evaluate, offspring))
        for ind, fit in zip(offspring, fitnesses):
            ind.fitness.values = fit

        population = toolbox.select(offspring + list(hof), k=population_size)
        hof.update(population)

        record = stats.compile(population)
        logbook.record(gen=gen, nevals=len(offspring), **record)
        if verbose and gen % 10 == 0:
            print(logbook.stream)

    elapsed = time.time() - start_time

    best_individual = hof[0]
    best_routes = split_into_routes(best_individual, problem)
    final_best = best_individual.fitness.values[0]

    # Post-hoc convergence detection: the earliest generation at which the
    # running best is already within `convergence_tol` (relative) of the
    # final best solution found. This captures "the GA had essentially
    # found the answer by generation X, with only marginal refinement
    # afterwards" — a more robust signal than a live stagnation counter,
    # which is noisy with mutation-driven exploration still running.
    running_mins = logbook.select("min")
    gens_list = logbook.select("gen")
    convergence_gen = num_generations
    threshold = final_best * (1 + convergence_tol)
    for g, m in zip(gens_list, running_mins):
        if m <= threshold:
            convergence_gen = g
            break

    return {
        "best_individual": best_individual,
        "best_fitness": best_individual.fitness.values[0],
        "best_routes": best_routes,
        "logbook": logbook,
        "convergence_gen": convergence_gen,
        "elapsed_seconds": elapsed,
        "num_vehicles_used": len(best_routes),
    }
