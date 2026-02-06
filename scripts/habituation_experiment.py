#!/usr/bin/env python3
"""Run habituation/sensitization evolution experiments.

Based on Todd & Miller (1990) "Exploring Adaptive Agency III:
Simulating the Evolution of Habituation and Sensitization"

Usage:
    # Single run with default config
    python scripts/habituation_experiment.py configs/habituation.yml

    # Run parameter sweep (replicates paper Figure 1)
    python scripts/habituation_experiment.py configs/habituation.yml --sweep

    # Custom parameters
    python scripts/habituation_experiment.py configs/habituation.yml \
        --clump-scale 20 --sensory-accuracy 0.75 --seed 42
"""

import argparse
import yaml
import json
from pathlib import Path
from datetime import datetime
import jax.random as jr

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.simulation.sequential_simulator import (
    SequentialSimulator,
    SequentialSimulatorConfig
)
from src.eco.sequential import SequentialWorldConfig
from src.evo.fitness_proportionate import FitnessProportionateConfig


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def run_single_experiment(
    world_cfg: SequentialWorldConfig,
    evolution_cfg: FitnessProportionateConfig,
    sim_cfg: SequentialSimulatorConfig,
    seed: int = 0,
    verbose: bool = True
) -> dict:
    """Run a single evolution experiment.

    Returns:
        Dictionary with results including generations to converge
    """
    # Create simulator
    simulator = SequentialSimulator(world_cfg, evolution_cfg, sim_cfg)

    # Run evolution
    key = jr.key(seed)
    population, generations, history = simulator.run_evolution(key=key, verbose=verbose)

    # Get best agent
    key_eval = jr.key(seed + 1000)
    best_params, best_fitness = simulator.get_best_agent(population, key=key_eval)

    # Compute final stats
    final_stats = history[-1] if history else {}

    return {
        "generations": generations,
        "converged": generations < sim_cfg.max_generations,
        "final_mean_fitness": float(final_stats.get("mean_fitness", 0)),
        "final_max_fitness": float(final_stats.get("max_fitness", 0)),
        "best_fitness": float(best_fitness),
        "optimal_fitness": float(simulator.optimal_fitness),
        "history": history,
    }


def run_sweep(config: dict, output_dir: Path, verbose: bool = True):
    """Run parameter sweep over clump_scale and sensory_accuracy.

    This replicates the experiment grid from the paper.
    """
    sweep_cfg = config.get("sweep", {})
    clump_scales = sweep_cfg.get("clump_scale", [1, 5, 10, 20, 40, 80])
    accuracies = sweep_cfg.get("sensory_accuracy", [0.55, 0.60, 0.70, 0.75, 0.80, 0.90, 0.95])
    repetitions = sweep_cfg.get("repetitions", 5)
    base_seed = config.get("seed", 0)

    results = []
    total_runs = len(clump_scales) * len(accuracies) * repetitions
    run_idx = 0

    print(f"Running sweep: {len(clump_scales)} clump_scales x {len(accuracies)} accuracies x {repetitions} reps = {total_runs} runs")

    for clump_scale in clump_scales:
        for accuracy in accuracies:
            condition_results = []

            # Create one simulator per condition to reuse JIT cache across repetitions
            world_cfg = SequentialWorldConfig(
                lifespan=config["world"].get("lifespan", 1000),
                clump_scale=clump_scale,
                food_ratio=config["world"].get("food_ratio", 0.5),
                sensory_accuracy=accuracy,
                food_fitness=config["world"].get("food_fitness", 1.0),
                poison_fitness=config["world"].get("poison_fitness", -1.0),
            )
            evolution_cfg = FitnessProportionateConfig(**config.get("evolution", {}))
            sim_cfg = SequentialSimulatorConfig(**config.get("simulation", {}))
            simulator = SequentialSimulator(world_cfg, evolution_cfg, sim_cfg)

            for rep in range(repetitions):
                run_idx += 1
                seed = base_seed + run_idx

                if verbose:
                    print(f"\n[{run_idx}/{total_runs}] clump_scale={clump_scale}, accuracy={accuracy}, rep={rep+1}")

                # Run experiment using shared simulator
                key = jr.key(seed)
                population, generations, history = simulator.run_evolution(key=key, verbose=False)

                key_eval = jr.key(seed + 10000)
                best_params, best_fitness = simulator.get_best_agent(population, key=key_eval)
                final_stats = history[-1] if history else {}

                result = {
                    "generations": generations,
                    "converged": generations < sim_cfg.max_generations,
                    "final_mean_fitness": float(final_stats.get("mean_fitness", 0)),
                    "final_max_fitness": float(final_stats.get("max_fitness", 0)),
                    "best_fitness": float(best_fitness),
                    "optimal_fitness": float(simulator.optimal_fitness),
                    "clump_scale": clump_scale,
                    "sensory_accuracy": accuracy,
                    "repetition": rep,
                    "seed": seed,
                }

                condition_results.append(result)

                if verbose:
                    status = "CONVERGED" if result["converged"] else "NOT CONVERGED"
                    print(f"  -> {status} at gen {result['generations']}, fitness={result['final_mean_fitness']:.2f}")

            # Compute condition average
            avg_generations = sum(r["generations"] for r in condition_results) / len(condition_results)
            converge_rate = sum(1 for r in condition_results if r["converged"]) / len(condition_results)

            results.extend(condition_results)

            print(f"  Condition avg: {avg_generations:.1f} generations, {converge_rate*100:.0f}% converged")

    # Save results
    output_file = output_dir / f"sweep_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(output_file, 'w') as f:
        # Convert history to serializable format (remove jax arrays)
        serializable_results = []
        for r in results:
            r_copy = {k: v for k, v in r.items() if k != "history"}
            r_copy["history_length"] = len(r.get("history", []))
            serializable_results.append(r_copy)
        json.dump(serializable_results, f, indent=2)

    print(f"\nResults saved to {output_file}")
    return results


def main():
    parser = argparse.ArgumentParser(description="Run habituation evolution experiments")
    parser.add_argument("config", type=str, help="Path to config YAML file")
    parser.add_argument("--sweep", action="store_true", help="Run parameter sweep")
    parser.add_argument("--clump-scale", type=int, help="Override clump scale")
    parser.add_argument("--sensory-accuracy", type=float, help="Override sensory accuracy")
    parser.add_argument("--seed", type=int, help="Override random seed")
    parser.add_argument("--output-dir", type=str, default="results", help="Output directory for sweep results")
    parser.add_argument("--quiet", action="store_true", help="Reduce output verbosity")

    args = parser.parse_args()

    # Load config
    config = load_config(args.config)

    # Apply overrides
    if args.seed is not None:
        config["seed"] = args.seed
    if args.clump_scale is not None:
        config["world"]["clump_scale"] = args.clump_scale
    if args.sensory_accuracy is not None:
        config["world"]["sensory_accuracy"] = args.sensory_accuracy

    verbose = not args.quiet

    if args.sweep:
        # Run parameter sweep
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        run_sweep(config, output_dir, verbose=verbose)
    else:
        # Single run
        world_cfg = SequentialWorldConfig(**config.get("world", {}))
        evolution_cfg = FitnessProportionateConfig(**config.get("evolution", {}))
        sim_cfg = SequentialSimulatorConfig(**config.get("simulation", {}))
        seed = config.get("seed", 0)

        print(f"Running single experiment:")
        print(f"  clump_scale={world_cfg.clump_scale}")
        print(f"  sensory_accuracy={world_cfg.sensory_accuracy}")
        print(f"  seed={seed}")
        print()

        result = run_single_experiment(
            world_cfg, evolution_cfg, sim_cfg,
            seed=seed, verbose=verbose
        )

        print(f"\n{'='*50}")
        print(f"RESULT: {'CONVERGED' if result['converged'] else 'DID NOT CONVERGE'}")
        print(f"  Generations: {result['generations']}")
        print(f"  Final mean fitness: {result['final_mean_fitness']:.2f}")
        print(f"  Best fitness: {result['best_fitness']:.2f}")
        print(f"  Optimal fitness: {result['optimal_fitness']:.2f}")


if __name__ == "__main__":
    main()
