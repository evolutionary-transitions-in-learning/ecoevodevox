#!/usr/bin/env python
"""Demo script to run a simulation and produce an animation."""

import os
import sys

# Add project root to path so we can import src
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

os.environ["JAX_PLATFORMS"] = "cpu"

import argparse
import jax
import jax.random as jr
import jax.numpy as jnp
import matplotlib.pyplot as plt
from celluloid import Camera

from src.devo.nn import RAND_CTRNN
from src.devo.sensory import SpatiallyEmbeddedSensoryInterface
from src.devo.motor import BraitenbergMotorInterface
from src.devo import AgentInterface, AgentConfig, Genotype
from src.eco import FoodType, ChemicalType, GridWorld, GridworldConfig
from src.simulation import Simulator, SimulationConfig
from src.simulation.render import render
from src.evo import GeneralizedMutation


def create_agent_interface(body_resolution: int, max_body_size: float, min_body_size: float):
    """Create the agent interface with neural, sensory, and motor models."""

    # Neural model constructor
    # sensory_genes = n_env_channels + n_internal_observations
    # env channels: n_chemicals + 1 (walls)
    # internal observations: energy, age, time_above_threshold, time_below_threshold (4 values)
    n_chemicals = 1
    n_walls = 1
    n_internal = 4
    sensory_genes = n_chemicals + n_walls + n_internal  # 1 + 1 + 4 = 6
    neural_constructor = lambda key: RAND_CTRNN(
        init_neurons=1,
        max_neurons=64,
        sensory_genes=sensory_genes,
        regulatory_genes=4,
        key=key
    )

    # Sensory interface
    sensory_interface = SpatiallyEmbeddedSensoryInterface(
        body_resolution=body_resolution,
        sensor_expression_threshold=0.1,
        border_threshold=0.0,
        sensor_energy_cost=0.1
    )

    # Motor interface
    motor_interface = BraitenbergMotorInterface(
        interface="se",
        max_distance_to_motor=0.5,
        max_wheel_speed=1.0,
        max_neuron_force=0.3,
        motor_expression_threshold=0.1
    )

    # Agent configuration
    agent_cfg = AgentConfig(
        max_age=1_000,
        init_energy=0.5,
        max_energy=10.0,
        basal_energy_loss=0.1,
        size_energy_cost=0.01,
        min_body_size=min_body_size,
        max_body_size=max_body_size,
        body_resolution=None,
        time_below_threshold_to_die=20,
        time_above_threshold_to_reproduce=50,
        reproduction_energy_cost=1.0
    )

    return AgentInterface(
        cfg=agent_cfg,
        neural_model_constructor=neural_constructor,
        sensory_interface=sensory_interface,
        motor_interface=motor_interface
    )


def create_world(grid_size: tuple[int, int] = (128, 128)):
    """Create the gridworld environment with food and chemicals."""

    nb_food_types = 1
    nb_chemical_types = 1

    food_type = FoodType(
        growth_rate=jnp.full((nb_food_types,), 0.05),
        dmin=jnp.full((nb_food_types,), 1.0),
        dmax=jnp.full((nb_food_types,), 2.0),
        chemical_signature=jnp.full((nb_food_types, nb_chemical_types), 1.0),
        energy_concentration=jnp.full((nb_food_types,), 1.0),
        spontaneous_grow_prob=jnp.full((nb_food_types,), 0.0),
        initial_density=jnp.full((nb_food_types,), 0.01)
    )

    chemical_type = ChemicalType(
        diffusion_rate=jnp.full((nb_chemical_types,), 10.0),
        is_sparse=jnp.full((nb_chemical_types,), False),
        emission_rate=jnp.full((nb_chemical_types,), 0.0)
    )

    world_cfg = GridworldConfig(size=grid_size)
    return GridWorld(cfg=world_cfg, chemical_types=chemical_type, food_types=food_type)


def run_simulation(steps: int, output_path: str, seed: int = 0):
    """Run the simulation and save an animation."""

    print(f"Setting up simulation...")

    # Agent body parameters
    max_body_size = 10.0
    min_body_size = 1.0
    body_resolution = int(max_body_size) + 1

    # Create components
    agent_interface = create_agent_interface(body_resolution, max_body_size, min_body_size)
    world = create_world()

    # Create a sample genotype to initialize mutation model
    sample_genotype = Genotype(
        neural_params=agent_interface.neural_fctry(jr.key(0)),
        body_size=4.0,
        chemical_emission_signature=jnp.zeros(())
    )

    # Simulation configuration
    sim_cfg = SimulationConfig(
        max_agents=64,
        init_agents=8,
        birth_pool_size=4
    )

    mutation_model = GeneralizedMutation(0.04, 1.0, sample_genotype)

    sim = Simulator(
        cfg=sim_cfg,
        world=world,
        agent_interface=agent_interface,
        mutation_fn=mutation_model
    )

    # Initialize simulation
    print(f"Initializing simulation with seed {seed}...")
    sim_state = sim.initialize(key=jr.key(seed))

    # Create figure and camera for animation
    fig, ax = plt.subplots(figsize=(8, 8))
    cam = Camera(fig)

    print(f"Running simulation for {steps} steps...")
    for i in range(steps):
        if i % 50 == 0:
            print(f"  Step {i}/{steps}")

        ax.clear()
        render(sim, sim_state, ax=ax)
        ax.set_title(f"Step {i}")
        cam.snap()
        sim_state, _ = sim.step(sim_state, key=jr.key(seed + i))

    print(f"Creating animation...")
    anim = cam.animate(interval=50)

    print(f"Saving animation to {output_path}...")
    anim.save(output_path, writer='ffmpeg', fps=20)
    print("Done!")

    plt.close(fig)
    return sim_state


def main():
    parser = argparse.ArgumentParser(description="Run EcoEvoDevox simulation demo")
    parser.add_argument("--steps", type=int, default=200, help="Number of simulation steps")
    parser.add_argument("--output", type=str, default="simulation.mp4", help="Output animation file path")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")

    args = parser.parse_args()

    run_simulation(steps=args.steps, output_path=args.output, seed=args.seed)


if __name__ == "__main__":
    main()
