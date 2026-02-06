# EcoEvoDevox (EEDx)

## Project Overview

EcoEvoDevox is a JAX-based simulation framework for studying **ecological evolution and development** in artificial agents. It simulates an ecosystem where agents:
- Sense their environment (food, chemicals, walls) through customizable sensory interfaces
- Make decisions via neural networks (including developmental networks)
- Move and interact using motor controllers
- Consume food, reproduce when meeting energy thresholds, and mutate offspring genotypes

The framework combines ecological dynamics, evolutionary algorithms, and neural development into a unified Eco-Evo-Devo system.

## Tech Stack

| Component | Technology |
|-----------|------------|
| Core Computing | JAX (>=0.13.3) with CUDA support |
| Neural Networks | Equinox (>=0.13.3), Flax (>=0.12.2) |
| Python | 3.13+ |
| Package Manager | uv |
| Optional | wandb (logging), matplotlib+celluloid (visualization) |

## Directory Structure

```
src/
├── devo/                    # Agent development & neural systems
│   ├── interface.py         # AgentInterface: sensory→neural→motor pipeline
│   ├── core.py              # Core data structures (AgentConfig, Genotype, AgentState)
│   ├── nn/                  # Neural models (CTRNN, RNN, RAND, HyperRNN, SimpleRecurrent)
│   ├── sensory/             # Sensory interfaces (Flatten, SpatiallyEmbedded, BinaryNoisy)
│   └── motor/               # Motor interfaces (Braitenberg, EatDecision)
├── eco/                     # Environment systems
│   ├── gridworld.py         # 2D grid with FFT-based diffusion
│   ├── sequential.py        # 1D sequential world for habituation experiments
│   ├── food.py              # Food types and growth
│   └── chemicals.py         # Chemical diffusion
├── evo/                     # Evolutionary systems
│   ├── core.py              # MutationModel base
│   ├── mutation.py          # Gaussian mutation implementation
│   └── fitness_proportionate.py  # GA with crossover for habituation
└── simulation/              # Simulation orchestration
    ├── simulation.py        # Main Simulator class (2D gridworld)
    ├── sequential_simulator.py  # Generational simulator (1D sequential)
    ├── utils.py             # Factory functions for config loading
    ├── logging.py           # Checkpointing and metrics
    └── render.py            # Visualization

configs/                     # YAML configuration files
scripts/sim.py               # CLI entry point (2D simulation)
scripts/habituation_experiment.py  # CLI for habituation experiments
scripts/plot_sweep_*.py      # Visualization scripts for sweep results
```

## Essential Commands

### Installation
```bash
uv sync                      # Install dependencies with uv
pip install -e .             # Or install with pip
```

### Running 2D Gridworld Simulations
```bash
# Basic run
python scripts/sim.py configs/config.yml

# Debug mode (16 steps)
python scripts/sim.py configs/config.yml --debug

# Interactive visualization
python scripts/sim.py configs/config.yml --interactive

# Custom run
python scripts/sim.py configs/config.yml --steps 1000 --repetitions 5
```

### Running Habituation Experiments (1D Sequential)
```bash
# Single run with defaults
JAX_PLATFORMS=cpu python scripts/habituation_experiment.py

# Custom parameters
JAX_PLATFORMS=cpu python scripts/habituation_experiment.py --clump-scale 10 --sensory-accuracy 0.75

# Full parameter sweep (replicates Todd & Miller 1990)
JAX_PLATFORMS=cpu python scripts/habituation_experiment.py --sweep --output-dir results/

# Visualize sweep results
python scripts/plot_sweep_surface.py results/sweep_results_*.json --save
python scripts/plot_sweep_heatmaps.py results/sweep_results_*.json --save
```

### Programmatic Usage
```python
from src.simulation import Simulator
simulator, cfg = Simulator.from_config_file("configs/config.yml")
simulator.run_interactive()
```

## Key Entry Points

| Purpose | Location |
|---------|----------|
| Main Simulator (2D) | [simulation.py:24](src/simulation/simulation.py#L24) - `Simulator` class |
| Sequential Simulator (1D) | [sequential_simulator.py:50](src/simulation/sequential_simulator.py#L50) - `SequentialSimulator` class |
| Agent Interface | [interface.py:26](src/devo/interface.py#L26) - `AgentInterface` |
| 2D Environment | [gridworld.py:55](src/eco/gridworld.py#L55) - `GridWorld` |
| 1D Environment | [sequential.py:30](src/eco/sequential.py#L30) - `SequentialWorld` |
| Factory Method | [simulation.py:318](src/simulation/simulation.py#L318) - `Simulator.from_config_file()` |
| CLI (2D) | [sim.py:1](scripts/sim.py#L1) - Command-line runner |
| CLI (Habituation) | [habituation_experiment.py:1](scripts/habituation_experiment.py#L1) - Habituation experiment runner |

## Configuration

Configuration is YAML-driven. See [configs/config.yml](configs/config.yml) for a complete example.

Key sections:
- `simulation`: max_agents, birth_pool_size, wall_effect
- `agents`: energy settings, body resolution, neural/motor/sensory config
- `env`: grid size, wall density, chemical detection threshold
- `ct-*`: Chemical type definitions
- `ft-*`: Food type definitions

Components are selected via `which` keys:
- `agents.nn.which`: "ctrnn", "rnn", "rand_ctrnn", "hyper_rnn", "simple_recurrent"
- `agents.motor.which`: "braitenberg", "eat_decision"
- `agents.sensory.which`: "flatten", "spatially_embedded", "binary_noisy"
- `agents.mutation.which`: "generalized", "fitness_proportionate"

## Component Registries

New implementations can be added to these registries:
- Neural models: [src/devo/nn/__init__.py:10](src/devo/nn/__init__.py#L10)
- Sensory interfaces: [src/devo/sensory/__init__.py:5](src/devo/sensory/__init__.py#L5)
- Motor interfaces: [src/devo/motor/__init__.py:5](src/devo/motor/__init__.py#L5)
- Mutation models: [src/evo/__init__.py:4](src/evo/__init__.py#L4)

## Core Data Flow

1. **Environment** provides observations (chemicals, walls) to agents
2. **Sensory Interface** encodes observations into neural input
3. **Neural Model** processes input and updates internal state
4. **Motor Interface** decodes neural output into actions
5. **Simulator** handles movement, eating, death, and reproduction

## Additional Documentation

When working on specific topics, consult these files:

| Topic | File |
|-------|------|
| Architectural patterns & design decisions | [.claude/docs/architectural_patterns.md](.claude/docs/architectural_patterns.md) |
| Habituation experiment (completed implementation) | [.claude/docs/habituation_implementation_plan.md](.claude/docs/habituation_implementation_plan.md) |
| Key learnings & common issues | [.claude/docs/MEMORY.md](.claude/docs/MEMORY.md) |

## Habituation Experiment (Todd & Miller 1990)

A complete implementation of the cluster-tracking/habituation experiment exists as a **parallel system** that doesn't modify the core 2D simulation. Key findings from the sweep (420 runs):

- Evolution is fastest at **moderate sensory accuracy** (~75%) and **larger clump scales** (40-80)
- Results match the paper's predicted U-shaped curves and asymmetric ravine pattern
- Performance optimization: JIT-compiling entire generation step gives 40x speedup

Files: [sequential.py](src/eco/sequential.py), [sequential_simulator.py](src/simulation/sequential_simulator.py), [simple_recurrent.py](src/devo/nn/simple_recurrent.py), [fitness_proportionate.py](src/evo/fitness_proportionate.py)

## Important Notes

- All state structures use Flax `PyTreeNode` for JAX compatibility
- Neural parameters are stored in `Genotype.neural_params` as a PyTree
- Use `jax.vmap` for vectorized operations across agents
- FFT-based convolutions are used for chemical diffusion and food growth
- The `key` parameter (JAX random key) should always be passed as keyword-only
