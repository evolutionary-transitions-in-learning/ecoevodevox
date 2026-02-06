# Habituation/Sensitization Experiment (COMPLETED)

This document describes the implementation of the Todd & Miller (1990) habituation/sensitization cluster-tracking experiment in EcoEvoDevox.

**Status**: ✅ Fully implemented and tested. A 420-run parameter sweep was completed with results matching the paper's predictions.

## Paper Summary

**Goal**: Evolve neural networks that exhibit habituation and sensitization to track temporal clusters of food/poison.

**Key Setup**:
- 1D sequential environment (no spatial navigation)
- Binary stimuli: food (+fitness) or poison (-fitness)
- Noisy sensory input (accuracy 50-100%)
- Temporal clusters: stimuli come in runs of N consecutive same-type
- Simple 2-unit neural network with recurrent connections
- Fixed lifespan, fitness-proportionate reproduction

**Key Finding**: Cluster-tracking evolves fastest at moderate sensory accuracy and larger clump scales.

---

## Architecture Comparison

| Aspect | Paper | Current EEDx | Gap |
|--------|-------|--------------|-----|
| World dimensions | 1D sequential | 2D grid | **New world type needed** |
| Agent movement | Passive (auto-advance) | Active (motor control) | **New motor interface** |
| Action space | Binary (eat/don't eat) | Continuous (wheel speeds) | **New motor interface** |
| Sensory input | Noisy binary (sweet/sour) | Multi-channel, no noise | **New sensory interface** |
| Eating | Decision-based | Automatic if energy < max | **Simulator modification** |
| Neural network | 2 units, recurrent, discrete weights | Various, continuous weights | **New neural model option** |
| Evolution | GA + crossover + fitness-proportionate | Mutation only, energy-based | **New evolution mode** |
| Reproduction | Fixed lifespan, fitness-proportionate | Energy threshold triggers | **New reproduction mode** |
| Fitness | Accumulated score | Energy level | Reinterpret energy as fitness |

---

## Implementation Components

### 1. Sequential World (`src/eco/sequential.py`) - NEW FILE

A 1D world that presents stimuli sequentially to agents.

```
class SequentialWorldConfig(PyTreeNode):
    lifespan: int = 1000              # Fixed timesteps per agent
    clump_scale: int = 10             # Minimum clump size N
    food_ratio: float = 0.5           # P(food) in base sequence
    sensory_accuracy: float = 0.75    # P(correct perception)
    food_fitness: float = 1.0         # Fitness gained from eating food
    poison_fitness: float = -1.0      # Fitness lost from eating poison

class SequentialEnvState(PyTreeNode):
    stimulus_sequence: Bool[Array, "T"]     # True=food, False=poison
    current_step: UInt32

class SequentialWorld:
    def init(self, *, key) -> SequentialEnvState
    def get_observation(self, state, *, key) -> tuple[Observation, Bool]
        # Returns noisy observation and ground truth
    def compute_fitness_delta(self, ate: Bool, is_food: Bool) -> Float
```

**Key algorithms**:
- **Clump generation** ([paper section 2](habituation_paper.md#L38)):
  ```python
  # Generate base random sequence, then expand each to clump_scale
  base = jr.bernoulli(key, food_ratio, (lifespan // (2 * clump_scale),))
  sequence = jnp.repeat(base, clump_scale)  # Creates minimum clumps
  ```
- **Noisy perception**:
  ```python
  perceived = jnp.where(
      jr.bernoulli(key, sensory_accuracy),
      ground_truth,  # Correct perception
      ~ground_truth  # Flipped perception
  )
  ```

**Reference locations to modify**:
- Register in [src/eco/__init__.py](src/eco/__init__.py)
- Add factory support in [src/simulation/utils.py:70-102](src/simulation/utils.py#L70-L102)

---

### 2. Eat Decision Motor Interface (`src/devo/motor/eat_decision.py`) - NEW FILE

Motor interface where the "action" is whether to eat, not how to move.

```
class EatDecisionMotorConfig(PyTreeNode):
    threshold: float = 0.0            # Neural output > threshold = eat
    passive_velocity: float = 1.0     # Auto-advance speed (or 0 for stationary)

class EatDecisionMotorInterface(MotorInterface):
    def decode(self, neural_state, motor_state) -> tuple[Action, Float, MotorState, Info]:
        # Action is boolean eat decision based on neural output
        eat_decision = neural_state.output > self.threshold
        return eat_decision, 0.0, motor_state, {"eat_decision": eat_decision}

    def move(self, action, body) -> Body:
        # Passive movement (or no movement in pure sequential)
        return body.replace(pos=body.pos + self.passive_velocity)
```

**Reference locations**:
- Base class pattern: [src/devo/motor/core.py:8-19](src/devo/motor/core.py#L8-L19)
- Register in [src/devo/motor/__init__.py:5-8](src/devo/motor/__init__.py#L5-L8)

---

### 3. Binary Sensory Interface (`src/devo/sensory/binary_noisy.py`) - NEW FILE

Sensory interface for the noisy binary perception used in the paper.

```
class BinaryNoisySensoryInterface(SensoryInterface):
    def encode(self, obs, neural_state, sensory_state):
        # obs contains: perceived_stimulus (possibly noisy)
        # Output: scalar input to neural network
        # Sweet (food) -> +1, Sour (poison) -> -1
        neural_input = jnp.where(obs.env, 1.0, -1.0)
        return neural_input, 0.0, sensory_state, {}
```

**Reference locations**:
- Base class: [src/devo/sensory/core.py:7-17](src/devo/sensory/core.py#L7-L17)
- Register in [src/devo/sensory/__init__.py:5-8](src/devo/sensory/__init__.py#L5-L8)

---

### 4. Simple Recurrent Network (`src/devo/nn/simple_recurrent.py`) - NEW FILE

The paper's 2-unit network with specific recurrent structure.

```
class SimpleRecurrentState(PyTreeNode):
    sensory_activation: Float       # Previous sensory unit activation
    motor_activation: Float         # Previous motor unit activation

class SimpleRecurrentParams(PyTreeNode):
    # Forward connection: sensory -> motor
    w_forward: Float
    # Recurrent connections (1-timestep delay)
    w_sensory_self: Float           # Sensory unit self-feedback
    w_motor_self: Float             # Motor unit self-feedback
    w_motor_to_sensory: Float       # Motor -> sensory feedback
    # Biases
    b_sensory: Float
    b_motor: Float
    # Which connections are learnable (for Hebbian, if used)
    learnable_mask: Bool[Array, "6"]

class SimpleRecurrentNetwork(NeuralModel):
    # Paper: 16 discrete weight magnitudes from 0.0 to 4.1
    weight_resolution: int = 16
    max_weight: float = 4.1

    def __call__(self, x, state, key):
        # Sensory unit (linear)
        sensory_input = x + state.motor_activation * params.w_motor_to_sensory
        sensory_input += state.sensory_activation * params.w_sensory_self
        sensory_input += params.b_sensory
        sensory_activation = sensory_input  # Linear

        # Motor unit (logistic, output in [-1, +1])
        motor_input = sensory_activation * params.w_forward
        motor_input += state.motor_activation * params.w_motor_self
        motor_input += params.b_motor
        motor_activation = jnp.tanh(motor_input)  # Or 2*sigmoid - 1

        new_state = SimpleRecurrentState(sensory_activation, motor_activation)
        return new_state, 0.0  # No energy cost
```

**Key features from paper** ([section 2](habituation_paper.md#L36)):
- Time-delay recurrent connections for memory
- 16 discrete weight magnitudes (0.0 to 4.1)
- Sensory unit is linear, motor unit is logistic [-1, +1]

**Reference locations**:
- Base class: [src/devo/nn/core.py:10-18](src/devo/nn/core.py#L10-L18)
- Similar structure: [src/devo/nn/rnn.py](src/devo/nn/rnn.py)
- Register in [src/devo/nn/__init__.py:10-15](src/devo/nn/__init__.py#L10-L15)

---

### 5. Fitness-Proportionate Evolution (`src/evo/fitness_proportionate.py`) - NEW FILE

The paper uses a different evolutionary scheme than current EEDx.

```
class FitnessProportionateConfig(PyTreeNode):
    population_size: int = 100
    lifespan: int = 1000
    crossover_points: int = 2         # Two-point crossover
    mutation_rate: float = 0.01
    linear_scaling: bool = True       # Fitness scaling before selection

class FitnessProportionateEvolution:
    def evaluate_population(self, genotypes, world, agent_interface, *, key):
        """Run all agents for fixed lifespan, accumulate fitness"""
        # Returns fitness scores for each agent

    def select_parents(self, fitnesses, *, key):
        """Stochastic fitness-proportionate selection"""
        # Linear scaling to prevent premature convergence
        scaled = (fitnesses - fitnesses.min()) / (fitnesses.max() - fitnesses.min() + 1e-8)
        probs = scaled / scaled.sum()
        return jr.choice(key, len(fitnesses), p=probs, shape=(population_size,))

    def crossover(self, parent1, parent2, *, key):
        """Two-point crossover on flattened genotype"""

    def mutate(self, genotype, *, key):
        """Point mutation on genotype"""
```

**Key differences from current system**:
- Current: Energy-based reproduction triggers ([simulation.py:200-283](src/simulation/simulation.py#L200-L283))
- Paper: Fixed lifespan, then fitness-proportionate reproduction

**Options**:
1. **New Simulator subclass** for generational evolution
2. **Alternative reproduction mode** in existing Simulator
3. **Separate evolution script** that uses existing components

---

### 6. Sequential Simulator (`src/simulation/sequential_simulator.py`) - NEW FILE

A specialized simulator for the sequential/generational paradigm.

```
class SequentialSimulator:
    """Generational evolution simulator for sequential environments"""

    def __init__(self,
                 world: SequentialWorld,
                 agent_interface: AgentInterface,
                 evolution: FitnessProportionateEvolution,
                 population_size: int = 100):
        ...

    def evaluate_agent(self, genotype, *, key) -> Float:
        """Run one agent for full lifespan, return accumulated fitness"""
        state = self.agent_interface.init(genotype, ...)
        fitness = 0.0
        for t in range(self.world.cfg.lifespan):
            obs, ground_truth = self.world.get_observation(env_state, key=key)
            action, state, _ = self.agent_interface.step(obs, state, key)
            ate = action  # Action is eat decision
            fitness += self.world.compute_fitness_delta(ate, ground_truth)
        return fitness

    def run_generation(self, population, *, key):
        """Evaluate all agents, select, reproduce"""
        fitnesses = jax.vmap(self.evaluate_agent)(population, keys)
        parents = self.evolution.select_parents(fitnesses, key=key)
        offspring = self.evolution.reproduce(population, parents, key=key)
        return offspring, fitnesses

    def run_evolution(self, n_generations, *, key):
        """Main evolution loop"""
        population = self.initialize_population(key=key)
        for gen in range(n_generations):
            population, fitnesses = self.run_generation(population, key=key)
            if self.check_convergence(fitnesses):
                break
        return population, gen
```

**Reference**: Current simulator structure at [src/simulation/simulation.py:20-360](src/simulation/simulation.py#L20-L360)

---

### 7. Configuration Updates

**New config structure** (`configs/habituation.yml`):

```yaml
experiment: "habituation"

world:
  type: "sequential"
  lifespan: 1000
  clump_scale: 10
  food_ratio: 0.5
  sensory_accuracy: 0.75
  food_fitness: 1.0
  poison_fitness: -1.0

agents:
  nn:
    which: "simple_recurrent"
    weight_resolution: 16
    max_weight: 4.1

  sensory:
    which: "binary_noisy"

  motor:
    which: "eat_decision"
    threshold: 0.0

evolution:
  type: "fitness_proportionate"
  population_size: 100
  crossover_points: 2
  mutation_rate: 0.01
  max_generations: 2000
  convergence_threshold: 0.95  # Fitness threshold for "evolved"

# Sweep parameters for replicating paper results
sweep:
  clump_scale: [1, 5, 10, 20, 40, 80]
  sensory_accuracy: [0.55, 0.60, 0.70, 0.75, 0.80, 0.90, 0.95]
  repetitions: 10
```

---

### 8. Metrics & Analysis

**New metrics** for tracking cluster-tracking evolution:

```python
def compute_habituation_metrics(agent_states, world_state):
    return {
        "avg_fitness": ...,
        "fitness_variance": ...,
        "generations_to_threshold": ...,
        "cluster_tracking_score": ...,  # How well agents track clumps
        "false_positive_rate": ...,      # Eating poison
        "false_negative_rate": ...,      # Not eating food
    }
```

**Analysis script** to reproduce Figure 1:
- Run experiments across clump_scale × sensory_accuracy grid
- Track generations to convergence
- Plot 3D surface of evolution time

---

## Implementation Order

### Phase 1: Core Components (Minimum Viable)
1. `SequentialWorld` - The 1D clumped environment
2. `BinaryNoisySensoryInterface` - Noisy binary perception
3. `EatDecisionMotorInterface` - Eat/don't-eat action
4. `SimpleRecurrentNetwork` - 2-unit network with recurrent connections

### Phase 2: Evolution System
5. `FitnessProportionateEvolution` - GA with crossover
6. `SequentialSimulator` - Generational evolution loop

### Phase 3: Experiment Infrastructure
7. Configuration system updates
8. Metrics and logging for habituation experiments
9. Analysis scripts for reproducing paper results

### Phase 4: Extensions (Optional)
10. Hebbian learning option (paper mentions this)
11. Network architecture visualization
12. "Average creature" analysis (paper section 3)

---

## File Summary

### New Files (8 total)

| File | Purpose |
|------|---------|
| `src/eco/sequential.py` | Sequential 1D world with clumps |
| `src/devo/motor/eat_decision.py` | Binary eat decision motor |
| `src/devo/sensory/binary_noisy.py` | Noisy binary sensory |
| `src/devo/nn/simple_recurrent.py` | Paper's 2-unit recurrent network |
| `src/evo/fitness_proportionate.py` | GA with crossover |
| `src/simulation/sequential_simulator.py` | Generational evolution simulator |
| `configs/habituation.yml` | Experiment configuration |
| `scripts/habituation_experiment.py` | Run habituation experiments |

### Modified Files (5 registry additions only)

| File | Change |
|------|--------|
| `src/eco/__init__.py` | Add `SequentialWorld` export |
| `src/devo/nn/__init__.py` | Add `"simple_recurrent"` to `neural_models` dict |
| `src/devo/sensory/__init__.py` | Add `"binary_noisy"` to `sensory_interfaces` dict |
| `src/devo/motor/__init__.py` | Add `"eat_decision"` to `motor_interfaces` dict |
| `src/evo/__init__.py` | Add `"fitness_proportionate"` to `mutation_models` dict |

**Note**: This is a parallel system approach. The new `SequentialSimulator` operates independently from the existing `Simulator` class. No modifications to core logic in `interface.py` or `simulation.py` are needed.

---

## Alternative: Minimal Adaptation

If you want to minimize new code, you could adapt existing components:

1. **Use existing GridWorld** with size (1, N) for "1D"
2. **Modify `is_eating()`** in AgentInterface to use neural output
3. **Use existing RNN** with 2 hidden units
4. **Reinterpret energy as fitness** (already accumulates)
5. **Keep mutation-only evolution** (simpler than GA)

This loses some fidelity to the paper but requires fewer changes.

---

## Estimated Complexity

| Component | Lines of Code | Complexity |
|-----------|---------------|------------|
| SequentialWorld | ~100 | Low |
| EatDecisionMotor | ~50 | Low |
| BinaryNoisySensory | ~30 | Low |
| SimpleRecurrentNetwork | ~80 | Medium |
| FitnessProportionateEvolution | ~150 | Medium |
| SequentialSimulator | ~200 | Medium |
| Config/Scripts | ~150 | Low |
| **Total** | **~760** | |

---

## Implementation Results

### Completed Files
All 8 new files were created and 5 registry files were updated. See **File Summary** above.

### Performance Optimization
Key optimization: JIT-compiling the entire generation step (evaluate + evolve) into a single XLA program provided **40x speedup** (1.9s → 0.048s per generation).

Location: [sequential_simulator.py:70-85](../../../src/simulation/sequential_simulator.py#L70-L85) - `_jit_step` method.

### Sweep Results
A full parameter sweep (6 clump_scales × 7 accuracies × 10 repetitions = 420 runs) was completed:
- Results saved to: `results/sweep_results_*.json`
- Visualizations: `results/surface_*.png`, `results/sweep_*.png`

**Key findings** (matching paper predictions):
1. U-shaped curves for sensory accuracy (fastest evolution at ~75%)
2. Declining generations with larger clump scales
3. Asymmetric ravine pattern in the 3D surface

### Visualization Scripts
- [plot_sweep_surface.py](../../../scripts/plot_sweep_surface.py) - 3D surface replicating Figure 1
- [plot_sweep_heatmaps.py](../../../scripts/plot_sweep_heatmaps.py) - Heatmaps and line charts

### Known Issues Fixed During Implementation
1. **CUDA not available**: Use `JAX_PLATFORMS=cpu` prefix
2. **Params access pattern**: Use `params.w_forward` (attribute) not `params['w_forward']` (dict) since `ravel_pytree` preserves PyTree structure
