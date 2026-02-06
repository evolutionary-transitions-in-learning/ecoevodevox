# Architectural Patterns

This document describes the design patterns and conventions used consistently across the EcoEvoDevox codebase.

## 1. Strategy Pattern (Interface Segregation)

The codebase uses abstract base classes with pluggable implementations for all major components.

### Motor Interface
- Base: [src/devo/motor/core.py:8-19](../../../src/devo/motor/core.py#L8-L19)
- Implementation: [src/devo/motor/braitenberg.py:19](../../../src/devo/motor/braitenberg.py#L19)
- Sub-strategies via `interface` parameter: "direct" vs "se" (spatially embedded)

### Sensory Interface
- Base: [src/devo/sensory/core.py:7-17](../../../src/devo/sensory/core.py#L7-L17)
- Implementations: `FlattenSensoryInterface`, `SpatiallyEmbeddedSensoryInterface`
- Sub-strategies via `subset` parameter: "all", "edges", "front"

### Neural Model
- Base: [src/devo/nn/core.py:10-18](../../../src/devo/nn/core.py#L10-L18)
- Implementations: `CTRNN`, `RNN`, `RAND_CTRNN`, `HyperRNN`

### Mutation Model
- Base: [src/evo/core.py:10-25](../../../src/evo/core.py#L10-L25)
- Implementation: `GeneralizedMutation` with Gaussian noise

## 2. Registry-based Factory Pattern

Components are registered in dictionaries and instantiated by string keys from YAML config.

### Registry Locations
- Neural models: [src/devo/nn/__init__.py:10-15](../../../src/devo/nn/__init__.py#L10-L15)
- Sensory interfaces: [src/devo/sensory/__init__.py:5-8](../../../src/devo/sensory/__init__.py#L5-L8)
- Motor interfaces: [src/devo/motor/__init__.py:5-8](../../../src/devo/motor/__init__.py#L5-L8)
- Mutation models: [src/evo/__init__.py:4-6](../../../src/evo/__init__.py#L4-L6)

### Factory Functions
- `make_agents_interface()`: [src/simulation/utils.py:22-67](../../../src/simulation/utils.py#L22-L67)
- `make_world()`: [src/simulation/utils.py:70-102](../../../src/simulation/utils.py#L70-L102)
- `Simulator.from_config_file()`: [src/simulation/simulation.py:318-345](../../../src/simulation/simulation.py#L318-L345)

### Usage Pattern
```python
# Extract class from registry, filter out "which" key, instantiate
motor_cls = motor_interfaces.get(motor_cfg["which"], None)
motor_kwargs = {k:v for k,v in motor_cfg.items() if k != "which"}
motor_interface = motor_cls(**motor_kwargs)
```

## 3. Adapter Pattern (Equinox ↔ Flax)

The codebase supports both Equinox-style modules and Flax-style (step, init, factory) interfaces.

### Adaptation Location
- [src/devo/interface.py:50-58](../../../src/devo/interface.py#L50-L58) - `AgentInterface.__init__()` accepts either style
- [src/devo/nn/__init__.py:17-38](../../../src/devo/nn/__init__.py#L17-L38) - `make_apply_init()` converts Equinox to Flax-style

### Pattern
```python
# If constructor provided, wrap it
if neural_model_constructor is not None:
    neural_step, neural_init, neural_fctry = make_apply_init(neural_model_constructor, key)
# Store as unified interface
self._neural_step, self._neural_init, self._neural_fctry = neural_step, neural_init, neural_fctry
```

## 4. Composite State Pattern

State structures are nested PyTreeNodes, enabling recursive JAX operations via `jax.tree.map()`.

### Key Composite Structures
- `AgentState`: [src/devo/core.py:43-63](../../../src/devo/core.py#L43-L63)
  - Contains: `genotype`, `body`, `motor_state`, `sensory_state`, `neural_state`, scalars
- `SimulationState`: [src/simulation/core.py:20-25](../../../src/simulation/core.py#L20-L25)
  - Contains: `env_state`, `agents_states`, `time`
- `EnvState`: [src/eco/gridworld.py:34-38](../../../src/eco/gridworld.py#L34-L38)
  - Contains: `food`, `walls`, `time`

## 5. Consistent API Signatures

All processing components follow consistent return patterns with energy cost as a field.

### Return Type Convention
| Component | Signature |
|-----------|-----------|
| Neural | `(neural_state, energy_loss)` |
| Sensory | `(neural_input, energy_loss, sensory_state, info_dict)` |
| Motor | `(action, energy_loss, motor_state, info_dict)` |

### Method Signature Examples
- Neural `__call__`: [src/devo/nn/core.py:12](../../../src/devo/nn/core.py#L12)
- Sensory `encode`: [src/devo/sensory/core.py:9](../../../src/devo/sensory/core.py#L9)
- Motor `decode`: [src/devo/motor/core.py:10](../../../src/devo/motor/core.py#L10)

## 6. Keyword-Only Key Argument

JAX random keys are always passed as keyword-only arguments to prevent accidental positional passing.

### Examples
- [src/devo/interface.py:123](../../../src/devo/interface.py#L123) - `init(..., *, key: jax.Array)`
- [src/devo/motor/braitenberg.py:33](../../../src/devo/motor/braitenberg.py#L33) - `init(self, neural_state, *, key)`
- [src/devo/nn/ctrnn.py:50](../../../src/devo/nn/ctrnn.py#L50) - `__init__(..., *, key)`

## 7. PyTreeNode Configuration

All configuration classes use Flax `PyTreeNode` for JAX compatibility, immutability, and `.replace()` updates.

### Config Classes
- `AgentConfig`: [src/devo/core.py:14-26](../../../src/devo/core.py#L14-L26)
- `GridworldConfig`: [src/eco/gridworld.py:45-53](../../../src/eco/gridworld.py#L45-L53)
- `SimulationConfig`: [src/simulation/core.py:9-17](../../../src/simulation/core.py#L9-L17)

## 8. Type Aliases for Flexibility

Generic type aliases define contracts without rigid type requirements.

### Location
[src/devo/core.py:5-11](../../../src/devo/core.py#L5-L11):
```python
type NeuralState = PyTree
type NeuralParams = PyTree
type NeuralInput = PyTree
type Action = PyTree
type SensoryState = PyTree
type MotorState = PyTree
```

This allows different neural models to use different state structures while maintaining interface compatibility.

## 9. Duck Typing with Runtime Assertions

Components validate expected attributes at runtime rather than using strict type hierarchies.

### Examples
- [src/devo/motor/braitenberg.py:47-48](../../../src/devo/motor/braitenberg.py#L47-L48) - Checks `neural_state.x`, `neural_state.m`
- [src/devo/sensory/spatially_embedded.py:54-56](../../../src/devo/sensory/spatially_embedded.py#L54-L56) - Checks `neural_state.x`, `neural_state.v`, `neural_state.s`

## 10. JIT-Compiled Pure Functions

Performance-critical functions are JIT-compiled and kept free of side effects.

### Examples
- [src/devo/interface.py:76](../../../src/devo/interface.py#L76) - `_get_body_points()`
- [src/eco/chemicals.py:47](../../../src/eco/chemicals.py#L47) - Chemical diffusion convolution
- [src/eco/food.py:40](../../../src/eco/food.py#L40) - Food growth convolution
- [src/eco/gridworld.py:27](../../../src/eco/gridworld.py#L27) - Grid operations

### Fused JIT Pattern (40x speedup)
For evolutionary algorithms, fusing multiple operations into a single JIT-compiled function prevents repeated XLA dispatch overhead:

```python
# In __init__:
self._jit_step = jax.jit(lambda pop, key: (
    self._evolve_generation(self._evaluate_population(pop, key), key)
))

# In run_generation:
return self._jit_step(population, key)  # Single XLA dispatch
```

See: [sequential_simulator.py:70-85](../../../src/simulation/sequential_simulator.py#L70-L85)

## 11. Layered Architecture

The codebase follows a clear layered organization:

| Layer | Purpose | Location |
|-------|---------|----------|
| Core Types | Data structures | `*/core.py` files |
| Abstract Interfaces | Contracts | `SensoryInterface`, `MotorInterface`, `NeuralModel` |
| Implementations | Concrete classes | `ctrnn.py`, `braitenberg.py`, etc. |
| Composition | Combining components | `AgentInterface`, `GridWorld` |
| Orchestration | Top-level coordination | `Simulator`, factory functions |

## 12. Dependency Injection

Components receive dependencies through constructors, enabling testing and flexibility.

### AgentInterface
[src/devo/interface.py:26-33](../../../src/devo/interface.py#L26-L33):
```python
def __init__(self,
             cfg: AgentConfig,
             sensory_interface: SensoryInterface,
             motor_interface: MotorInterface,
             neural_model_constructor: Callable | None = None,
             neural_step: Callable | None = None, ...)
```

### Simulator
[src/simulation/simulation.py:24-32](../../../src/simulation/simulation.py#L24-L32):
```python
def __init__(self,
             cfg: SimulationConfig,
             world: GridWorld,
             agent_interface: AgentInterface,
             mutation_fn: MutationModel,
             nb_devices: int | None = None,
             logger: Logger | None = None)
```

## Adding New Components

To add a new component (e.g., a new neural model):

1. **Create implementation** inheriting from the base class
2. **Implement required methods** following the signature convention
3. **Register in the appropriate `__init__.py`** dictionary
4. **Use via YAML config** with the registered string key

Example for a new neural model:
```python
# 1. In src/devo/nn/my_model.py
class MyModel(NeuralModel):
    def __call__(self, x, state, key): ...
    def init(self, key): ...

# 2. In src/devo/nn/__init__.py
neural_models = {
    ...,
    "my_model": MyModel,
}

# 3. In config.yml
agents:
  nn:
    which: "my_model"
    my_param: 42
```
