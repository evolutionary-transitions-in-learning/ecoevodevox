"""Sequential simulator for habituation/sensitization experiments.

Implements generational evolution in a sequential environment:
- Fixed lifespan evaluation
- Fitness accumulation over lifetime
- Fitness-proportionate selection between generations

Based on Todd & Miller (1990) methodology.
"""

from flax.struct import PyTreeNode
import jax
import jax.numpy as jnp
import jax.random as jr
from jaxtyping import Float, Array
from typing import Callable
import equinox as eqx

from ..eco.sequential import SequentialWorld, SequentialWorldConfig, SequentialEnvState
from ..evo.fitness_proportionate import FitnessProportionateEvolution, FitnessProportionateConfig
from ..devo.nn.simple_recurrent import SimpleRecurrentNetwork, SimpleRecurrentState
from ..devo.sensory.binary_noisy import BinaryNoisySensoryInterface
from ..devo.motor.eat_decision import EatDecisionMotorInterface


class SequentialSimulatorConfig(PyTreeNode):
    """Configuration for the sequential simulator.

    Attributes:
        max_generations: Maximum generations to evolve
        convergence_threshold: Average fitness threshold for "convergence"
        log_interval: How often to log progress
    """
    max_generations: int = 2000
    convergence_threshold: float = 0.8  # Fraction of optimal fitness
    log_interval: int = 10


class SequentialSimulator:
    """Generational evolution simulator for sequential environments.

    This simulator runs agents through a sequential world where they
    encounter food/poison stimuli and must decide whether to eat.
    Evolution proceeds through discrete generations with fitness-proportionate
    selection.
    """

    def __init__(
        self,
        world_cfg: SequentialWorldConfig,
        evolution_cfg: FitnessProportionateConfig,
        sim_cfg: SequentialSimulatorConfig,
        neural_factory: Callable[[jax.Array], SimpleRecurrentNetwork] | None = None,
    ):
        """Initialize the simulator.

        Args:
            world_cfg: Configuration for the sequential world
            evolution_cfg: Configuration for the genetic algorithm
            sim_cfg: Configuration for the simulator
            neural_factory: Factory function to create neural networks
        """
        self.world_cfg = world_cfg
        self.evolution_cfg = evolution_cfg
        self.sim_cfg = sim_cfg

        # Create world
        self.world = SequentialWorld(world_cfg)

        # Create interfaces
        self.sensory = BinaryNoisySensoryInterface()
        self.motor = EatDecisionMotorInterface()

        # Neural network factory
        if neural_factory is None:
            neural_factory = lambda key: SimpleRecurrentNetwork(key=key)
        self.neural_factory = neural_factory

        # Create evolution system with a template network
        template_net = neural_factory(jr.key(0))
        template_params = eqx.filter(template_net, eqx.is_array)
        self.evolution = FitnessProportionateEvolution(evolution_cfg, template_params)

        # Compute optimal fitness for convergence check
        # Optimal: eat all food, avoid all poison
        # With 50% food ratio: expected ~500 food in 1000 steps
        self.optimal_fitness = world_cfg.lifespan * world_cfg.food_ratio * world_cfg.food_fitness

        # Pre-compile the generation step as a single JIT-compiled function.
        # This fuses evaluation + evolution into one XLA program (~40x faster).
        @jax.jit
        def _jit_step(population, key):
            key_eval, key_evolve = jr.split(key)
            keys = jr.split(key_eval, evolution_cfg.population_size)
            fitnesses = jax.vmap(self.evaluate_agent)(population, key=keys)
            new_population = self.evolution.evolve_generation(
                population, fitnesses, key=key_evolve
            )
            return new_population, fitnesses

        self._jit_step = _jit_step

    # -------------------------------------------------------------------

    def evaluate_agent(
        self,
        params: Array,
        *,
        key: jax.Array
    ) -> Float[Array, ""]:
        """Evaluate a single agent over its full lifespan.

        Args:
            params: Flat parameter array for the neural network
            key: Random key

        Returns:
            Accumulated fitness over lifespan
        """
        key_world, key_run = jr.split(key)

        # Reconstruct network from parameters
        net_params = self.evolution.params_to_pytree(params)
        # We need to reconstruct the network with these params
        # For SimpleRecurrentNetwork, params are the weights

        # Initialize world
        env_state = self.world.init(key=key_world)

        # Initialize neural state
        neural_state = SimpleRecurrentState(
            sensory_activation=jnp.zeros(()),
            motor_activation=jnp.zeros(())
        )

        # Run for full lifespan
        def step_fn(carry, key_step):
            env_state, neural_state, fitness = carry
            key_obs, key_net = jr.split(key_step)

            # Get observation
            obs, ground_truth = self.world.get_observation(env_state, key=key_obs)

            # Encode observation
            neural_input, _, _, _ = self.sensory.encode(obs, neural_state, None)

            # Neural network forward pass
            # Manually apply network with given params
            neural_state = self._neural_forward(neural_input, neural_state, net_params, key_net)

            # Get eat decision from motor interface
            eat_decision, _, _, _ = self.motor.decode(neural_state, None)

            # Compute fitness delta
            fitness_delta = self.world.compute_fitness_delta(eat_decision, ground_truth)

            # Advance world
            env_state = self.world.step(env_state)

            new_carry = (env_state, neural_state, fitness + fitness_delta)
            return new_carry, fitness_delta

        # Run the episode
        keys = jr.split(key_run, self.world_cfg.lifespan)
        (_, _, final_fitness), _ = jax.lax.scan(
            step_fn,
            (env_state, neural_state, jnp.zeros(())),
            keys
        )

        return final_fitness

    # -------------------------------------------------------------------

    def _neural_forward(
        self,
        x: jax.Array,
        state: SimpleRecurrentState,
        params,
        key: jax.Array
    ) -> SimpleRecurrentState:
        """Manual forward pass using given parameters.

        This reconstructs the network computation with evolved parameters.
        params is a pytree matching SimpleRecurrentNetwork structure (from eqx.filter).
        """
        x_scalar = jnp.atleast_1d(x)[0]

        # Extract parameters from pytree (attributes, not dict keys)
        w_forward = params.w_forward
        w_sensory_self = params.w_sensory_self
        w_motor_self = params.w_motor_self
        w_motor_to_sensory = params.w_motor_to_sensory
        b_sensory = params.b_sensory
        b_motor = params.b_motor

        # Sensory unit (linear)
        sensory_input = (
            x_scalar +
            state.motor_activation * w_motor_to_sensory +
            state.sensory_activation * w_sensory_self +
            b_sensory
        )
        sensory_activation = sensory_input

        # Motor unit (tanh)
        motor_input = (
            sensory_activation * w_forward +
            state.motor_activation * w_motor_self +
            b_motor
        )
        motor_activation = jnp.tanh(motor_input)

        return SimpleRecurrentState(
            sensory_activation=sensory_activation,
            motor_activation=motor_activation
        )

    # -------------------------------------------------------------------

    def evaluate_population(
        self,
        population: Array,
        *,
        key: jax.Array
    ) -> Array:
        """Evaluate all agents in the population.

        Args:
            population: Parameter arrays (population_size, num_params)
            key: Random key

        Returns:
            Fitness values for each agent
        """
        keys = jr.split(key, self.evolution_cfg.population_size)
        fitnesses = jax.vmap(self.evaluate_agent)(population, key=keys)
        return fitnesses

    # -------------------------------------------------------------------

    def run_generation(
        self,
        population: Array,
        *,
        key: jax.Array
    ) -> tuple[Array, Array, dict]:
        """Run one generation: evaluate, select, reproduce.

        Uses JIT-compiled _jit_step for ~40x speedup.

        Args:
            population: Current population
            key: Random key

        Returns:
            new_population: Next generation
            fitnesses: Fitness values for current generation
            stats: Dictionary of statistics
        """
        new_population, fitnesses = self._jit_step(population, key)

        stats = {
            "mean_fitness": jnp.mean(fitnesses),
            "max_fitness": jnp.max(fitnesses),
            "min_fitness": jnp.min(fitnesses),
            "std_fitness": jnp.std(fitnesses),
        }

        return new_population, fitnesses, stats

    # -------------------------------------------------------------------

    def run_evolution(
        self,
        *,
        key: jax.Array,
        verbose: bool = True
    ) -> tuple[Array, int, list]:
        """Run evolution until convergence or max generations.

        Args:
            key: Random key
            verbose: Whether to print progress

        Returns:
            final_population: Final population
            generations: Number of generations run
            history: List of per-generation statistics
        """
        key_init, key_run = jr.split(key)

        # Initialize population
        population = self.evolution.initialize_population(key=key_init)

        history = []
        converged = False

        for gen in range(self.sim_cfg.max_generations):
            key_run, key_gen = jr.split(key_run)

            population, fitnesses, stats = self.run_generation(population, key=key_gen)
            stats["generation"] = gen
            history.append(stats)

            # Check convergence
            convergence_fitness = self.optimal_fitness * self.sim_cfg.convergence_threshold
            if stats["mean_fitness"] >= convergence_fitness:
                converged = True
                if verbose:
                    print(f"Converged at generation {gen} with mean fitness {stats['mean_fitness']:.2f}")
                break

            # Log progress
            if verbose and gen % self.sim_cfg.log_interval == 0:
                print(f"Gen {gen}: mean={stats['mean_fitness']:.2f}, max={stats['max_fitness']:.2f}")

        if not converged and verbose:
            print(f"Did not converge after {self.sim_cfg.max_generations} generations")

        return population, gen + 1, history

    # -------------------------------------------------------------------

    def get_best_agent(self, population: Array, *, key: jax.Array) -> tuple[Array, Float]:
        """Get the best agent from the population.

        Args:
            population: Population to evaluate
            key: Random key

        Returns:
            best_params: Parameters of best agent
            best_fitness: Fitness of best agent
        """
        fitnesses = self.evaluate_population(population, key=key)
        best_idx = jnp.argmax(fitnesses)
        return population[best_idx], fitnesses[best_idx]

    # -------------------------------------------------------------------

    @classmethod
    def from_config(cls, config: dict) -> 'SequentialSimulator':
        """Create simulator from configuration dictionary.

        Args:
            config: Configuration dictionary with world, evolution, and sim sections

        Returns:
            Configured SequentialSimulator
        """
        world_cfg = SequentialWorldConfig(**config.get("world", {}))
        evolution_cfg = FitnessProportionateConfig(**config.get("evolution", {}))
        sim_cfg = SequentialSimulatorConfig(**config.get("simulation", {}))

        return cls(world_cfg, evolution_cfg, sim_cfg)
