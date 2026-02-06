"""Fitness-proportionate evolution for habituation experiments.

Implements a genetic algorithm with:
- Linear fitness scaling
- Stochastic fitness-proportionate selection
- Two-point crossover
- Point mutation

Based on Todd & Miller (1990) methodology.
"""

from flax.struct import PyTreeNode
import jax
import jax.numpy as jnp
import jax.random as jr
from jax.flatten_util import ravel_pytree
from jaxtyping import Float, Array
from typing import Callable

import equinox as eqx


class FitnessProportionateConfig(PyTreeNode):
    """Configuration for fitness-proportionate evolution.

    Attributes:
        population_size: Number of individuals in the population
        crossover_rate: Probability of crossover (vs cloning)
        crossover_points: Number of crossover points (1 or 2)
        mutation_rate: Probability of mutating each gene
        mutation_sigma: Standard deviation for Gaussian mutation
        linear_scaling: Whether to apply linear fitness scaling
        elitism: Number of best individuals to preserve unchanged
    """
    population_size: int = 100
    crossover_rate: float = 0.8
    crossover_points: int = 2
    mutation_rate: float = 0.01
    mutation_sigma: float = 0.1
    linear_scaling: bool = True
    elitism: int = 1


class FitnessProportionateEvolution(eqx.Module):
    """Genetic algorithm with fitness-proportionate selection.

    This class handles selection, crossover, and mutation operations
    for evolving neural network parameters.
    """

    cfg: FitnessProportionateConfig
    param_reshaper: Callable  # Function to reshape flat array back to pytree
    num_params: int

    # -------------------------------------------------------------------

    def __init__(self, cfg: FitnessProportionateConfig, param_template):
        """Initialize the evolution system.

        Args:
            cfg: Evolution configuration
            param_template: Example parameter pytree (used for structure)
        """
        self.cfg = cfg
        flat_params, self.param_reshaper = ravel_pytree(param_template)
        self.num_params = len(flat_params)

    # -------------------------------------------------------------------

    def initialize_population(self, *, key: jax.Array) -> Array:
        """Create initial population of random parameter vectors.

        Returns:
            Array of shape (population_size, num_params)
        """
        return jr.normal(key, (self.cfg.population_size, self.num_params)) * 0.5

    # -------------------------------------------------------------------

    def scale_fitness(self, fitnesses: Array) -> Array:
        """Apply linear fitness scaling to prevent premature convergence.

        Maps fitness values to [0, 1] range with optional linear scaling.
        """
        if not self.cfg.linear_scaling:
            # Just shift to be non-negative
            return fitnesses - fitnesses.min() + 1e-8

        # Linear scaling: map to [1, 2] range
        # This prevents any individual from dominating selection
        f_min = fitnesses.min()
        f_max = fitnesses.max()
        f_range = f_max - f_min + 1e-8

        scaled = 1.0 + (fitnesses - f_min) / f_range
        return scaled

    # -------------------------------------------------------------------

    def select_parents(self, fitnesses: Array, *, key: jax.Array) -> Array:
        """Select parents using fitness-proportionate selection.

        Args:
            fitnesses: Fitness values for each individual
            key: Random key

        Returns:
            Indices of selected parents (population_size,)
        """
        scaled = self.scale_fitness(fitnesses)
        probs = scaled / scaled.sum()

        # Sample with replacement
        parent_indices = jr.choice(
            key,
            self.cfg.population_size,
            shape=(self.cfg.population_size,),
            p=probs,
            replace=True
        )

        return parent_indices

    # -------------------------------------------------------------------

    def crossover(
        self,
        parent1: Array,
        parent2: Array,
        *,
        key: jax.Array
    ) -> tuple[Array, Array]:
        """Perform two-point crossover between two parents.

        Args:
            parent1: First parent parameter vector
            parent2: Second parent parameter vector
            key: Random key

        Returns:
            Two offspring parameter vectors
        """
        key_do, key_points = jr.split(key)

        # Decide whether to do crossover
        do_crossover = jr.bernoulli(key_do, self.cfg.crossover_rate)

        if self.cfg.crossover_points == 1:
            # One-point crossover
            point = jr.randint(key_points, (), 1, self.num_params)
            mask = jnp.arange(self.num_params) < point
        else:
            # Two-point crossover
            points = jr.choice(key_points, self.num_params, shape=(2,), replace=False)
            point1, point2 = jnp.minimum(points[0], points[1]), jnp.maximum(points[0], points[1])
            mask = (jnp.arange(self.num_params) >= point1) & (jnp.arange(self.num_params) < point2)

        child1 = jnp.where(mask, parent2, parent1)
        child2 = jnp.where(mask, parent1, parent2)

        # Only apply crossover if selected
        child1 = jnp.where(do_crossover, child1, parent1)
        child2 = jnp.where(do_crossover, child2, parent2)

        return child1, child2

    # -------------------------------------------------------------------

    def mutate(self, individual: Array, *, key: jax.Array) -> Array:
        """Apply point mutation with Gaussian noise.

        Args:
            individual: Parameter vector to mutate
            key: Random key

        Returns:
            Mutated parameter vector
        """
        key_where, key_how = jr.split(key)

        # Decide which genes to mutate
        mutation_mask = jr.bernoulli(key_where, self.cfg.mutation_rate, (self.num_params,))

        # Generate mutation values
        mutations = jr.normal(key_how, (self.num_params,)) * self.cfg.mutation_sigma

        # Apply mutations
        return jnp.where(mutation_mask, individual + mutations, individual)

    # -------------------------------------------------------------------

    def evolve_generation(
        self,
        population: Array,
        fitnesses: Array,
        *,
        key: jax.Array
    ) -> Array:
        """Create the next generation through selection, crossover, and mutation.

        Args:
            population: Current population (population_size, num_params)
            fitnesses: Fitness values for current population
            key: Random key

        Returns:
            New population
        """
        key_select, key_xover, key_mutate = jr.split(key, 3)

        # Select parents
        parent_indices = self.select_parents(fitnesses, key=key_select)

        # Pair up parents for crossover
        # Shuffle to create random pairs
        key_shuffle, key_xover = jr.split(key_xover)
        shuffled_indices = jr.permutation(key_shuffle, parent_indices)

        # Create offspring through crossover
        def crossover_pair(i, key):
            idx1 = parent_indices[i]
            idx2 = shuffled_indices[i]
            child1, child2 = self.crossover(
                population[idx1],
                population[idx2],
                key=key
            )
            return child1  # Just return one child per pair

        offspring = jax.vmap(crossover_pair)(
            jnp.arange(self.cfg.population_size),
            jr.split(key_xover, self.cfg.population_size)
        )

        # Apply mutation
        offspring = jax.vmap(self.mutate)(
            offspring,
            key=jr.split(key_mutate, self.cfg.population_size)
        )

        # Apply elitism: preserve best individuals
        if self.cfg.elitism > 0:
            elite_indices = jnp.argsort(fitnesses)[-self.cfg.elitism:]
            elite = population[elite_indices]
            offspring = offspring.at[:self.cfg.elitism].set(elite)

        return offspring

    # -------------------------------------------------------------------

    def params_to_pytree(self, flat_params: Array):
        """Convert flat parameter array back to pytree structure."""
        return self.param_reshaper(flat_params)

    # -------------------------------------------------------------------

    def pytree_to_params(self, pytree) -> Array:
        """Convert pytree parameters to flat array."""
        flat, _ = ravel_pytree(pytree)
        return flat
