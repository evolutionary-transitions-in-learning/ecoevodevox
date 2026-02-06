"""Sequential 1D world for habituation/sensitization experiments.

Based on Todd & Miller (1990) "Exploring Adaptive Agency III:
Simulating the Evolution of Habituation and Sensitization"

Agents encounter stimuli (food/poison) sequentially. Stimuli come in
temporal clusters of configurable scale. Sensory accuracy can be varied
to introduce perceptual noise.
"""

from flax.struct import PyTreeNode
import jax
import jax.numpy as jnp
import jax.random as jr
from jaxtyping import Float, Bool, UInt32, Array

# ======================== TYPES =============================

type KeyArray = jax.Array

# ======================== CONFIG ============================

class SequentialWorldConfig(PyTreeNode):
    """Configuration for the sequential world.

    Attributes:
        lifespan: Number of timesteps per agent evaluation
        clump_scale: Minimum consecutive occurrences of same stimulus (N in paper)
                    Mean clump length is 2*clump_scale
        food_ratio: Probability of food (vs poison) in base sequence
        sensory_accuracy: Probability of correct perception (0.5 = chance, 1.0 = perfect)
        food_fitness: Fitness gained from eating food
        poison_fitness: Fitness change from eating poison (typically negative)
    """
    lifespan: int = 1000
    clump_scale: int = 10
    food_ratio: float = 0.5
    sensory_accuracy: float = 0.75
    food_fitness: float = 1.0
    poison_fitness: float = -1.0

# ======================== STATE =============================

class SequentialEnvState(PyTreeNode):
    """State of the sequential environment.

    Attributes:
        stimulus_sequence: Boolean array where True=food, False=poison
        current_step: Current timestep in the sequence
    """
    stimulus_sequence: Bool[Array, "T"]
    current_step: UInt32

# ======================== OBSERVATION =======================

class SequentialObservation(PyTreeNode):
    """Observation returned to agent.

    Attributes:
        perceived_stimulus: What the agent perceives (may be noisy)
                           +1.0 = sweet (food-like), -1.0 = sour (poison-like)
    """
    perceived_stimulus: Float[Array, ""]

# ======================== WORLD =============================

class SequentialWorld:
    """A 1D sequential world with clumped food/poison distribution.

    Implements the environment from Todd & Miller (1990) for studying
    the evolution of habituation and sensitization.
    """

    def __init__(self, cfg: SequentialWorldConfig):
        self.cfg = cfg

    # -------------------------------------------------------------------

    def init(self, *, key: KeyArray) -> SequentialEnvState:
        """Initialize the environment with a clumped stimulus sequence."""
        stimulus_sequence = self._generate_clumped_sequence(key=key)
        return SequentialEnvState(
            stimulus_sequence=stimulus_sequence,
            current_step=jnp.zeros((), dtype=jnp.uint32)
        )

    # -------------------------------------------------------------------

    def _generate_clumped_sequence(self, *, key: KeyArray) -> Bool[Array, "T"]:
        """Generate a stimulus sequence with temporal clustering.

        Algorithm from paper: Generate random base sequence, then expand
        each element to clump_scale consecutive repetitions.
        """
        # Number of base elements needed
        # Each base element becomes clump_scale repetitions
        # Mean clump length is 2*clump_scale (due to adjacent same-type merging)
        base_length = self.cfg.lifespan // self.cfg.clump_scale + 1

        # Generate base random sequence
        key_base, key_extra = jr.split(key)
        base_sequence = jr.bernoulli(key_base, self.cfg.food_ratio, (base_length,))

        # Expand each element to clump_scale repetitions
        expanded = jnp.repeat(base_sequence, self.cfg.clump_scale)

        # Trim to exact lifespan length
        return expanded[:self.cfg.lifespan]

    # -------------------------------------------------------------------

    def get_observation(
        self,
        state: SequentialEnvState,
        *,
        key: KeyArray
    ) -> tuple[SequentialObservation, Bool[Array, ""]]:
        """Get the current observation for the agent.

        Returns:
            observation: The (possibly noisy) perceived stimulus
            ground_truth: The actual stimulus type (True=food, False=poison)
        """
        # Get ground truth stimulus at current step
        ground_truth = state.stimulus_sequence[state.current_step]

        # Apply perceptual noise
        is_accurate = jr.bernoulli(key, self.cfg.sensory_accuracy)
        perceived_is_food = jnp.where(is_accurate, ground_truth, ~ground_truth)

        # Convert to neural input: food -> +1, poison -> -1
        perceived_value = jnp.where(perceived_is_food, 1.0, -1.0).astype(jnp.float32)

        observation = SequentialObservation(perceived_stimulus=perceived_value)
        return observation, ground_truth

    # -------------------------------------------------------------------

    def step(self, state: SequentialEnvState) -> SequentialEnvState:
        """Advance to the next timestep."""
        return state.replace(current_step=state.current_step + 1)

    # -------------------------------------------------------------------

    def compute_fitness_delta(
        self,
        ate: Bool[Array, ""],
        is_food: Bool[Array, ""]
    ) -> Float[Array, ""]:
        """Compute fitness change based on eating decision and actual stimulus.

        Args:
            ate: Whether the agent chose to eat
            is_food: Whether the stimulus was actually food (ground truth)

        Returns:
            Fitness change: positive for eating food, negative for eating poison,
                          zero for not eating
        """
        fitness_if_ate = jnp.where(is_food, self.cfg.food_fitness, self.cfg.poison_fitness)
        return jnp.where(ate, fitness_if_ate, 0.0)

    # -------------------------------------------------------------------

    def is_done(self, state: SequentialEnvState) -> Bool[Array, ""]:
        """Check if the episode is complete."""
        return state.current_step >= self.cfg.lifespan
